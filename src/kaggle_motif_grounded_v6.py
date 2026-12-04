"""Same 295 sources, same 16 probes, same 500 update budget. No held-out data."""
from pathlib import Path
import argparse,json,sys,time,random,hashlib
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.nn import functional as F
from kaggle_technical_v3 import load
def prepare(d,v):
    # Existing source category labels; layout is a coarse lexical proxy, not ground truth.
    inv={i:w for w,i in v.items()}
    def layout(row):
        words=[inv.get(int(i),'') for i in row if i]
        words=words[words.index('layout')+1:] if 'layout' in words else []
        h='horizontal' in words;g='diagonal' in words
        return 1 if h and not g else 2 if g and not h else 0
    d['layout_v4']=np.array([layout(x) for x in d['s']],dtype=np.int64)
    # Border-dominant slot is a weak background proxy, remaining slots by descending area.
    mask=d['masks'].copy();pal=d['palette'].copy();conf=[]
    for i,m in enumerate(mask):
        edge=np.concatenate([m[:4].ravel(),m[-4:].ravel(),m[4:-4,:4].ravel(),m[4:-4,-4:].ravel()])
        count=np.bincount(edge,minlength=4);bg=int(count.argmax());conf.append(float(count[bg]/len(edge)))
        area=np.bincount(m.ravel(),minlength=4)
        order=[bg]+sorted([k for k in range(4) if k!=bg],key=lambda k:(-area[k],k))
        remap=np.argsort(order)
        d['masks'][i]=remap[m];d['palette'][i]=pal[i,order]
    return dict(layout_counts={str(k):int((d['layout_v4']==k).sum()) for k in range(3)},border_proxy_median=float(np.median(conf)),border_proxy_fraction_ge_0_5=float(np.mean(np.array(conf)>=.5)),palette_roles='slot0 border-dominant proxy, others by area; not semantic ground truth')
def tensor_batch(d,idx,dev):
    def t(k):return torch.from_numpy(d[k][idx]).to(dev)
    return t('s').long(),t('category').long(),t('layout_v4').long(),t('images').float().permute(0,3,1,2)/255,F.one_hot(t('masks').long(),4).permute(0,3,1,2).float(),t('palette').float(),t('ts').float()
def snapshots(G,d,probes,out,step,dev):
    G.eval();dest=out/f'probe_step{step:03}';dest.mkdir(exist_ok=True)
    s=torch.from_numpy(d['probe_s']).long().to(dev)
    catmap={'bunga':0,'burung':1,'roset':2,'belah ketupat':3}
    cat=torch.tensor([catmap[x['motif']] for x in probes],device=dev)
    lay=torch.tensor([1 if x['layout']=='baris horizontal' else 2 for x in probes],device=dev)
    palettes=[]
    for x in probes:
        fg=np.array([.85,.10,.12] if x['color']=='merah' else [.10,.24,.85]);bg=np.array([.045,.045,.045])
        palettes.append(np.stack([bg,fg,.55*fg+.45*bg,.78*fg+.22]))
    pal=torch.tensor(np.stack(palettes),dtype=torch.float32,device=dev)
    panels=[];records=[]
    with torch.inference_mode():
        for seed in (42,123):
            z=torch.randn(1,100,generator=torch.Generator(device=dev).manual_seed(seed),device=dev).repeat(16,1)
            im,mask,prob,_,_=G(s,cat,lay,z,pal)
            ar=im.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
            for i,img in enumerate(ar):
                f=dest/f'{i:02}_seed{seed}.png';Image.fromarray(img).save(f)
                records.append(dict(index=i,seed=seed,prompt=probes[i],file=f.name,region_fractions=mask[i].mean((1,2)).cpu().tolist()))
            for i in range(0,16,4):
                for a,b in [(i,i+2),(i+1,i+3)]:
                    assert torch.equal(mask[a],mask[b]),'palette intervention altered structure'
            panels.extend(ar)
    panel=Image.new('RGB',(552,1224),'white');draw=ImageDraw.Draw(panel)
    for j,im in enumerate(panels):
        x=j%4*138;y=j//4*153;draw.text((x+3,y+1),f'P{j%16:02} S{42 if j<16 else 123}',fill='black');panel.paste(Image.fromarray(im),(x+3,y+19))
    panel.save(dest/'contact_sheet.png');(dest/'report.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    G.train()
def main(root,dry):
    d,v,probes,prov,*_=load(root)
    from sf_grounded_v4 import ImageD,StructureD
    from sf_motif_grounded_v6 import HierarchicalGAN,backward
    raw=SUPERVISION if 'SUPERVISION' in globals() else json.loads((Path(__file__).parent/'V6_REPEAT_QC_PRIVATE/V6_PILOT_SUPERVISION_PRIVATE.json').read_text())
    assert hashlib.sha256((root/'train_arrays.npz').read_bytes()).hexdigest()==raw['train_arrays_sha256']
    anchors,pairs,edges=({int(k):v for k,v in raw[n].items()} for n in ('anchors','pairs','edges'))
    assert len(anchors)==60 and len(pairs)==119
    assert all(sum(int(d['category'][i])==k for i in anchors)==15 for k in range(4))
    qc=prepare(d,v);qc.update(anchor_sources=len(anchors),anchor_boxes=sum(map(len,anchors.values())),repeat_sources=len(pairs),repeat_pairs=sum(map(len,pairs.values())),anchor_relations=sum(map(len,edges.values())),supervision_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest());print('V6 weak label QC',qc,flush=True)
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if dry:torch.set_num_threads(2);dev='cpu'
    else:
        assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
        dev='cuda'
    G=HierarchicalGAN(len(v)+2).to(dev);D=ImageD().to(dev);S=StructureD().to(dev)
    groups=[np.flatnonzero(d['category']==k).tolist() for k in range(4)];rng=random.Random(42)
    if dry:
        idx=[next(i for i in g if i in anchors and i in pairs and i in edges) for g in groups];b=tensor_batch(d,idx,dev)
        m=backward(G,D,S,b,torch.randn(4,100),idx,anchors,pairs,edges);assert m["anchor_boxes"]>0 and m["repeat_pairs"]>0 and m["anchor_relations"]>0;assert all(np.isfinite(x) for x in m.values())
        G.eval()
        with torch.no_grad():
            z=torch.randn(4,100);a,ma,*_=G(b[0],b[1],b[2],z,b[5]);c,mb,*_=G(b[0],b[1],b[2],z,1-b[5])
            assert torch.equal(ma,mb) and not torch.equal(a,c)
        result=dict(status='PASS_REAL_DATA_NO_OPTIMIZATION',metrics=m,qc=qc,params_G=sum(p.numel() for p in G.parameters()),params_D=sum(p.numel() for p in D.parameters())+sum(p.numel() for p in S.parameters()),optimizer_steps=0)
        print(json.dumps(result),flush=True);Path(__file__).with_name('V6_INTEGRATED_SMOKE.json').write_text(json.dumps(result,indent=2));return
    out=Path('/kaggle/working/sf_motif_grounded_v6');out.mkdir(exist_ok=False)
    for f,obj in [('probes',probes),('vocab',v),('provenance',prov),('weak_label_qc',qc)]: (out/(f+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    og=torch.optim.Adam(G.parameters(),lr=1e-4,betas=(0.0,.99));od=torch.optim.Adam(list(D.parameters())+list(S.parameters()),lr=2e-4,betas=(0.0,.99))
    start=time.monotonic();snapshots(G,d,probes,out,0,dev)
    exposure=dict(anchor_boxes=0,repeat_pairs=0,anchor_relations=0,anchor_steps=0,repeat_steps=0)
    for step in range(1,501):
        idx=[rng.choice(g) for g in groups];m=backward(G,D,S,tensor_batch(d,idx,dev),torch.randn(4,100,device=dev),idx,anchors,pairs,edges,og,od)
        for k in ('anchor_boxes','repeat_pairs','anchor_relations'):exposure[k]+=m[k]
        exposure['anchor_steps']+=int(m['anchor_boxes']>0);exposure['repeat_steps']+=int(m['repeat_pairs']>0)
        if step%25==0:
            row=dict(step=step,elapsed_s=time.monotonic()-start,**m)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(row,flush=True)
        if step in (100,500):
            snapshots(G,d,probes,out,step,dev)
            torch.save(dict(architecture='motif_grounded_v6_full',G=G.state_dict(),D=D.state_dict(),S=S.state_dict(),og=og.state_dict(),od=od.state_dict(),vocab=v,seed=42,step=step,provenance=prov),out/f'checkpoint_step{step}.pt')
    (out/'completion.json').write_text(json.dumps(dict(status='COMPLETE',optimizer_steps_G=500,optimizer_steps_joint_D=500,elapsed_s=time.monotonic()-start,gpu=torch.cuda.get_device_name(),semantic_validated=False,heldout_evaluation=False,explicit_palette=True,full_image_only=True,exposure=exposure,supervision="AI visual drafts and local repeat correspondence"),indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args()
    root=Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('train_arrays.npz')).parent
    main(root,a.dry)