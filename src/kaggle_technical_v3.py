"""SF-EndekGAN exploratory 500-step full-image pilot. No expert certification.
The dual-path model is used with full-image route only. No routing claim.
"""
from pathlib import Path
import argparse,json,hashlib,sys,time,random
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw
def load(root):
    checks=json.loads((root/'SHA256SUMS.json').read_text())
    for name,h in checks.items():
        assert Path(name).name==name and hashlib.file_digest((root/name).open('rb'),'sha256').hexdigest()==h,name
    prov=json.loads((root/'provenance.json').read_text())
    assert prov['training_count']==295 and prov['test_count']==prov['validation_count']==0
    v=json.loads((root/'vocab.json').read_text(encoding='utf-8'))
    assert set(v.values())==set(range(2,len(v)+2))
    probes=json.loads((root/'probes.json').read_text(encoding='utf-8'))
    with np.load(root/'train_arrays.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    n=295
    assert d['images'].shape==(n,128,128,3) and d['images'].dtype==np.uint8
    assert d['masks'].shape==(n,128,128) and d['masks'].min()>=0 and d['masks'].max()<4
    assert d['palette'].shape==(n,4,3) and np.isfinite(d['palette']).all() and ((d['palette']>=0)&(d['palette']<=1)).all()
    for k in ['s','p','edit']:assert d[k].shape==(n,64) and d[k].min()>=0 and d[k].max()<len(v)+2
    for k in ['ts','tp']:assert d[k].shape==(n,384) and np.isfinite(d[k]).all()
    assert len(probes)==16 and d['probe_s'].shape==d['probe_p'].shape==(16,64)
    assert set(d['category'].tolist())=={0,1,2,3}
    assert d['slot'].shape==(n,) and ((d['slot']>=0)&(d['slot']<4)).all()
    assert d['rgb'].shape==(n,3) and np.isfinite(d['rgb']).all() and ((d['rgb']>=0)&(d['rgb']<=1)).all()
    sys.path.insert(0,str(root))
    from sf_dual_path import DualPathGAN
    from sf_endekgan_candidate import Discriminator
    return d,v,probes,prov,DualPathGAN,Discriminator
def tensors(d,idx,dev):
    def t(k):return torch.from_numpy(d[k][idx]).to(dev)
    return (t('s').long(),t('p').long(),t('images').float().permute(0,3,1,2)/255,t('masks').long(),t('palette').float(),t('ts').float(),t('tp').float(),t('edit').long(),t('slot').long(),t('rgb').float())
def backward(G,D,b,z,og=None,od=None):
    s,p,real,mask,pal,ts,tp,edit,slot,target=b
    route=torch.zeros(len(s),dtype=torch.long,device=s.device)
    D.train();D.requires_grad_(True);D.zero_grad(set_to_none=True)
    with torch.no_grad():
        cs,cp,_,_=G.encode(s,p);fake,*_=G.decode_routed(cs,cp,z,route);c=G.condition(torch.cat([cs,cp],1))
    a,_=D(real*2-1,c);f,_=D(fake*2-1,c)
    dl=F.relu(1-a).mean()+F.relu(1+f).mean()
    assert torch.isfinite(dl);dl.backward()
    if od is not None:torch.nn.utils.clip_grad_norm_(D.parameters(),5,error_if_nonfinite=True);od.step()
    D.eval();D.requires_grad_(False);D.zero_grad(set_to_none=True);G.zero_grad(set_to_none=True)
    cs,cp,ks,kp=G.encode(s,p);c=G.condition(torch.cat([cs,cp],1))
    fake,_,pred,_=G.decode_routed(cs,cp,z,route);score,_=D(fake*2-1,c)
    recon,log,auxpal,_=G.decode_routed(cs,cp,torch.zeros_like(z),route)
    region=(F.one_hot(mask,4).float().unsqueeze(-1)*pal[:,None,None,:,:]).sum(3).permute(0,3,1,2)
    conf=(1-(real-region).abs().mean((1,2,3))/.15).clamp(0,1)
    st=(conf*F.cross_entropy(log,mask,reduction='none').mean((1,2))).mean()
    pl=(conf*(auxpal-pal).abs().mean((1,2))).mean()
    kd=(1-F.cosine_similarity(ks,ts)).mean()+(1-F.cosine_similarity(kp,tp)).mean()
    fake2,*_=G.decode_routed(cs,cp,-z,route)
    div=F.relu(.025-(fake-fake2).abs().mean((1,2,3))).mean()
    ce,_=G.encoder(edit);edited=G.palette(ce).sigmoid().reshape(-1,4,3)
    sel=F.one_hot(slot,4).bool()
    # Synthetic explicit slot edit with actual original palette as preservation target.
    cf_t=F.l1_loss(edited[sel],target);cf_p=F.l1_loss(edited[~sel],pal[~sel])
    terms=dict(adv=-score.mean(),structure=st,palette=pl,kd=kd,diversity=div,reconstruction=F.l1_loss(recon,real),cf_target=cf_t,cf_preserve=cf_p)
    gl=terms['adv']+.5*st+2*pl+.5*kd+div+.5*terms['reconstruction']+cf_t+cf_p
    assert torch.isfinite(gl);gl.backward()
    assert all(x.grad is None for x in D.parameters())
    grad=torch.nn.utils.clip_grad_norm_(G.parameters(),5,error_if_nonfinite=True)
    if og is not None:og.step()
    return {'d':float(dl.detach()),'g':float(gl.detach()),'grad':float(grad),**{k:float(v.detach()) for k,v in terms.items()}}
def snapshots(G,d,probes,out,step,dev):
    G.eval();dest=out/f'probe_step{step:03}';dest.mkdir(exist_ok=True)
    s=torch.from_numpy(d['probe_s']).long().to(dev);p=torch.from_numpy(d['probe_p']).long().to(dev)
    panels=[];records=[]
    with torch.inference_mode():
        for latent in (42,123):
            z=torch.randn(1,100,generator=torch.Generator(device=dev).manual_seed(latent),device=dev).repeat(len(s),1)
            cs,cp,_,_=G.encode(s,p);r=torch.zeros(len(s),dtype=torch.long,device=dev)
            im,log,pal,_=G.decode_routed(cs,cp,z,r)
            ar=im.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
            for i,img in enumerate(ar):
                f=dest/f'{i:02}_seed{latent}.png';Image.fromarray(img).save(f);records.append(dict(index=i,seed=latent,prompt=probes[i],file=f.name))
            for i in range(0,len(s),4):
                for a,b in [(i,i+2),(i+1,i+3)]:
                    records.append(dict(diagnostic='color_pair',seed=latent,indices=[a,b],pixel_rmse=float((im[a]-im[b]).square().mean().sqrt()),geometry_logit_mae=float((log[a]-log[b]).abs().mean())))
            panels.extend(ar)
    panel=Image.new('RGB',(4*138,8*153),'white');draw=ImageDraw.Draw(panel)
    for j,im in enumerate(panels):
        x=j%4*138;y=j//4*153;draw.text((x+3,y+1),f'P{j%16:02} S{42 if j<16 else 123}',fill='black');panel.paste(Image.fromarray(im),(x+3,y+19))
    panel.save(dest/'contact_sheet.png')
    (dest/'report.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    G.train()
def main(root,dry=False):
    d,v,probes,prov,GM,DM=load(root)
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    if dry:torch.set_num_threads(2);dev='cpu'
    else:
        if not Path('/kaggle/input').exists() or not Path('/kaggle/working').exists() or not torch.cuda.is_available():raise RuntimeError('Kaggle GPU required')
        dev='cuda'
    G=GM(len(v)+2).to(dev);D=DM().to(dev)
    # Inactive route parameters intentionally untrained.
    G.router.requires_grad_(False);G.refiner.requires_grad_(False)
    groups=[np.flatnonzero(d['category']==k).tolist() for k in range(4)]
    rng=random.Random(42)
    if dry:
        b=tensors(d,[g[0] for g in groups],dev)
        metrics=backward(G,D,b,torch.randn(4,100))
        print('REAL DATA FORWARD BACKWARD PASS; optimizer steps 0',metrics,flush=True);return
    out=Path('/kaggle/working/sf_technical_pilot_v3');out.mkdir(exist_ok=False)
    (out/'provenance.json').write_text(json.dumps(prov,indent=2))
    (out/'vocab.json').write_text(json.dumps(v,ensure_ascii=False))
    (out/'probes.json').write_text(json.dumps(probes,ensure_ascii=False))
    og=torch.optim.Adam([x for x in G.parameters() if x.requires_grad],lr=1e-4,betas=(0.0,0.99))
    od=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(0.0,0.99))
    start=time.monotonic();snapshots(G,d,probes,out,0,dev)
    for step in range(1,501):
        idx=[rng.choice(g) for g in groups]
        metrics=backward(G,D,tensors(d,idx,dev),torch.randn(4,100,device=dev),og,od)
        if step%25==0:
            r=dict(step=step,elapsed_s=time.monotonic()-start,**metrics)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            print(r,flush=True)
        if step in (100,500):
            snapshots(G,d,probes,out,step,dev)
            torch.save(dict(architecture='dual_path_v1_full_only',G=G.state_dict(),D=D.state_dict(),og=og.state_dict(),od=od.state_dict(),vocab=v,seed=42,step=step,route=0,provenance=prov),out/f'checkpoint_step{step}.pt')
    (out/'completion.json').write_text(json.dumps(dict(status='COMPLETE',optimizer_steps_G=500,optimizer_steps_D=500,elapsed_s=time.monotonic()-start,gpu=torch.cuda.get_device_name(),semantic_validated=False,heldout_evaluation=False,full_image_only=True),indent=2))
    print('500-step pilot complete; no automatic extension',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args()
    if a.dataset:root=Path(a.dataset)
    else:
        matches=list(Path('/kaggle/input').rglob('train_arrays.npz'))
        if len(matches)!=1:raise RuntimeError('Expected exactly one pilot dataset')
        root=matches[0].parent
    main(root,a.dry)
