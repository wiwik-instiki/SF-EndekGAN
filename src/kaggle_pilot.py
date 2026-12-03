"""Kaggle-only pilot runner; refuses unapproved data. No upload or auto-submit."""
from pathlib import Path
import argparse,os,json,csv,re,random,hashlib
import numpy as np
import torch
from PIL import Image
from sf_learned_structure import StructureGAN,d_loss,g_loss
from sf_endekgan_candidate import Discriminator
def preflight(root):
    release=root/'release.json'
    if not release.is_file():raise RuntimeError('HOLD: approved release.json not available')
    r=json.loads(release.read_text(encoding='utf-8'))
    required=['caption_review_complete','duplicate_review_complete','weak_target_review_complete','validation_prompt_review_complete','protocol_frozen','data_upload_authorized']
    if not all(r.get(k) is True for k in required) or not r.get('reviewer'):raise RuntimeError('HOLD: incomplete signed release')
    manifest=root/'manifest.json';raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=r['manifest_sha256']:raise RuntimeError('Manifest hash mismatch')
    rows=json.loads(raw)
    if not rows or any(x['split'] not in ['train','validation'] or x['caption_status']!='APPROVED' for x in rows):raise RuntimeError('Unapproved or test entries')
    if len({x['source_sha256'] for x in rows})!=len(rows):raise RuntimeError('Duplicate source identity')
    for x in rows:
        if not all(str(x.get(k,'')).strip() for k in ['motif','layout','colors','background','reviewer']):raise RuntimeError('Missing approved attributes')
        for key in (['image','weak_target'] if x['split']=='train' else []):
            f=(root/x[key]).resolve()
            if root.resolve() not in f.parents or not f.is_file():raise RuntimeError('Invalid input path')
    train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
    cats=['flora','fauna','dekoratif','geometris']
    if not val or any(not any(x['category']==k for x in train) for k in cats):raise RuntimeError('Incomplete training/validation groups')
    if any(x.get('weak_status')!='APPROVED_AS_WEAK_REGION' for x in train):raise RuntimeError('Weak region review missing')
    return train,val,r
def words(t):return re.findall(r'\w+|[-]',t.lower())
def prompts(r):return 'motif: '+r['motif']+'; layout: '+r['layout'],'warna: '+r['colors']+'; latar: '+r['background']
def run(args):
    root=Path(args.dataset);train,val,release=preflight(root)
    if not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir() or not torch.cuda.is_available():raise RuntimeError('Kaggle CUDA required; no local optimization')
    if args.account!='niluhwiwiksrirahayu':raise RuntimeError('Unauthorized declared training account')
    # Account flag is an operator declaration, not proof of actual Kaggle identity.
    if args.steps!=500:raise RuntimeError('First pilot fixed at 500 steps; extension requires separate reviewed protocol')
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    dev='cuda';teacher=SentenceTransformer(args.teacher,device=dev);teacher.eval()
    for p in teacher.parameters():p.requires_grad_(False)
    pp=[prompts(x) for x in train];vv=[prompts(x) for x in val]
    vocab={w:i+2 for i,w in enumerate(sorted({w for pair in pp for t in pair for w in words(t)}))}
    def ids(texts):
        arr=np.zeros((len(texts),64),dtype=np.int64)
        for i,t in enumerate(texts):
            tokens=[vocab.get(w,1) for w in words(t)][:64] or [1];arr[i,:len(tokens)]=tokens
        return torch.from_numpy(arr)
    S=ids([x[0] for x in pp]);P=ids([x[1] for x in pp])
    with torch.no_grad():
        TS=teacher.encode([x[0] for x in pp],convert_to_tensor=True,normalize_embeddings=True,batch_size=16).cpu()
        TP=teacher.encode([x[1] for x in pp],convert_to_tensor=True,normalize_embeddings=True,batch_size=16).cpu()
    if TS.shape!=(len(train),384) or TP.shape!=TS.shape:raise RuntimeError('Teacher dimensions mismatch')
    del teacher;torch.cuda.empty_cache()
    G=StructureGAN(len(vocab)+2).to(dev);D=Discriminator().to(dev)
    og=torch.optim.Adam(G.parameters(),lr=1e-4,betas=(.0,.99));od=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(.0,.99))
    groups=[[i for i,x in enumerate(train) if x['category']==k] for k in ('flora','fauna','dekoratif','geometris')]
    out=Path('/kaggle/working/sf_pilot_seed42');out.mkdir(exist_ok=False)
    (out/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False))
    (out/'release_metadata.json').write_text(json.dumps(release,indent=2))
    def batch(idx):
        ims=[];masks=[];pals=[];conf=[]
        for i in idx:
            r=train[i];a=np.asarray(Image.open(root/r['image']).convert('RGB').resize((128,128),Image.Resampling.LANCZOS),dtype=np.float32)/255
            with np.load(root/r['weak_target'],allow_pickle=False) as w:m=w['masks'].astype(np.float32);pal=w['palette'].astype(np.float32)
            assert m.shape==(4,128,128) and pal.shape==(4,3) and np.allclose(m.sum(0),1)
            err=float(np.abs(a-np.einsum('khw,kc->hwc',m,pal)).mean())
            ims.append(a.transpose(2,0,1));masks.append(m);pals.append(pal);conf.append(max(0.,1-err/.15))
        return tuple(x.to(dev) for x in (S[idx],P[idx],torch.tensor(np.stack(ims)),torch.tensor(np.stack(masks)),torch.tensor(np.stack(pals)),TS[idx],TP[idx],torch.tensor(conf,dtype=torch.float32)))
    for step in range(1,501):
        idx=[random.choice(g) for g in groups];b=batch(idx);s,p,real,*_=b;z=torch.randn(4,100,device=dev)
        # Different categories as provisional mismatches; independent semantic evaluation still required.
        allowed=torch.ones(4,4,dtype=torch.bool,device=dev)
        D.train();D.requires_grad_(True);od.zero_grad(set_to_none=True)
        with torch.no_grad():fake,_,_,_,c,_,_=G(s,p,z)
        dl=d_loss(D,real,fake,c,c.roll(1,0),allowed)
        if not torch.isfinite(dl):raise RuntimeError('Nonfinite D loss')
        dl.backward();od.step()
        D.eval();D.requires_grad_(False);og.zero_grad(set_to_none=True)
        gl,terms=g_loss(G,D,b,z,allowed)
        if not torch.isfinite(gl):raise RuntimeError('Nonfinite G loss')
        gl.backward();torch.nn.utils.clip_grad_norm_(G.parameters(),5,error_if_nonfinite=True);og.step()
        if step%25==0:
            line=dict(step=step,d=float(dl.detach()),g=float(gl.detach()),**{k:float(v.detach()) for k,v in terms.items()})
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(line)+'\n')
            print(line,flush=True)
    G.eval()
    with torch.no_grad():
        sv=ids([x[0] for x in vv]).to(dev);pv=ids([x[1] for x in vv]).to(dev)
        for i in range(len(val)):
            z=torch.randn(1,100,device=dev,generator=torch.Generator(device=dev).manual_seed(42))
            im,*_=G(sv[i:i+1],pv[i:i+1],z)
            Image.fromarray(im[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()).save(out/f'validation_{i:03}.png')
    (out/'validation_index.json').write_text(json.dumps([dict(source_sha256=x['source_sha256'],structure_prompt=t[0],palette_prompt=t[1]) for x,t in zip(val,vv)],ensure_ascii=False,indent=2))
    torch.save(dict(G=G.state_dict(),D=D.state_dict(),og=og.state_dict(),od=od.state_dict(),vocab=vocab,step=500,seed=42,release=release),out/'checkpoint_step500.pt')
    print('PILOT COMPLETE; human semantic review required; no automatic extension.',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--teacher',default='');ap.add_argument('--account',default='');ap.add_argument('--steps',type=int,default=500);ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    if args.preflight_only:preflight(Path(args.dataset));print('Data preflight passed')
    else:run(args)
