"""SF-EndekGAN Chapter III architecture candidate. Shape test only; not a trained model."""
import torch
from torch import nn
import torch.nn.functional as F
class SemanticStudent(nn.Module):
    def __init__(self,vocab_size,max_len=64):
        super().__init__();self.emb=nn.Embedding(vocab_size,128,padding_idx=0)
        self.pos=nn.Parameter(torch.zeros(1,max_len,128))
        self.encoder=nn.TransformerEncoderLayer(128,4,256,dropout=.1,batch_first=True,norm_first=True)
        self.attn=nn.Linear(128,1);self.fuse=nn.Linear(256,128);self.distill=nn.Linear(128,384)
    def forward(self,ids):
        mask=ids.ne(0);assert mask.any(1).all()
        h=self.encoder(self.emb(ids)+self.pos[:,:ids.size(1)],src_key_padding_mask=~mask)
        mean=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        w=self.attn(h).squeeze(-1).masked_fill(~mask,float('-inf')).softmax(1)
        local=(h*w[...,None]).sum(1);c=self.fuse(torch.cat([mean,local],1))
        return c,F.normalize(self.distill(c),dim=1)
class AdaIN(nn.Module):
    def __init__(self,ch):
        super().__init__();self.style=nn.Linear(128,2*ch);nn.init.zeros_(self.style.weight);nn.init.zeros_(self.style.bias)
    def forward(self,x,c):
        a,b=self.style(c).chunk(2,1)
        return F.instance_norm(x)*(1+a[:,:,None,None])+b[:,:,None,None]
class ResidualUp(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.c1=nn.Conv2d(cin,cout,3,padding=1);self.c2=nn.Conv2d(cout,cout,3,padding=1)
        self.a1=AdaIN(cout);self.a2=AdaIN(cout);self.skip=nn.Conv2d(cin,cout,1)
    def forward(self,x,c):
        x=F.interpolate(x,scale_factor=2,mode='nearest')
        y=F.leaky_relu(self.a1(self.c1(x),c),.2)
        y=self.a2(self.c2(y),c)
        return F.leaky_relu((y+self.skip(x))*2**-.5,.2)
class Generator(nn.Module):
    def __init__(self):
        super().__init__();self.fc=nn.Linear(100+128,256*4*4)
        self.blocks=nn.ModuleList(ResidualUp(a,b) for a,b in zip([256,256,128,64,32],[256,128,64,32,32]))
        self.rgb=nn.Conv2d(32,3,3,padding=1)
    def forward(self,z,c):
        x=self.fc(torch.cat([z,c],1)).reshape(-1,256,4,4)
        for b in self.blocks:x=b(x,c)
        return self.rgb(x).tanh()
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__();chs=[3,32,64,128,256,256]
        self.blocks=nn.Sequential(*[m for a,b in zip(chs,chs[1:]) for m in [nn.utils.spectral_norm(nn.Conv2d(a,b,4,2,1)),nn.LeakyReLU(.2)]])
        self.out=nn.utils.spectral_norm(nn.Linear(256,1));self.cond=nn.Linear(128,256,bias=False);self.image_proj=nn.Linear(256,128)
    def forward(self,x,c):
        h=self.blocks(x).mean((2,3));score=self.out(h).squeeze(1)+(h*self.cond(c)).sum(1)/(256**.5)
        return score,F.normalize(self.image_proj(h),dim=1)
def contrastive(image_features,text_features,allowed,temp=.07):
    # allowed must include each positive diagonal; mask same-source or semantically equivalent negatives
    s=image_features@F.normalize(text_features,dim=1).T/temp
    if not allowed.diag().all() or not (allowed.sum(0)>1).all() or not (allowed.sum(1)>1).all():raise ValueError('Insufficient valid negatives')
    s=s.masked_fill(~allowed,float('-inf'));labels=torch.arange(len(s),device=s.device)
    return .5*(F.cross_entropy(s,labels)+F.cross_entropy(s.T,labels))

class ImageD(nn.Module):
    def __init__(self,channels=3):
        super().__init__();c=[channels,32,64,128,128,256]
        self.net=nn.Sequential(*[m for a,b in zip(c,c[1:]) for m in (nn.utils.spectral_norm(nn.Conv2d(a,b,4,2,1)),nn.LeakyReLU(.2))])
        self.out=nn.utils.spectral_norm(nn.Linear(256,1))
    def features(self,x):return self.net(x).mean((2,3))
    def forward(self,x):return self.out(self.features(x)).squeeze(1)
class StructureD(ImageD):
    def __init__(self):
        super().__init__(4)
        self.cat=nn.Embedding(4,256);self.layout=nn.Embedding(3,256)
        self.cls=nn.Linear(256,4);self.lay=nn.Linear(256,3)
    def forward(self,x,cat,layout):
        h=self.features(x)
        score=self.out(h).squeeze(1)+(h*(self.cat(cat)+self.layout(layout))).sum(1)/16
        return score,self.cls(h),self.lay(h)
def layloss(logits,layout):
    mask=layout!=0
    return F.cross_entropy(logits[mask],layout[mask]) if mask.any() else logits.sum()*0

"""V5 exploratory hierarchical geometry GAN. Weak color regions, not motif annotations."""
import torch
from torch import nn
from torch.nn import functional as F


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(4,32,3,padding=1),nn.LeakyReLU(.2),nn.Conv2d(32,48,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(48,64,4,2,1),nn.LeakyReLU(.2),nn.AdaptiveAvgPool2d((4,4)))
        self.out=nn.Linear(64*16,200)
    def forward(self,m):
        mu,logvar=self.out(self.net(F.avg_pool2d(m,4)).flatten(1)).chunk(2,1)
        return mu,logvar.clamp(-6,2)
class HierarchicalGAN(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.enc=SemanticStudent(vocab);self.geo=GeometryEncoder()
        self.cat=nn.Embedding(4,32);self.layout=nn.Embedding(3,16)
        self.fuse=nn.Linear(128+32+16+100,128)
        self.fc=nn.Linear(228,128*4*4)
        self.up=nn.ModuleList(ResidualUp(a,b) for a,b in zip([128,128,64,32,16],[128,64,32,16,16]))
        self.head16=nn.Conv2d(64,4,3,padding=1);self.head32=nn.Conv2d(32,4,3,padding=1)
        self.head128=nn.Conv2d(16,4,3,padding=1)
        self.texture=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.LeakyReLU(.2),nn.Conv2d(16,3,3,padding=1),nn.Tanh())
    def forward(self,s,cat,layout,z,palette):
        c,kd=self.enc(s);c=self.fuse(torch.cat([c,self.cat(cat),self.layout(layout),z],1))
        x=self.fc(torch.cat([z,c],1)).reshape(-1,128,4,4)
        x=self.up[0](x,c);x=self.up[1](x,c);l16=self.head16(x)
        x=self.up[2](x,c);l32=F.interpolate(l16,size=(32,32),mode='bilinear',align_corners=False)+.5*self.head32(x)
        x=self.up[3](x,c);x=self.up[4](x,c)
        log=F.interpolate(l32,size=(128,128),mode='bilinear',align_corners=False)+.5*self.head128(x)
        prob=log.softmax(1);hard=F.one_hot(prob.argmax(1),4).permute(0,3,1,2).to(prob.dtype)
        mask=hard+(prob-prob.detach())
        residual=.04*self.texture(x)
        img=(torch.einsum('bkhw,bkc->bchw',mask,palette)+residual).clamp(0,1)
        return img,mask,prob,kd,residual
    def posterior(self,mask,eps):
        mu,lv=self.geo(mask)
        return mu+eps*torch.exp(.5*lv),mu,lv
def multiscale_reconstruction(prob,mask):
    terms=[]
    for n in (16,32,64):
        a=F.adaptive_avg_pool2d(prob,(n,n));b=F.adaptive_avg_pool2d(mask,(n,n))
        terms.append(-(b*a.clamp_min(1e-6).log()).sum(1).mean())
    return sum(terms)/len(terms)
def coarse_distance(a,b):
    return (F.avg_pool2d(a,8)-F.avg_pool2d(b,8)).abs().mean((1,2,3))
def backward(G,D,S,b,z,og=None,od=None):
    s,cat,layout,real,mask,palette,teacher=b
    for m in (D,S):m.train().requires_grad_(True);m.zero_grad(set_to_none=True)
    # Low-pass region discriminator avoids rewarding high-frequency hard-mask artifacts.
    def spatial(m):return F.avg_pool2d(m,2).repeat_interleave(2,2).repeat_interleave(2,3)
    with torch.no_grad():fake,fmask,*_=G(s,cat,layout,z,palette)
    dr=D(real*2-1);df=D(fake*2-1)
    sr,cl,lay=S(spatial(mask),cat,layout);sf,_,_=S(spatial(fmask),cat,layout)
    sm,_,_=S(spatial(mask),(cat+1)%4,layout)
    dl=F.relu(1-dr).mean()+F.relu(1+df).mean()+F.relu(1-sr).mean()+.5*F.relu(1+sf).mean()+.5*F.relu(1+sm).mean()+F.cross_entropy(cl,cat)+.5*layloss(lay,layout)
    assert torch.isfinite(dl);dl.backward()
    if od is not None:
        torch.nn.utils.clip_grad_norm_(list(D.parameters())+list(S.parameters()),5,error_if_nonfinite=True);od.step()
    for m in (D,S):m.eval().requires_grad_(False);m.zero_grad(set_to_none=True)
    G.zero_grad(set_to_none=True)
    fake,fmask,prob,kd,_=G(s,cat,layout,z,palette)
    sr,cl,lay=S(spatial(fmask),cat,layout)
    adv=-D(fake*2-1).mean()-sr.mean();sem=F.cross_entropy(cl,cat)+.5*layloss(lay,layout)
    distill=(1-F.cosine_similarity(kd,teacher)).mean()
    # Source-specific latent posterior, not one shared zero-latent reconstruction.
    zz,mu,lv=G.posterior(mask,torch.randn_like(z))
    _,_,recon,_,_=G(s,cat,layout,zz,palette)
    rec=multiscale_reconstruction(recon,mask)
    kl=.5*(mu.square()+lv.exp()-1-lv).mean()
    # Separate latent regression on coarse generated structure; train both directions.
    inferred,_=G.geo(prob)
    latent=F.smooth_l1_loss(inferred,z)
    _,_,other,_,_=G(s,cat,layout,-z,palette)
    diversity=F.relu(.07-coarse_distance(prob,other)).mean()
    area=F.l1_loss(prob.mean((2,3)),mask.mean((2,3)))
    # Boundary variation at coarse scale is not rewarded directly.
    sharp=(prob*(1-prob)).mean()
    gl=adv+2*sem+.5*distill+2*rec+.05*kl+2*latent+4*diversity+.5*area+.1*sharp
    assert torch.isfinite(gl);gl.backward()
    grad=torch.nn.utils.clip_grad_norm_(G.parameters(),5,error_if_nonfinite=True)
    assert all(p.grad is None for m in (D,S) for p in m.parameters())
    if og is not None:og.step()
    return {k:float(v.detach()) for k,v in dict(d=dl,g=gl,adv=adv,semantic=sem,kd=distill,multiscale_rec=rec,kl=kl,latent_regression=latent,coarse_diversity=diversity,area=area,sharp=sharp,grad=grad).items()}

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

"""Same 295 sources, same 16 probes, same 500 update budget. No held-out data."""
from pathlib import Path
import argparse,json,sys,time,random,hashlib
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.nn import functional as F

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
    qc=prepare(d,v);print('V5 weak label QC',qc,flush=True)
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if dry:torch.set_num_threads(2);dev='cpu'
    else:
        assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
        dev='cuda'
    G=HierarchicalGAN(len(v)+2).to(dev);D=ImageD().to(dev);S=StructureD().to(dev)
    groups=[np.flatnonzero(d['category']==k).tolist() for k in range(4)];rng=random.Random(42)
    if dry:
        b=tensor_batch(d,[g[0] for g in groups],dev)
        m=backward(G,D,S,b,torch.randn(4,100));assert all(np.isfinite(x) for x in m.values())
        G.eval()
        with torch.no_grad():
            z=torch.randn(4,100);a,ma,*_=G(b[0],b[1],b[2],z,b[5]);c,mb,*_=G(b[0],b[1],b[2],z,1-b[5])
            assert torch.equal(ma,mb) and not torch.equal(a,c)
        result=dict(status='PASS_REAL_DATA_NO_OPTIMIZATION',metrics=m,qc=qc,params_G=sum(p.numel() for p in G.parameters()),params_D=sum(p.numel() for p in D.parameters())+sum(p.numel() for p in S.parameters()),optimizer_steps=0)
        print(json.dumps(result),flush=True);Path(__file__).with_name('V5_REAL_DATA_SMOKE.json').write_text(json.dumps(result,indent=2));return
    out=Path('/kaggle/working/sf_hierarchical_v5');out.mkdir(exist_ok=False)
    for f,obj in [('probes',probes),('vocab',v),('provenance',prov),('weak_label_qc',qc)]: (out/(f+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    og=torch.optim.Adam(G.parameters(),lr=1e-4,betas=(0.0,.99));od=torch.optim.Adam(list(D.parameters())+list(S.parameters()),lr=2e-4,betas=(0.0,.99))
    start=time.monotonic();snapshots(G,d,probes,out,0,dev)
    for step in range(1,501):
        idx=[rng.choice(g) for g in groups];m=backward(G,D,S,tensor_batch(d,idx,dev),torch.randn(4,100,device=dev),og,od)
        if step%25==0:
            row=dict(step=step,elapsed_s=time.monotonic()-start,**m)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(row,flush=True)
        if step in (100,500):
            snapshots(G,d,probes,out,step,dev)
            torch.save(dict(architecture='hierarchical_v5_full',G=G.state_dict(),D=D.state_dict(),S=S.state_dict(),og=og.state_dict(),od=od.state_dict(),vocab=v,seed=42,step=step,provenance=prov),out/f'checkpoint_step{step}.pt')
    (out/'completion.json').write_text(json.dumps(dict(status='COMPLETE',optimizer_steps_G=500,optimizer_steps_joint_D=500,elapsed_s=time.monotonic()-start,gpu=torch.cuda.get_device_name(),semantic_validated=False,heldout_evaluation=False,explicit_palette=True,full_image_only=True),indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args()
    root=Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('train_arrays.npz')).parent
    main(root,a.dry)