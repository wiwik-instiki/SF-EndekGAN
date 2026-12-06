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

"""Separate V7 component diagnostics on private weak targets, not full GAN."""
from pathlib import Path
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image,ImageDraw

class TextCondition(nn.Module):
    def __init__(self,vocab,n=24):
        super().__init__();self.student=SemanticStudent(vocab,max_len=12);self.proj=nn.Linear(128,n)
        # No teacher-distillation target in this narrow diagnostic.
        self.student.distill.requires_grad_(False)
    def forward(self,t):return self.proj(self.student(t)[0])
class ShapeBranch(nn.Module):
    def __init__(self,v):
        super().__init__();self.text=TextCondition(v)
        self.enc=nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(16,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(4096,64))
        self.fc=nn.Linear(56,64*8*8)
        self.dec=nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1))
    def decode(self,t,z):return self.dec(self.fc(torch.cat([self.text(t),z],1)).reshape(-1,64,8,8)).sigmoid()
    def forward(self,t,m,sample=True):
        mu,lv=self.enc(m).chunk(2,1);lv=lv.clamp(-6,2)
        z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        return self.decode(t,z),mu,lv
class LayoutBranch(nn.Module):
    def __init__(self,v):
        super().__init__();self.text=TextCondition(v);self.arr=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,8))
    def forward(self,t):
        a=self.arr(self.text(t)).reshape(-1,2,4)
        return torch.cat([a[:,:,:2].sigmoid()*1.6-.8,.08+.84*a[:,:,2:].sigmoid()],2)
class TextureBranch(nn.Module):
    def __init__(self,v):
        super().__init__();self.text=TextCondition(v)
        self.enc=nn.Sequential(nn.Conv2d(4,16,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(16,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,32,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(2048,16))
        self.fc=nn.Linear(40,16*8*8)
        self.dec=nn.Sequential(nn.ConvTranspose2d(16,16,4,2,1),nn.SiLU(),nn.ConvTranspose2d(16,8,4,2,1),nn.SiLU(),nn.ConvTranspose2d(8,3,4,2,1),nn.Tanh())
    def forward(self,t,m,rgb):
        pal=(rgb*m).sum((2,3))/m.sum((2,3)).clamp_min(1)
        z=self.enc(torch.cat([rgb*m,m],1))
        out=(pal[:,:,None,None]+.20*self.dec(self.fc(torch.cat([self.text(t),z],1)).reshape(-1,16,8,8))).clamp(0,1)
        return out,pal[:,:,None,None].expand_as(rgb)
def dice(p,m):
    a=p>=.5;b=m>=.5
    return (2*(a&b).sum((1,2,3))+1e-6)/((a.sum((1,2,3))+b.sum((1,2,3))).clamp_min(1))
def iou(p,m):
    a=p>=.5;b=m>=.5
    return (a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1)
def mae(p,m,r):return ((p-r).abs()*m).sum((1,2,3))/(3*m.sum((1,2,3)).clamp_min(1))
def sloss(p,m,mu,lv):return F.binary_cross_entropy(p,m)+(1-(2*(p*m).sum((1,2,3))+1)/((p+m).sum((1,2,3))+1)).mean()+.01*.5*(mu.square()+lv.exp()-1-lv).mean()
def aggregate(values,src):
    a=values.detach().cpu().numpy();return float(np.mean([a[src==i].mean() for i in np.unique(src)]))

"""V8 experimental components: conditional Gaussian prior, prototype contrast and relative geometry."""
import torch
from torch import nn
import torch.nn.functional as F
V7Shape=ShapeBranch;V7Layout=LayoutBranch;V7Texture=TextureBranch
class V8Shape(V7Shape):
    def __init__(self,v):
        super().__init__(v);self.prior=nn.Linear(24,64)
        self.latent_recover=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,32))
    def prior_stats(self,t):
        mu,lv=self.prior(self.text(t)).chunk(2,1)
        return mu,lv.clamp(-4,1)
    def _decode(self,t,z):
        return self.dec(self.fc(torch.cat([self.text(t),z],1)).reshape(-1,64,8,8)).sigmoid()
    def decode(self,t,z):
        mu,lv=self.prior_stats(t)
        return self._decode(t,mu+torch.exp(.5*lv)*z)
    def forward(self,t,m,sample=True):
        mu,lv=self.enc(m).chunk(2,1);lv=lv.clamp(-6,2)
        z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        return self._decode(t,z),mu,lv
def coarse(m):return F.avg_pool2d(m,4).flatten(1)
def shape_objective(model,t,m,cat,proto):
    p,mu,lv=model(t,m);pm,pl=model.prior_stats(t)
    kl=.5*(pl-lv+(lv.exp()+(mu-pm).square())*torch.exp(-pl)-1).mean()
    rec=F.binary_cross_entropy(p,m)+(1-(2*(p*m).sum((1,2,3))+1)/((p+m).sum((1,2,3))+1)).mean()
    z=torch.randn(len(t),32,device=t.device);a=model.decode(t,z);b=model.decode(t,-z)
    pa=coarse(a);pb=coarse(b)
    # Fixed, source-balanced real shape prototypes, only fit sources.
    # Four distinct category prototypes; not an independent semantic classifier.
    logits=F.normalize(pa,dim=1)@F.normalize(proto,dim=1).T/.10
    contrast=F.cross_entropy(logits,cat)
    latent=F.smooth_l1_loss(model.latent_recover(pa),z)
    diversity=F.relu(.06-(pa-pb).abs().mean(1)).mean()
    area=F.l1_loss(pa.mean(1),proto[cat].mean(1))
    # Keep prior maps near binary without prescribing shape templates.
    sharp=(a*(1-a)).mean()
    return rec+.10*kl+.5*contrast+latent+4*diversity+area+.1*sharp
class V8Layout(V7Layout):
    def forward(self,t):
        a=self.arr(self.text(t))
        # Positive horizontal displacement and signed vertical displacement.
        delta=torch.stack([.06+1.44*a[:,2].sigmoid(),1.50*a[:,3].tanh()],1)
        mid=a[:,:2].tanh()*(.9-delta.abs()/2)
        centers=torch.stack([mid-delta/2,mid+delta/2],1)
        ext=.08+.84*a[:,4:].reshape(-1,2,2).sigmoid()
        return torch.cat([centers,ext],2)
def layout_objective(p,target,l):
    pd=p[:,1,:2]-p[:,0,:2];td=target[:,1,:2]-target[:,0,:2]
    ratio=pd[:,1].abs()/(pd[:,0].abs()+pd[:,1].abs()+1e-6)
    # Soft orientation constraints, not fixed layout by construction.
    ang= torch.where(l==0,F.relu(ratio-.2113),F.relu(.366-ratio)+F.relu(ratio-.634))
    return F.smooth_l1_loss(p,target)+F.smooth_l1_loss(pd,td)+.20*ang.mean()
class V8Texture(V7Texture):
    def __init__(self,v):
        super().__init__(v)
        # Initialize residual output at zero (constant palette reference).
        nn.init.zeros_(self.dec[-2].weight);nn.init.zeros_(self.dec[-2].bias)
def texture_objective(p,m,r):
    loss=mae(p,m,r).mean()
    for s in (2,4,8):
        w=F.avg_pool2d(m,s)
        a=F.avg_pool2d(p*m,s);b=F.avg_pool2d(r*m,s)
        loss=loss+.25*(a-b).abs().sum()/(3*w.sum().clamp_min(1))
    # Mask both sides of a finite difference; do not supervise artificial edges.
    wx=m[:,:,:,1:]*m[:,:,:,:-1];wy=m[:,:,1:,:]*m[:,:,:-1,:]
    dx=((p[:,:,:,1:]-p[:,:,:,:-1])-(r[:,:,:,1:]-r[:,:,:,:-1])).abs()*wx
    dy=((p[:,:,1:,:]-p[:,:,:-1,:])-(r[:,:,1:,:]-r[:,:,:-1,:])).abs()*wy
    return loss+.25*(dx.sum()+dy.sum())/(3*(wx.sum()+wy.sum()).clamp_min(1))

"""V9 selective fusion diagnostic. Frozen spatial parent; fresh texture decoder; separate shape fine-tune."""
from pathlib import Path
import argparse,json,hashlib,random,time
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from PIL import Image,ImageDraw
class V9Texture(nn.Module):
 def __init__(self,v):
  super().__init__();self.text=TextCondition(v,24)
  self.cond=nn.Linear(27,16)
  self.net=nn.Sequential(nn.Conv2d(19,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,3,3,padding=1),nn.Tanh())
  nn.init.zeros_(self.net[-2].weight);nn.init.zeros_(self.net[-2].bias)
 def forward(self,t,m,pal):
  b=len(t);c=self.cond(torch.cat([self.text(t),pal],1))[:,:,None,None].expand(b,16,64,64)
  xx=torch.linspace(-1,1,64,device=m.device);y,x=torch.meshgrid(xx,xx,indexing='ij');xy=torch.stack([x,y])[None].expand(b,2,64,64)
  residual=self.net(torch.cat([m,xy,c],1));residual=residual-(residual*m).sum((2,3),keepdim=True)/m.sum((2,3),keepdim=True).clamp_min(1)
  return (pal[:,:,None,None]+.10*residual).clamp(0,1)
def v9_shape_loss(model,t,m,cat,proto):
 # Preserve V8 posterior objective and train sampled prior directly.
 loss=shape_objective(model,t,m,cat,proto)
 # best-of-four for each source: one prior sample must cover target; avoid forcing all latents to identical targets.
 tt=t.repeat_interleave(4,0);z=torch.randn(len(tt),32,device=t.device)
 q=model.decode(tt,z).reshape(len(t),4,1,64,64);target=m[:,None]
 diceerr=1-(2*(q*target).sum((2,3,4))+1)/((q+target).sum((2,3,4))+1)
 coarseq=F.avg_pool2d(q.flatten(0,1),4).reshape(len(t),4,-1)
 # Upper bound on pairwise similarity via coarse L1 margin. Still susceptible to nonsemantic variation.
 distances=torch.stack([(coarseq[:,i]-coarseq[:,j]).abs().mean(1) for i in range(4) for j in range(i+1,4)],1)
 return loss+1.5*diceerr.min(1).values.mean()+2*F.relu(.07-distances).mean()
def composite(shape,texture,placement,bg):
 b=len(shape);p=placement.reshape(-1,4);c=p[:,:2];s=p[:,2:].clamp_min(.05);zero=torch.zeros_like(s[:,0])
 theta=torch.stack([1/s[:,0],zero,-c[:,0]/s[:,0],zero,1/s[:,1],-c[:,1]/s[:,1]],1).reshape(-1,2,3)
 grid=F.affine_grid(theta,(b*2,1,128,128),align_corners=False)
 alpha=F.grid_sample(shape.repeat_interleave(2,0),grid,align_corners=False).reshape(b,2,1,128,128)
 colors=F.grid_sample((shape*texture).repeat_interleave(2,0),grid,align_corners=False).reshape(b,2,3,128,128)
 canvas=bg[:,:,None,None].expand(b,3,128,128)
 for i in range(2):canvas=canvas*(1-alpha[:,i])+colors[:,i]
 return canvas,1-(1-alpha[:,0])*(1-alpha[:,1])
"""V10 controlled shape fine-tuning and explicit geometry-only lattice diagnostic."""
from pathlib import Path
import json,hashlib,random,time,itertools,argparse,math
import numpy as np,torch
from PIL import Image,ImageDraw
import torch.nn.functional as F
def sep(model,t,proto,z):
 a=coarse(model.decode(t.repeat_interleave(len(z),0),z.repeat(4,1))).reshape(4,len(z),-1)
 p=proto
 def si(x,y):return (x*y).sum(-1)/(x+y-x*y).sum(-1).clamp_min(1e-6)
 log=F.normalize(a.flatten(0,1),dim=-1)@F.normalize(p,dim=-1).T/.10
 contrast=F.cross_entropy(log,torch.arange(4,device=z.device).repeat_interleave(len(z)))
 overlap=torch.stack([F.relu(si(a[i],a[j])-si(p[i],p[j])-.03).mean() for i,j in itertools.combinations(range(4),2)]).mean()
 area=F.l1_loss(a.mean(-1),p.mean(-1)[:,None].expand(4,len(z)))
 return contrast+4*overlap+2*area
def extent(mask,width,height):
 y,x=torch.where(mask[0,0]>=.5)
 if not len(x):raise ValueError('empty shape')
 e=mask.new_tensor([width/128*64/float(x.max()-x.min()+1),height/128*64/float(y.max()-y.min()+1)])
 if not bool(((e>0)&(e<=1)).all()):raise ValueError('unsupported scale')
 return e
def lattice(mask,tex,basis,e,bg):
 B=basis.T;assert float(torch.linalg.det(B).abs())>=144
 # bound lattice enumeration for any allowed scale
 corners=mask.new_tensor([[-128,-128],[-128,128],[128,-128],[128,128]])
 ij=torch.linalg.solve(B,corners.T).T;lo=ij.floor().amin(0).int().tolist();hi=ij.ceil().amax(0).int().tolist()
 centers=torch.cartesian_prod(torch.arange(lo[0],hi[0]+1,device=mask.device),torch.arange(lo[1],hi[1]+1,device=mask.device)).to(mask.dtype)@B.T/64
 centers=centers[(centers.abs()<=1+e).all(1)];assert 0<len(centers)<=256
 out=bg.reshape(1,3,1,1).expand(1,3,128,128).clone();u=mask.new_zeros((1,1,128,128));over=0.
 for c in centers:
  z=e.new_zeros(());theta=torch.stack([1/e[0],z,-c[0]/e[0],z,1/e[1],-c[1]/e[1]]).reshape(1,2,3)
  grid=F.affine_grid(theta,(1,1,128,128),align_corners=False)
  a=F.grid_sample(mask,grid,align_corners=False);rgb=F.grid_sample(mask*tex,grid,align_corners=False)
  over=over+float((u*a).mean());out=out*(1-a)+rgb;u=1-(1-u)*(1-a)
 return out,u,len(centers),over
def repeat_mae(a,basis):
 vals=[]
 for dx,dy in basis:
  dx=int(dx);dy=int(dy);x=max(0,dx);X=min(128,128+dx);y=max(0,dy);Y=min(128,128+dy)
  vals.append(float((a[...,y:Y,x:X]-a[...,y-dy:Y-dy,x-dx:X-dx]).abs().mean()))
 return vals
def main(root,dry):
 def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
 assert all(sha(root/k)==v for k,v in json.loads((root/'SHA256SUMS.json').read_text()).items())
 q=json.loads((root/'qc.json').read_text());d=dict(np.load(root/'components.npz'));v=json.loads((root/'vocab.json').read_text())
 dev='cpu' if dry else 'cuda'
 if dry:torch.set_num_threads(2)
 else:assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
 torch.manual_seed(42);rng=random.Random(42)
 sh=V8Shape(len(v)+2).to(dev);sp=V8Layout(len(v)+2).to(dev);tx=V9Texture(len(v)+2).to(dev)
 for n,m in [('shape',sh),('layout',sp),('texture',tx)]:
  ck=torch.load(root/f'parent_{n}.pt',map_location='cpu',weights_only=True);assert ck['vocab']==v and ck['seed']==42 and ck['steps']==200
  m.load_state_dict(ck['state'],strict=True);assert all(torch.isfinite(a).all() for a in ck['state'].values())
 sp.eval().requires_grad_(False);tx.eval().requires_grad_(False)
 f=np.flatnonzero(d['split']==0);a=np.flatnonzero(d['split']==1);assert len(f)==58 and len(a)==16 and not set(d['source'][f])&set(d['source'][a])
 def imgs(i):return torch.from_numpy(d['txt'][i]).long().to(dev),torch.from_numpy(d['mask'][i]).float().unsqueeze(1).to(dev)
 _,fm=imgs(f)
 proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][f]==k)&(d['source'][f]==s))]).mean(0) for s in np.unique(d['source'][f][d['cat'][f]==k])]).mean(0) for k in range(4)])
 names=['bunga','burung','roset','belah ketupat']
 def tok(s):
  x=[v[w] for w in s.split()];return x+[0]*(12-len(x))
 tt=torch.tensor([tok('motif '+n) for n in names],device=dev)
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
 O=Path(__file__).parent/'V10_DRY' if dry else Path('/kaggle/working/v10_periodic');O.mkdir(exist_ok=True,parents=True)
 def evaluate(stage):
  sh.eval();out=O/stage;out.mkdir(exist_ok=True);pr=[];metrics={}
  with torch.inference_mode():
   t,m=imgs(a);p,_,_=sh(t,m,False);metrics.update(dice=aggregate(dice(p,m),d['source'][a]),iou=aggregate(iou(p,m),d['source'][a]))
   for k,n in enumerate(names):
    mask=sh.decode(tt[k:k+1].repeat(8,1),z);hard=(mask>=.5).float();pr.append(hard)
    for j in range(8):Image.fromarray(hard[j,0].mul(255).byte().cpu().numpy()).save(out/f'prior_{k}_{j}.png')
   metrics['cross_category_iou']=float(np.mean([float(iou(pr[i],pr[j]).mean()) for i,j in itertools.combinations(range(4),2)]))
   metrics['within_category_iou']={n:float(np.mean([float(iou(pr[k][i:i+1],pr[k][j:j+1])[0]) for i,j in itertools.combinations(range(8),2)])) for k,n in enumerate(names)}
   metrics['foreground_by_class']={n:float(pr[k].mean()) for k,n in enumerate(names)}
   records=[]
   for g in q['render_proxies']:
    B=torch.tensor(g['basis'],dtype=torch.float32,device=dev)
    for j in range(2):
     mask=pr[3][j:j+1]
     try:e=extent(mask,*q['scale_px']['3'])
     except ValueError as ex:records.append(dict(proxy=g['id'],seed=j,status=str(ex)));continue
     alphas=[]
     for color,palette in [('red',[.85,.1,.12]),('blue',[.1,.24,.85])]:
      pal=torch.tensor([palette],device=dev);tex=tx(tt[3:4],mask,pal);bg=torch.full((3,),.045,device=dev)
      im,u,count,over=lattice(mask,tex,B,e,bg);alphas.append(u)
      # V9 two-instance comparator uses same mask, text, texture and latent; no claim of learned periodicity.
      pos=sp(torch.tensor([tok('motif belah ketupat layout baris horizontal')],device=dev))
      _,base=composite(mask,tex,pos,bg[None])
      Image.fromarray(im[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()).save(out/f"{g['id']}_{j}_{color}.png")
      records.append(dict(proxy=g['id'],seed=j,color=color,coverage=float((u>.5).float().mean()),two_instance_coverage=float((base>.5).float().mean()),overlap_proxy=over,candidate_instances=count,repeat_alpha_mae=repeat_mae(u,g['basis']),repeat_rgb_mae=repeat_mae(im,g['basis']),edge_gap=float((im[...,0]-im[...,-1]).abs().mean())))
     assert torch.equal(*alphas)
   metrics['geometry']=records;metrics['abstain_categories']=names[:3]
  return metrics
 before=evaluate('parent')
 def loss():
  ids=[]
  for k in range(4):
   x=f[d['cat'][f]==k];s=rng.choice(sorted(set(d['source'][x].tolist())));ids.append(rng.choice(x[d['source'][x]==s].tolist()))
  i=np.array(ids);t,m=imgs(i);cat=torch.from_numpy(d['cat'][i]).long().to(dev)
  return shape_objective(sh,t,m,cat,proto)+sep(sh,tt,proto,torch.randn(4,32,device=dev))
 sh.train();l=loss();assert torch.isfinite(l);l.backward()
 grad=sum(float(p.grad.square().sum()) for p in sh.parameters() if p.grad is not None)**.5;assert 0<grad<float('inf')
 if dry:
  assert len(before['geometry'])==8 and all('coverage' in x for x in before['geometry'])
  (O/'SMOKE.json').write_text(json.dumps(dict(status='PASS_REAL_DATA',optimizer_steps=0,grad=grad,metrics=before),indent=2));print('PASS',grad,[(x['proxy'],x['coverage'],x['two_instance_coverage'],x['overlap_proxy']) for x in before['geometry']]);return
 opt=torch.optim.AdamW(sh.parameters(),lr=1e-4);logs=[];start=time.monotonic()
 for step in range(1,201):
  opt.zero_grad(set_to_none=True);l=loss();assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(sh.parameters(),5,error_if_nonfinite=True);opt.step()
  if step%20==0:logs.append(dict(step=step,loss=float(l.detach())));print(logs[-1],flush=True)
 torch.save(dict(branch='shape',steps=200,seed=42,vocab=v,state=sh.state_dict(),parent_hashes={k:sha(root/f'parent_{k}.pt') for k in ('shape','layout','texture')}),O/'shape_step200.pt')
 after=evaluate('candidate')
 (O/'results.json').write_text(json.dumps(dict(status='COMPLETE_V10_DIAGNOSTIC',steps=200,seed=42,gpu=torch.cuda.get_device_name(),elapsed=time.monotonic()-start,before=before,after=after,logs=logs,scope='One seed, reused internal weak-mask audit, explicit geometry proxy only; no learned lattice or full GAN. No cultural expert evaluation.'),indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args();main(Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('components.npz')).parent,a.dry)
