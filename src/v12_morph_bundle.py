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

"""Differentiable outer-contour descriptors; no handcrafted class templates."""
import torch
import torch.nn.functional as F
import numpy as np

def morphology(p):
    # Soft boundary, centered normalized coordinates, rotation-invariant radial harmonics.
    q=sharpen(p)
    n,h,w=q.shape[0],q.shape[-2],q.shape[-1]
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=q.device,dtype=q.dtype),torch.linspace(-1,1,w,device=q.device,dtype=q.dtype),indexing='ij')
    q=q[:,0];mass=q.sum((1,2)).clamp_min(1e-6)
    cx=(q*xx).sum((1,2))/mass;cy=(q*yy).sum((1,2))/mass
    x=xx-cx[:,None,None];y=yy-cy[:,None,None]
    vx=(q*x.square()).sum((1,2))/mass;vy=(q*y.square()).sum((1,2))/mass;cxy=(q*x*y).sum((1,2))/mass
    var=(vx+vy).clamp_min(1e-5)
    anis=(torch.sqrt((vx-vy).square()+4*cxy.square()+1e-8)/var).clamp_max(1)
    radius=torch.sqrt(x.square()+y.square()+1e-7)
    edge=(F.max_pool2d(q[:,None],3,1,1)+F.max_pool2d(-q[:,None],3,1,1))[:,0].clamp_min(0)
    em=edge.sum((1,2)).clamp_min(1e-6)
    rr=radius/torch.sqrt(var)[:,None,None]
    mean=(edge*rr).sum((1,2))/em
    spread=torch.sqrt((edge*(rr-mean[:,None,None]).square()).sum((1,2))/em+1e-7)
    compact=(em/mass.sqrt()).clamp_max(20)/10
    out=[anis,(vx-vy)/var,2*cxy/var,mean,spread,compact, mass/(h*w)]
    # Angular power of boundary and radius-weighted contour. These encode shape, not cultural labels.
    cs=x/radius;sn=y/radius;ck=torch.ones_like(cs);sk=torch.zeros_like(sn)
    for k in range(1,13):
        ck,sk=ck*cs-sk*sn,sk*cs+ck*sn
        if k not in (2,3,4,5,6,8,10,12):continue
        for weight in (edge,edge*rr):
            norm=weight.sum((1,2)).clamp_min(1e-6)
            a=(weight*ck).sum((1,2))/norm;b=(weight*sk).sum((1,2))/norm
            out.append(torch.sqrt(a.square()+b.square()+1e-8))
    return torch.stack(out,1)

def fit_morph_bank(m,cat,src):
    f=morphology(m).detach()
    # Every source has equal weight, even if represented by multiple crops.
    keys=sorted(set(zip(cat.tolist(),src.tolist())))
    bank=torch.stack([f[np.flatnonzero((cat==k)&(src==s))].mean(0) for k,s in keys])
    mu=bank.mean(0);sd=bank.std(0,unbiased=False).clamp_min(.035)
    bc=torch.tensor([k for k,s in keys],device=m.device)
    return mu,sd,(bank-mu)/sd,bc,keys

def morph_dist(f,mu,sd,bank,bc):
    x=(f-mu)/sd
    # Robust squared feature distance, normalized by descriptor dimension.
    dist=F.smooth_l1_loss(x[:,None,:].expand(-1,len(bank),-1),bank[None].expand(len(x),-1,-1),reduction='none').mean(2)
    # Nearest real fit source per class; no exact target mask at inference.
    return torch.stack([dist[:,bc==k].min(1).values for k in range(4)],1)

def morph_objective(p,raw,m,cat,mu,sd,bank,bc):
    # Posterior receives paired shape descriptors. Prior gets a nearest-source margin, not a fixed class silhouette.
    fd=morphology(p);ft=morphology(m).detach()
    reconstruction=F.smooth_l1_loss((fd-mu)/sd,(ft-mu)/sd)
    prior=morph_dist(morphology(raw),mu,sd,bank,bc);target=cat.repeat_interleave(4)
    pos=prior.gather(1,target[:,None]).squeeze(1)
    neg=prior.masked_fill(F.one_hot(target,4).bool(),float('inf')).min(1).values
    margin=F.relu(pos-neg+.10).mean()
    return reconstruction+pos.mean()+margin,dict(morph_rec=float(reconstruction.detach()),morph_prior=float(pos.mean().detach()),morph_margin=float(margin.detach()))

def loo_morph(m,cat,src):
    # Source-held-out fit-only diagnostic; all normalization recomputed inside each fold.
    pred=[];truth=[]
    for s in sorted(set(src.tolist())):
        i=np.flatnonzero(src==s);j=np.flatnonzero(src!=s)
        mu,sd,bank,bc,keys=fit_morph_bank(m[j],cat[j],src[j])
        scores=morph_dist(morphology(m[i]),mu,sd,bank,bc).mean(0)
        pred.append(int(scores.argmin()));truth.append(int(cat[i[0]]))
    cm=np.zeros((4,4),int)
    for a,b in zip(truth,pred):cm[a,b]+=1
    return dict(source_count=len(truth),correct=sum(a==b for a,b in zip(truth,pred)),confusion=cm.tolist(),macro_recall=float(np.mean(np.diag(cm)/cm.sum(1))),scope='Fit-only leave-one-source-out diagnostic; not independent classification accuracy.')

"""V12 matched-budget morphology pilot; both arms retain V11 topology loss."""
from pathlib import Path
import argparse,json,hashlib,time,random,itertools
import numpy as np,torch
import torch.nn.functional as F
from scipy.ndimage import label
from PIL import Image,ImageDraw
def softdice(a,b):
 return (2*(a*b).sum((-1,-2,-3))+1)/((a+b).sum((-1,-2,-3))+1)
def sharpen(p):
 x=p.pow(4);y=(1-p).pow(4);return x/(x+y).clamp_min(1e-8)
def topology(p):
 # Probabilistic digital Euler characteristic, 8-connected foreground/4-connected background.
 q=F.pad(sharpen(F.avg_pool2d(p,2)),(1,1,1,1))
 a,b,c,d=q[:,:,:-1,:-1],q[:,:,:-1,1:],q[:,:,1:,:-1],q[:,:,1:,1:]
 r=[a,b,c,d];n1=sum(r[i]*torch.prod(torch.stack([1-r[j] for j in range(4) if j!=i]),0) for i in range(4))
 n3=sum((1-r[i])*torch.prod(torch.stack([r[j] for j in range(4) if j!=i]),0) for i in range(4))
 nd=a*d*(1-b)*(1-c)+b*c*(1-a)*(1-d)
 e=(n1-n3-2*nd).sum((1,2,3))/4
 # Soft geodesic support propagation from maximum foreground probability.
 s=sharpen(F.avg_pool2d(p,4));seed=F.one_hot(s.flatten(1).argmax(1),num_classes=256).reshape_as(s).to(s)
 reach=s*seed
 for _ in range(16):reach=torch.minimum(s,F.max_pool2d(reach,3,stride=1,padding=1))
 disconnect=((s-reach).relu().sum((1,2,3))/s.sum((1,2,3)).clamp_min(1e-6)).mean()
 return disconnect,F.smooth_l1_loss(e,torch.ones_like(e))
def hardstats(m):
 a=m.astype(bool);l,n=label(a,structure=np.ones((3,3)));counts=np.bincount(l.ravel())[1:]
 h,nh=label(~a);edge=set(np.r_[h[0],h[-1],h[:,0],h[:,-1]]);holes=sum(i not in edge for i in range(1,nh+1))
 return dict(components=int(n),holes=int(holes),largest_fraction=float(counts.max()/a.sum()) if n else 0.,pass_envelope=bool(n==1 and holes==0),area=float(a.mean()))
def main(root,dry):
 def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
 assert all(sha(root/k)==v for k,v in json.loads((root/'SHA256SUMS.json').read_text()).items())
 d=dict(np.load(root/'morph.npz'));v=json.loads((root/'vocab.json').read_text());qc=json.loads((root/'qc.json').read_text());dev='cpu' if dry else 'cuda'
 if dry:torch.set_num_threads(2)
 else:assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
 fit=np.flatnonzero(d['split']==0);probe=np.flatnonzero(d['split']==2);legacy=np.flatnonzero(d['split']==1)
 assert len(fit)==51 and len(probe)==8 and len(legacy)==7 and not set(d['source'][fit])&set(d['source'][probe]) and not set(d['source'][legacy])&set(d['source'][probe])
 def t(k,i):return torch.from_numpy(d[k][i]).to(dev)
 fm=t('mask',fit).float().unsqueeze(1);pt=t('mask',probe).float().unsqueeze(1);txt=t('txt',probe).long()
 names=['bunga','burung','roset','belah ketupat']
 mu_m,sd_m,bank_m,bc_m,_=fit_morph_bank(fm,d['cat'][fit],d['source'][fit]);loo=loo_morph(fm,d['cat'][fit],d['source'][fit])
 def tok(k):
  a=[v[w] for w in ['motif']+names[k].split()];return a+[0]*(12-len(a))
 tt=torch.tensor([tok(k) for k in range(4)],device=dev)
 proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][fit]==k)&(d['source'][fit]==s))]).mean(0) for s in np.unique(d['source'][fit][d['cat'][fit]==k])]).mean(0) for k in range(4)])
 def load(n='topology'):
  c=torch.load(root/'parent_topology.pt',map_location='cpu',weights_only=True);assert c['config']=='topology' and c['seed']==42 and c['steps']==200 and c['vocab']==v
  m=V8Shape(len(v)+2).to(dev);m.load_state_dict(c['state'],strict=True);return m
 def objective(model,ids,use_morph):
  t0=t('txt',ids).long();m=t('mask',ids).float().unsqueeze(1);cat=t('cat',ids).long()
  p,mu,lv=model(t0,m);pm,pl=model.prior_stats(t0)
  kl=.5*(pl-lv+(lv.exp()+(mu-pm).square())*torch.exp(-pl)-1).mean()
  rec=F.binary_cross_entropy(p,m)+(1-softdice(p,m)).mean()
  z=torch.randn(len(ids)*4,32,device=dev);raw=model.decode(t0.repeat_interleave(4,0),z)
  a=raw.reshape(len(ids),4,1,64,64)
  # Best-of-four source coverage; other latents not forced to reproduce same target.
  err=1-softdice(a,m[:,None]);best=err.min(1).values.mean()
  c=coarse(raw);logit=F.normalize(c,dim=1)@F.normalize(proto,dim=1).T/.10
  contrast=F.cross_entropy(logit,cat.repeat_interleave(4))
  group=c.reshape(len(ids),4,-1);dist=torch.stack([(group[:,i]-group[:,j]).abs().mean(1) for i,j in itertools.combinations(range(4),2)],1)
  div=F.relu(.045-dist).mean();area=F.l1_loss(c.mean(1),proto[cat].mean(1).repeat_interleave(4))
  latent=F.smooth_l1_loss(model.latent_recover(c),z)
  # Edge agreement for posterior and closest prior, both configurations identical.
  idx=err.argmin(1);pick=a[torch.arange(len(ids),device=dev),idx]
  edge=lambda x:F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)
  bd=(F.l1_loss(edge(p),edge(m))+F.l1_loss(edge(pick),edge(m)))/2
  base=rec+.10*kl+1.5*best+.5*contrast+2*div+area+.10*latent+.25*bd
  con,eu=topology(torch.cat([p,raw]))
  morph,parts=morph_objective(p,raw,m,cat,mu_m,sd_m,bank_m,bc_m)
  return base+1.0*con+.10*eu+(.5*morph if use_morph else 0),dict(base=float(base.detach()),connectivity=float(con.detach()),euler=float(eu.detach()),morphology=float(morph.detach()),**parts)
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
 O=Path(__file__).parent/'V12_DRY' if dry else Path('/kaggle/working/v12_morph');O.mkdir(exist_ok=True,parents=True)
 def evaluate(m,stage):
  m.eval();out=O/stage;out.mkdir(exist_ok=True);stats={};maps=[];preds=[]
  with torch.inference_mode():
   rec,_,_=m(txt,pt,False)
   for k,n in enumerate(names):
    a=(m.decode(tt[k:k+1].repeat(8,1),z)>=.5).float();maps.append(a)
    h=[hardstats(x[0].cpu().numpy()) for x in a];target=pt[np.flatnonzero(d['cat'][probe]==k)]
    # Mean best-of-8 coverage and mean all-sample overlap on source-disjoint probe; not classifier accuracy.
    sim=torch.stack([iou(a,t.expand_as(a)) for t in target.unsqueeze(1)])
    allsim=torch.stack([iou(a,t.expand_as(a)).mean() for t in pt.unsqueeze(1)])
    scores=[float(allsim[np.flatnonzero(d['cat'][probe]==j)].mean()) for j in range(4)]
    stats[n]=dict(envelope_pass=sum(x['pass_envelope'] for x in h),mean_components=float(np.mean([x['components'] for x in h])),mean_holes=float(np.mean([x['holes'] for x in h])),largest_fraction=float(np.mean([x['largest_fraction'] for x in h])),mean_area=float(np.mean([x['area'] for x in h])),probe_best_of8_iou=float(sim.max(1).values.mean()),probe_all_iou=float(sim.mean()),probe_category_scores=scores,nearest_probe_class=names[int(np.argmax(scores))],fit_descriptor_match=int((morph_dist(morphology(a),mu_m,sd_m,bank_m,bc_m).argmin(1)==k).sum()),within_category_iou=float(np.mean([float(iou(a[i:i+1],a[j:j+1])[0]) for i,j in itertools.combinations(range(8),2)])))
    for j in range(8):Image.fromarray(a[j,0].mul(255).byte().cpu().numpy()).save(out/f'prior_{k}_{j}.png')
   stats['summary']=dict(flower_rosette_margin=float(.5*((stats['bunga']['probe_category_scores'][0]-stats['bunga']['probe_category_scores'][2])+(stats['roset']['probe_category_scores'][2]-stats['roset']['probe_category_scores'][0]))),fit_descriptor_matches=sum(stats[n]['fit_descriptor_match'] for n in names),probe_posterior_dice=aggregate(dice(rec,pt),d['source'][probe]),probe_posterior_iou=aggregate(iou(rec,pt),d['source'][probe]),prior_envelope_pass=sum(stats[n]['envelope_pass'] for n in names),prior_probe_macro_iou=float(np.mean([stats[n]['probe_all_iou'] for n in names])),prior_probe_best_of8_macro_iou=float(np.mean([stats[n]['probe_best_of8_iou'] for n in names])),nearest_probe_class_matches=sum(stats[n]['nearest_probe_class']==n for n in names),cross_category_iou=float(np.mean([float(iou(maps[i],maps[j]).mean()) for i,j in itertools.combinations(range(4),2)])))
  return stats
 # Unit check topology statistic on hard connected square vs two separated squares.
 a=torch.zeros(2,1,64,64,device=dev);a[0,:,12:52,12:52]=1;a[1,:,8:20,8:20]=1;a[1,:,40:52,40:52]=1
 good=topology(a[:1]);bad=topology(a[1:]);assert float(good[0])<1e-6 and float(good[1])<1e-6 and float(bad[0])>.1 and float(bad[1])>.1
 start=time.perf_counter();results={'v11':evaluate(load(),'v11')}
 configs=['control','morph'];logs={}
 for config in configs:
  torch.manual_seed(42);rng=random.Random(42);m=load()
  def batch():
   ids=[]
   for k in range(4):
    a=fit[d['cat'][fit]==k];s=rng.choice(sorted(set(d['source'][a].tolist())));ids.append(rng.choice(a[d['source'][a]==s].tolist()))
   return np.array(ids)
  m.train()
  if dry:
   loss,parts=objective(m,batch(),config=='morph');loss.backward();g=sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None)**.5
   assert torch.isfinite(loss) and 0<g<float('inf');results[config]=dict(loss=float(loss.detach()),gradient_norm=g,**parts);continue
  opt=torch.optim.AdamW(m.parameters(),lr=1e-4);logs[config]=[]
  for step in range(1,201):
   opt.zero_grad(set_to_none=True);loss,parts=objective(m,batch(),config=='morph');assert torch.isfinite(loss)
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   if step%20==0:logs[config].append(dict(step=step,loss=float(loss.detach()),**parts));print(config,logs[config][-1],flush=True)
  torch.save(dict(config=config,steps=200,seed=42,vocab=v,state=m.state_dict(),parent_sha256=sha(root/'parent_topology.pt')),O/f'{config}_step200.pt')
  results[config]=evaluate(m,config)
 result=dict(status='PASS_REAL_DATA' if dry else 'COMPLETE_V12_DIAGNOSTIC',gpu='CPU smoke only' if dry else torch.cuda.get_device_name(0),elapsed=time.perf_counter()-start,morph_loo=loo,optimizer_steps=0 if dry else 400,seed=42,results=results,logs=logs,qc=qc,topology_unit=dict(connected=[float(x) for x in good],disconnected=[float(x) for x in bad]),scope='External envelope only; both arms start from same V11 topology weights and retain topology loss, source-balanced fit, 200 steps each; only addition .5 morphology loss. Eight new weak probe targets from four original training-pool sources; not official independent test. Seven legacy probes excluded from fit. Descriptor LOO is fit-only; nearest probe class is silhouette similarity proxy, not semantic or cultural accuracy. No periodic renderer.')
 (O/('SMOKE.json' if dry else 'results.json')).write_text(json.dumps(result,indent=2));print(json.dumps({n:x.get('summary',x) for n,x in results.items()},indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args();main(Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('morph.npz')).parent,a.dry)
