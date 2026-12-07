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
