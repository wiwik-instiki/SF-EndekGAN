"""V8 experimental components: conditional Gaussian prior, prototype contrast and relative geometry."""
import torch
from torch import nn
import torch.nn.functional as F
from kaggle_v7_components import ShapeBranch as V7Shape, LayoutBranch as V7Layout, TextureBranch as V7Texture, mae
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
