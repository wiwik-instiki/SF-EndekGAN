"""V5 exploratory hierarchical geometry GAN. Weak color regions, not motif annotations."""
import torch
from torch import nn
from torch.nn import functional as F
from sf_endekgan_candidate import SemanticStudent,ResidualUp
from sf_grounded_v4 import ImageD,StructureD,layloss
from sf_v6_motif_supervision import grounding_loss,descriptor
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
def backward(G,D,S,b,z,idx,anchors,pairs,edges,og=None,od=None):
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
    recon_img,_,recon,_,_=G(s,cat,layout,zz,palette)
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
    anchor,repeat,nroi,nrep=grounding_loss(recon_img,real,idx,anchors,pairs)
    rel=[]
    for j,i in enumerate(idx):
        for a,b in edges.get(i,[]):
            ba,bb=anchors[i][a],anchors[i][b]
            fa,fb=descriptor(recon_img[j:j+1],ba),descriptor(recon_img[j:j+1],bb)
            ra,rb=descriptor(real[j:j+1],ba).detach(),descriptor(real[j:j+1],bb).detach()
            rel.append(F.smooth_l1_loss(fa-fb,ra-rb))
    spatial_relation=torch.stack(rel).mean() if rel else recon_img.sum()*0
    gl=gl+2*anchor+2*repeat+spatial_relation
    assert torch.isfinite(gl);gl.backward()
    grad=torch.nn.utils.clip_grad_norm_(G.parameters(),5,error_if_nonfinite=True)
    assert all(p.grad is None for m in (D,S) for p in m.parameters())
    if og is not None:og.step()
    return {k:float(v.detach()) for k,v in dict(d=dl,g=gl,adv=adv,semantic=sem,kd=distill,multiscale_rec=rec,kl=kl,latent_regression=latent,coarse_diversity=diversity,area=area,sharp=sharp,grad=grad,anchor=anchor,repeat=repeat,spatial_relation=spatial_relation).items()} | dict(anchor_boxes=nroi,repeat_pairs=nrep,anchor_relations=len(rel))
