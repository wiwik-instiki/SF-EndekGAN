"""V4 grounded structural GAN, exploratory pilot, no semantic claim."""
import torch
from torch import nn
import torch.nn.functional as F
from sf_endekgan_candidate import SemanticStudent,ResidualUp
class GroundedGAN(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.enc=SemanticStudent(vocab)
        self.cat=nn.Embedding(4,32);self.layout=nn.Embedding(3,16)
        self.fuse=nn.Linear(128+32+16+100,128)
        self.fc=nn.Linear(100+128,128*4*4)
        self.up=nn.ModuleList(ResidualUp(a,b) for a,b in zip([128,128,64,32,16],[128,64,32,16,16]))
        self.mask=nn.Conv2d(16,4,3,padding=1)
        self.texture=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.LeakyReLU(.2),nn.Conv2d(16,3,3,padding=1),nn.Tanh())
    def forward(self,s,cat,layout,z,palette):
        c,kd=self.enc(s)
        c=self.fuse(torch.cat([c,self.cat(cat),self.layout(layout),z],1))
        x=self.fc(torch.cat([z,c],1)).reshape(-1,128,4,4)
        for b in self.up:x=b(x,c)
        prob=self.mask(x).softmax(1)
        hard=F.one_hot(prob.argmax(1),4).permute(0,3,1,2).to(prob.dtype)
        # Forward hard regions, backward soft gradients. Real/fake use same discrete representation.
        mask=hard+prob-prob.detach()
        residual=.04*self.texture(x)
        img=(torch.einsum('bkhw,bkc->bchw',mask,palette)+residual).clamp(0,1)
        return img,mask,prob,kd,residual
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
def backward(G,D,S,b,z,og=None,od=None):
    s,cat,layout,real,mask,palette,teacher=b
    for m in (D,S):m.train().requires_grad_(True);m.zero_grad(set_to_none=True)
    with torch.no_grad():fake,fmask,*_=G(s,cat,layout,z,palette)
    dr=D(real*2-1);df=D(fake*2-1)
    sr,cl,lay=S(mask,cat,layout);sf,_,_=S(fmask,cat,layout)
    wrong=(cat+1)%4
    sm,_,_=S(mask,wrong,layout)
    # Different category labels are category-level proxy mismatches, not instance-level proof.
    dl=F.relu(1-dr).mean()+F.relu(1+df).mean()+F.relu(1-sr).mean()+.5*F.relu(1+sf).mean()+.5*F.relu(1+sm).mean()+F.cross_entropy(cl,cat)+.5*layloss(lay,layout)
    assert torch.isfinite(dl);dl.backward()
    if od is not None:
        torch.nn.utils.clip_grad_norm_(list(D.parameters())+list(S.parameters()),5,error_if_nonfinite=True);od.step()
    for m in (D,S):m.eval().requires_grad_(False);m.zero_grad(set_to_none=True)
    G.zero_grad(set_to_none=True)
    fake,fmask,prob,kd,res=G(s,cat,layout,z,palette)
    sr,cl,lay=S(fmask,cat,layout)
    adv=-D(fake*2-1).mean()-sr.mean()
    sem=F.cross_entropy(cl,cat)+.5*layloss(lay,layout)
    distill=(1-F.cosine_similarity(kd,teacher)).mean()
    # No pixel reconstruction. Match weak region occupancy, not fixed spatial positions.
    area=F.l1_loss(prob.mean((2,3)),mask.mean((2,3)))
    _,_,prob2,_,_=G(s,cat,layout,-z,palette)
    diversity=F.relu(.05-(prob-prob2).abs().mean((1,2,3))).mean()
    # Encourage region assignment confidence, not a semantic segmentation claim.
    sharp=(prob*(1-prob)).mean()
    gl=adv+2*sem+.5*distill+area+2*diversity+.2*sharp
    assert torch.isfinite(gl);gl.backward()
    grad=torch.nn.utils.clip_grad_norm_(G.parameters(),5,error_if_nonfinite=True)
    assert all(p.grad is None for m in (D,S) for p in m.parameters())
    if og is not None:og.step()
    return {k:float(v.detach()) for k,v in dict(d=dl,g=gl,adv=adv,semantic=sem,kd=distill,area=area,diversity=diversity,sharp=sharp,grad=grad).items()}
