"""Learned 4-region structure candidate: no procedural templates in generator."""
import torch
from torch import nn
import torch.nn.functional as F
from sf_endekgan_candidate import SemanticStudent,ResidualUp,Discriminator,contrastive
class StructureGAN(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.encoder=SemanticStudent(vocab)
        self.fc=nn.Linear(228,128*4*4)
        self.up=nn.ModuleList(ResidualUp(a,b) for a,b in zip([128,128,64,32,16],[128,64,32,16,16]))
        self.mask=nn.Conv2d(16,4,3,padding=1)
        self.palette=nn.Sequential(nn.Linear(128,64),nn.LeakyReLU(.2),nn.Linear(64,12))
        self.refiner=nn.Sequential(nn.Conv2d(16,16,3,padding=1,padding_mode='circular'),nn.LeakyReLU(.2),nn.Conv2d(16,3,3,padding=1,padding_mode='circular'),nn.Tanh())
        self.condition=nn.Linear(256,128)
    def encode(self,s,p):
        cs,ts=self.encoder(s);cp,tp=self.encoder(p)
        return cs,cp,ts,tp
    def decode(self,cs,cp,z,palette_override=None):
        x=self.fc(torch.cat([z,cs],1)).reshape(-1,128,4,4)
        for b in self.up:x=b(x,cs)
        logits=self.mask(x);mask=logits.softmax(1);palette=self.palette(cp).sigmoid().reshape(-1,4,3) if palette_override is None else palette_override
        base=torch.einsum('bkhw,bkc->bchw',mask,palette)
        residual=.08*self.refiner(x)
        return (base+residual).clamp(0,1),logits,palette,residual
    def forward(self,s,p,z):
        cs,cp,ts,tp=self.encode(s,p)
        im,logits,pal,res=self.decode(cs,cp,z)
        return im,logits,pal,res,self.condition(torch.cat([cs,cp],1)),ts,tp
def d_loss(D,real,fake,c,neg,allowed):
    sr,vr=D(real*2-1,c.detach());sf,_=D(fake.detach()*2-1,c.detach())
    sn,_=D(real*2-1,neg.detach())
    return F.relu(1-sr).mean()+.5*F.relu(1+sf).mean()+.5*F.relu(1+sn).mean()+.1*contrastive(vr,c.detach(),allowed)
def g_loss(G,D,b,z,allowed):
    s,p,real,masks,pal,teacher_s,teacher_p,confidence=b
    cs,cp,ts,tp=G.encode(s,p);c=G.condition(torch.cat([cs,cp],1))
    fake,logits,pred,res=G.decode(cs,cp,z)
    score,features=D(fake*2-1,c)
    # Weak targets are auxiliary, not semantic segmentation ground truth.
    recon,aux,auxpal,_=G.decode(cs,cp,torch.zeros_like(z))
    mask_err=F.cross_entropy(aux,masks.argmax(1),reduction='none').mean((1,2))
    pal_err=(auxpal-pal).abs().mean((1,2))
    loss_struct=(confidence*mask_err).mean();loss_pal=(confidence*pal_err).mean()
    kd=(1-F.cosine_similarity(ts,teacher_s)).mean()+(1-F.cosine_similarity(tp,teacher_p)).mean()
    fake2,_,_,_=G.decode(cs,cp,-z)
    diversity=F.relu(.015-(fake-fake2).abs().mean((1,2,3))).mean()
    # No learned CF claim: explicit palette override preserves structural path by design.
    terms=dict(adv=-score.mean(),align=contrastive(features,c,allowed),structure=loss_struct,palette=loss_pal,kd=kd,diversity=diversity,reconstruction=F.l1_loss(recon,real))
    total=terms['adv']+.1*terms['align']+.5*loss_struct+2*loss_pal+.5*kd+diversity+.5*terms['reconstruction']
    return total,terms
def smoke():
    import json
    from pathlib import Path
    torch.manual_seed(42);torch.set_num_threads(2)
    G=StructureGAN(256);D=Discriminator();B=2
    s=torch.tensor([[2,3,0],[4,5,6]]);p=torch.tensor([[7,8,0],[9,10,11]])
    z=torch.randn(B,100);real=torch.rand(B,3,128,128)
    m=F.one_hot(torch.randint(0,4,(B,128,128)),4).permute(0,3,1,2).float()
    pal=torch.rand(B,4,3);ts=F.normalize(torch.randn(B,384),dim=1);tp=F.normalize(torch.randn(B,384),dim=1)
    allowed=torch.ones(B,B,dtype=torch.bool);conf=torch.ones(B)
    with torch.no_grad():im,_,_,_,c,_,_=G(s,p,z)
    dl=d_loss(D,real,im,c,c.flip(0),allowed);dl.backward()
    dg=sum(x.grad is not None and bool(torch.isfinite(x.grad).all()) for x in D.parameters())
    for x in D.parameters():x.grad=None;x.requires_grad_(False)
    gl,terms=g_loss(G,D,(s,p,real,m,pal,ts,tp,conf),z,allowed);gl.backward()
    gg=sum(x.grad is not None and bool(torch.isfinite(x.grad).all()) for x in G.parameters())
    assert torch.isfinite(gl) and torch.isfinite(dl) and gg>0 and dg>0 and im.shape==(B,3,128,128)
    assert all(x.grad is None for x in D.parameters())
    G.eval()
    with torch.no_grad():
        cs,cp,_,_=G.encode(s,p);a,ma,pa,ra=G.decode(cs,cp,z);b,mb,pb,rb=G.decode(cs,cp,z,1-pa)
    assert torch.equal(ma,mb) and torch.equal(ra,rb)
    report=dict(status='SYNTHETIC_FORWARD_BACKWARD_PASS',optimizer_steps=0,generated_shape=list(im.shape),generator_and_encoder_params=sum(x.numel() for x in G.parameters()),discriminator_params=sum(x.numel() for x in D.parameters()),finite_G_gradient_tensors=gg,finite_D_gradient_tensors=dg,d_loss=float(dl.detach()),g_loss=float(gl.detach()),terms={k:float(v.detach()) for k,v in terms.items()},explicit_palette_override_geometry_invariant=True,trained_checkpoint=False,limitations='Synthetic only; dummy vocabulary, random teacher vectors; no learned attribute accuracy or periodicity demonstrated.')
    Path(__file__).with_name('LEARNED_STRUCTURE_SMOKE.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':smoke()
