"""Dual-path SF-EndekGAN candidate; no trained weights.
Routes: full image or square repeat cell of 16, 32, 64 pixels.
Route supervision requires reviewed labels; no automatic pHash/correlation labels.
"""
from pathlib import Path
import json, torch
from torch import nn
import torch.nn.functional as F
from sf_learned_structure import StructureGAN
from sf_endekgan_candidate import Discriminator
from sf_repeat_counterfactual import color_intervention_loss
ROUTES=(128,16,32,64)
class DualPathGAN(StructureGAN):
    def __init__(self,vocab):
        super().__init__(vocab)
        self.router=nn.Linear(128,len(ROUTES))
        self.full_refiner=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.LeakyReLU(.2),nn.Conv2d(16,3,3,padding=1),nn.Tanh())
    def structure(self,cs,z):
        x=self.fc(torch.cat([z,cs],1)).reshape(-1,128,4,4)
        for b in self.up:x=b(x,cs)
        return x
    def route(self,cs):
        return self.router(cs)
    def decode_routed(self,cs,cp,z,route_ids):
        x=self.structure(cs,z)
        pal=self.palette(cp).sigmoid().reshape(-1,4,3)
        images=[];logits=[];residuals=[]
        for i,r in enumerate(route_ids.tolist()):
            n=ROUTES[r];h=x[i:i+1]
            if r!=0:h=F.adaptive_avg_pool2d(h,(n,n))
            log=self.mask(h)
            residual=.08*(self.full_refiner(h) if r==0 else self.refiner(h))
            cell=(torch.einsum('bkhw,bkc->bchw',log.softmax(1),pal[i:i+1])+residual).clamp(0,1)
            k=128//n
            images.append(cell.repeat(1,1,k,k));logits.append(log.repeat(1,1,k,k));residuals.append(residual.repeat(1,1,k,k))
        return torch.cat(images),torch.cat(logits),pal,torch.cat(residuals)
    def predict(self,s,p,z,min_confidence=.6):
        cs,cp,_,_=self.encode(s,p)
        probs=self.route(cs).softmax(1);confidence,r=probs.max(1)
        r=torch.where(confidence>=min_confidence,r,torch.zeros_like(r))
        return self.decode_routed(cs,cp,z,r),r,confidence
def conditional_d_loss(D,real,fake,c):
    # No unverified mismatch negatives or forced contrastive pairs.
    a,_=D(real*2-1,c.detach());b,_=D(fake.detach()*2-1,c.detach())
    return F.relu(1-a).mean()+F.relu(1+b).mean()
def generator_loss(G,D,b,z):
    s,p,real,masks,pal,ts,tp,conf,route,edit,slot,target,has_edit=b
    cs,cp,ks,kp=G.encode(s,p)
    condition=G.condition(torch.cat([cs,cp],1))
    fake,_,pred,_=G.decode_routed(cs,cp,z,route)
    score,_=D(fake*2-1,condition)
    # Reconstruction uses fixed zero latent, while adversarial sampling uses random latent.
    recon,aux,auxpal,_=G.decode_routed(cs,cp,torch.zeros_like(z),route)
    struct=(conf*F.cross_entropy(aux,masks.argmax(1),reduction='none').mean((1,2))).mean()
    palette=(conf*(auxpal-pal).abs().mean((1,2))).mean()
    kd=(1-F.cosine_similarity(ks,ts)).mean()+(1-F.cosine_similarity(kp,tp)).mean()
    fake2,*_=G.decode_routed(cs,cp,-z,route)
    diversity=F.relu(.015-(fake-fake2).abs().mean((1,2,3))).mean()
    routing=F.cross_entropy(G.route(cs),route)
    cf_target=pred.sum()*0;cf_preserve=pred.sum()*0
    if has_edit.any():
        # Each counterfactual is independently reviewed for slot identity and unchanged attributes.
        ce,_=G.encoder(edit[has_edit])
        edited=G.palette(ce).sigmoid().reshape(-1,4,3)
        _,terms=color_intervention_loss(pred[has_edit],edited,slot[has_edit],target[has_edit])
        cf_target=terms['target'];cf_preserve=terms['preserve']
    terms=dict(adv=-score.mean(),structure=struct,palette=palette,kd=kd,diversity=diversity,
               reconstruction=F.l1_loss(recon,real),routing=routing,cf_target=cf_target,cf_preserve=cf_preserve)
    loss=terms['adv']+.5*struct+2*palette+.5*kd+diversity+.5*terms['reconstruction']+routing+cf_target+cf_preserve
    return loss,terms
def smoke():
    torch.manual_seed(42);torch.set_num_threads(2)
    G=DualPathGAN(256);D=Discriminator();B=2
    s=torch.tensor([[2,3,0],[4,5,6]]);p=torch.tensor([[7,8,0],[9,10,11]])
    edit=torch.tensor([[7,12,0],[9,13,11]])
    z=torch.randn(B,100);route=torch.tensor([0,2]);real=torch.rand(B,3,128,128)
    masks=F.one_hot(torch.randint(0,4,(B,128,128)),4).permute(0,3,1,2).float()
    pal=torch.rand(B,4,3);ts=F.normalize(torch.randn(B,384),dim=1);tp=F.normalize(torch.randn(B,384),dim=1)
    b=(s,p,real,masks,pal,ts,tp,torch.ones(B),route,edit,torch.tensor([1,2]),torch.tensor([[.1,.2,.8],[.8,.2,.1]]),torch.tensor([True,True]))
    with torch.no_grad():
        cs,cp,_,_=G.encode(s,p);fake,*_=G.decode_routed(cs,cp,z,route);c=G.condition(torch.cat([cs,cp],1))
    dl=conditional_d_loss(D,real,fake,c);dl.backward()
    dg=[v.grad for v in D.parameters() if v.grad is not None]
    assert dg and all(torch.isfinite(x).all() for x in dg)
    D.requires_grad_(False);D.zero_grad(set_to_none=True)
    gl,terms=generator_loss(G,D,b,z);gl.backward()
    groups={}
    for key,mod in [('router',G.router),('full_refiner',G.full_refiner),('periodic_refiner',G.refiner),('palette',G.palette),('encoder',G.encoder)]:
        grads=[v.grad for v in mod.parameters() if v.grad is not None]
        assert grads and all(torch.isfinite(x).all() for x in grads)
        groups[key]=sum(float(x.abs().sum()) for x in grads)
        assert groups[key]>0
    assert all(v.grad is None for v in D.parameters())
    G.eval()
    with torch.no_grad():
        cs,cp,_,_=G.encode(s,p);_,cq,_,_=G.encode(s,edit)
        a,ma,pa,ra=G.decode_routed(cs,cp,z,route);b2,mb,pb,rb=G.decode_routed(cs,cq,z,route)
        assert torch.equal(ma,mb) and torch.equal(ra,rb)
        assert torch.equal(a[1,:,:32,:32],a[1,:,32:64,32:64])
        assert not torch.equal(a[0,:,:32,:32],a[0,:,32:64,32:64])
        for i,n in enumerate(ROUTES[1:],1):
            x,*_=G.decode_routed(cs[:1],cp[:1],z[:1],torch.tensor([i]))
            assert torch.equal(x[:,:,:n,:n],x[:,:,n:2*n,n:2*n])
        _,r,_=G.predict(s,p,z,min_confidence=1.1)
        assert (r==0).all()
    report=dict(status='PASS_SYNTHETIC_ONLY',routes=list(ROUTES),output_shape=list(a.shape),gradient_l1=groups,
        losses={k:float(v.detach()) for k,v in terms.items()},d_loss=float(dl.detach()),g_loss=float(gl.detach()),
        periodic_repeat_exact=True,full_image_not_forced_periodic=True,palette_edit_geometry_preserved=True,
        low_confidence_fallback=True,optimizer_steps=0,trained=False,limitations='Discrete square periods only; no verified labels or trained routing; synthetic inputs and teacher vectors. Repeated tile does not establish seam quality.')
    Path(__file__).with_name('DUAL_PATH_SMOKE.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':smoke()
