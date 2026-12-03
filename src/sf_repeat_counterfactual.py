"""Candidate learned repeat-cell path; synthetic gradient checks only."""
from pathlib import Path
import json,torch
from torch import nn
import torch.nn.functional as F
from sf_learned_structure import StructureGAN
class RepeatStructureGAN(StructureGAN):
    def decode_cell(self,cs,cp,z,palette_override=None):
        x=self.fc(torch.cat([z,cs],1)).reshape(-1,128,4,4)
        for block in self.up:x=block(x,cs)
        x=F.adaptive_avg_pool2d(x,(32,32))
        logits=self.mask(x);mask=logits.softmax(1)
        pal=self.palette(cp).sigmoid().reshape(-1,4,3) if palette_override is None else palette_override
        residual=.08*self.refiner(x)
        cell=(torch.einsum('bkhw,bkc->bchw',mask,pal)+residual).clamp(0,1)
        return cell,logits,pal,residual
    def decode(self,cs,cp,z,palette_override=None):
        cell,logits,pal,res=self.decode_cell(cs,cp,z,palette_override)
        return cell.repeat(1,1,4,4),logits.repeat(1,1,4,4),pal,res.repeat(1,1,4,4)
def color_intervention_loss(pal_a,pal_b,slot,target_rgb):
    """Target slot and RGB must be reviewed; no automatic semantic slot assignment."""
    if slot.dtype!=torch.long or not bool(((slot>=0)&(slot<4)).all()):raise ValueError('invalid reviewed slot')
    if not bool(((target_rgb>=0)&(target_rgb<=1)).all()):raise ValueError('invalid RGB')
    select=F.one_hot(slot,4).bool()
    target=F.l1_loss(pal_b[select],target_rgb)
    preservation=F.l1_loss(pal_b[~select],pal_a.detach()[~select])
    return target+preservation,{'target':target,'preserve':preservation}
def smoke():
    torch.manual_seed(42);torch.set_num_threads(2)
    g=RepeatStructureGAN(256).eval()
    s=torch.tensor([[2,3,0],[4,5,0]]);p=torch.tensor([[6,7,0],[8,9,0]]);q=torch.tensor([[6,10,0],[8,11,0]])
    z=torch.randn(2,100)
    cs,cp,_,_=g.encode(s,p);_,cq,_,_=g.encode(s,q)
    a,ma,pa,ra=g.decode(cs,cp,z);b,mb,pb,rb=g.decode(cs,cq,z)
    loss,terms=color_intervention_loss(pa,pb,torch.tensor([1,2]),torch.tensor([[.1,.2,.8],[.8,.2,.1]]))
    loss.backward()
    grads=[v.grad for v in g.palette.parameters()]
    assert all(x is not None and torch.isfinite(x).all() for x in grads)
    assert sum(float(x.abs().sum()) for x in grads)>0
    assert torch.equal(ma,mb) and torch.equal(ra,rb)
    assert torch.equal(a[:,:,:32,:32],a[:,:,32:64,32:64])
    report=dict(status='SYNTHETIC_PASS',shape=list(a.shape),tile_size=32,repeat_grid=[4,4],geometry_invariant_under_palette_text=True,repeat_exact=True,cf_loss=float(loss.detach()),target_term=float(terms['target'].detach()),preserve_term=float(terms['preserve'].detach()),palette_gradient_l1=sum(float(x.abs().sum()) for x in grads),optimizer_steps=0,trained=False,limitations='Fixed square 32px repeat prototype; no learned period selection, reviewed slot mapping, seam proof, real-data training or semantic accuracy.')
    Path(__file__).with_name('REPEAT_CF_SMOKE.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':smoke()
