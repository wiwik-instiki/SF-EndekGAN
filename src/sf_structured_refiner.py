"""Candidate semantic-controlled periodic GAN refinement. Synthetic shape/invariant tests ONLY."""
from pathlib import Path
import json,torch
from torch import nn
import torch.nn.functional as F
from sf_endekgan_candidate import SemanticStudent,Discriminator
class CircularBlock(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.conv=nn.Conv2d(cin,cout,3,padding=1,padding_mode='circular');self.style=nn.Linear(228,2*cout)
    def forward(self,x,c):
        a,b=self.style(c).chunk(2,1)
        return F.leaky_relu(F.instance_norm(self.conv(x))*(1+a[:,:,None,None])+b[:,:,None,None],.2)
class PeriodicRefiner(nn.Module):
    """Predict a shared bounded texture field; color composition is explicit."""
    def __init__(self):
        super().__init__();self.z=nn.Linear(100,16);self.a=CircularBlock(17,32);self.b=CircularBlock(32,32);self.c=CircularBlock(32,16);self.out=nn.Conv2d(16,1,3,padding=1,padding_mode='circular')
    def forward(self,mask,z,structure_code,palette):
        # mask: one fundamental repeat tile. palette: [batch, background/foreground, RGB] in [0,1].
        h,w=mask.shape[-2:]
        x=torch.cat([mask,self.z(z)[:,:,None,None].expand(-1,-1,h,w)],1)
        style=torch.cat([structure_code,z],1)
        field=self.out(self.c(self.b(self.a(x,style),style),style)).tanh()
        bg,fg=palette.unbind(1)
        base=bg[:,:,None,None]*(1-mask)+fg[:,:,None,None]*mask
        # fixed modest range for feasibility; tune only on validation, not on test.
        tile=(base+0.08*field).clamp(0,1)
        return tile,field
def cf_loss(field_a,field_b):
    # same structure + same latent, only palette changed: invariant residual field
    return F.l1_loss(field_a,field_b)
if __name__=='__main__':
    torch.set_num_threads(2);torch.manual_seed(42)
    g=PeriodicRefiner().eval();mask=torch.zeros(1,1,32,32);mask[:,:,8:24,10:22]=1
    z=torch.randn(1,100);c=torch.randn(1,128)
    red=torch.tensor([[[.1,.1,.1],[.75,.15,.15]]]);blue=torch.tensor([[[.1,.1,.1],[.15,.35,.75]]])
    with torch.inference_mode():
        a,fa=g(mask,z,c,red);b,fb=g(mask,z,c,blue)
        shifted,_=g(torch.roll(mask,7,-1),z,c,red)
        different,_=g(mask,torch.randn_like(z),c,red)
        cf=float(cf_loss(fa,fb));equiv=float((shifted-torch.roll(a,7,-1)).abs().max())
        report=dict(status='SYNTHETIC_SMOKE_PASS',trainable_refiner_parameters=sum(p.numel() for p in g.parameters()),color_edit_texture_invariance=cf,cyclic_translation_equivariance_max_error=equiv,output_shape=list(a.shape),latent_change_mean_abs=float((a-different).abs().mean()),optimizer_steps=0,trained_checkpoint=False,semantic_validated=False)
    assert cf==0 and equiv<1e-5 and a.shape==(1,3,32,32) and report['latent_change_mean_abs']>1e-4
    Path(__file__).with_name('STRUCTURED_REFINER_SMOKE.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)