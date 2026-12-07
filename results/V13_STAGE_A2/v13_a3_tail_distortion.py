"""V13 A3 candidate tail-risk distortion loss; untrained; no optimizer in smoke."""
import math
import torch
import torch.nn.functional as F
from v13_a2_stability import Warp,grid,jacobian

def risk(v):
    # Per-target top 5% plus worst sampled violation; no batch dilution.
    k=max(1,math.ceil(v.shape[1]*.05))
    return .5*v.topk(k,dim=1).values.mean(1)+.5*v.amax(1)

def distortion_loss(model):
    n=model.n;dev=model.coeff.device;dt=model.coeff.dtype
    g=grid(n,32,dev,dt)
    inside=g[0].square().sum(-1)<=.55**2
    theta=torch.arange(512,device=dev,dtype=dt)*(2*math.pi/512)
    contour=.55*torch.stack((theta.cos(),theta.sin()),-1)[None].expand(n,-1,-1)
    groups=(g[:,inside],contour,g[:,~inside])
    vals=[]
    for pts in groups:
        xy,J,ld=jacobian(model,pts)
        # q=kappa+1/kappa; log q avoids unstable SVD gradients at identity.
        logq=torch.log(J.square().sum((-1,-2)).clamp_min(1e-12))-ld
        shape=F.relu(logq-math.log(3+1/3)).square()
        area=F.relu(ld.abs()-math.log(4)).square()
        vals.append(risk(shape+area))
    # Separately balance foreground, contour, background. Not a hard bound.
    return (vals[0]+vals[1]+.25*vals[2]).mean()

def smoke():
    torch.manual_seed(42);torch.set_num_threads(2)
    result={}
    for mode in ('identity','nonidentity'):
        m=Warp(4).double()
        if mode=='nonidentity':
            with torch.no_grad():m.coeff.normal_(0,.4)
        loss=distortion_loss(m);loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(m.coeff.grad).all()
        if mode=='identity':assert loss.item()<1e-12
        else:assert loss.item()>0 and m.coeff.grad.norm().item()>0
        result[mode]=dict(loss=loss.item(),grad_norm=m.coeff.grad.norm().item())
    return dict(status='SMOKE_PASS',optimizer_steps=0,synthetic=True,results=result)

if __name__=='__main__':
    import json
    from pathlib import Path
    r=smoke()
    (Path(__file__).parent/'V13_STAGE_A2'/'A3_TAIL_SMOKE.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
