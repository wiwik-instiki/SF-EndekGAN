"""Post-hoc read-only condition/phase sensitivity audit. No training."""
from pathlib import Path
import json
import numpy as np
import torch
from v13_a2_stability import Warp,grid,jacobian,hardstats
p=Path(__file__).parent/'V13_STAGE_A2'
torch.set_num_threads(2)
rows=[]
with torch.no_grad():
    for bi in range(7):
        ck=torch.load(p/'v13_stage_a2'/f'group_{bi:02d}.pt',map_location='cpu',weights_only=True)
        n=ck['coeff'].shape[0];m=Warp(n).double();m.coeff.data.copy_(ck['coeff'])
        q=grid(n,128,'cpu',torch.float64)
        inside=q[0].square().sum(-1)<=.55**2
        _,J,_=jacobian(m,q)
        s=torch.linalg.svdvals(J);k=s[...,0]/s[...,1]
        theta=torch.arange(4096,dtype=torch.float64)*2*torch.pi/4096
        c=.55*torch.stack((theta.cos(),theta.sin()),-1)[None].expand(n,-1,-1)
        contour,jc,_=jacobian(m,c)
        sc=torch.linalg.svdvals(jc);kc=sc[...,0]/sc[...,1]
        phase=[]
        for r in (64,128):
            for ox,oy in ((-.25,-.25),(-.25,.25),(.25,-.25),(.25,.25)):
                g=grid(n,r,'cpu',torch.float64)+torch.tensor([ox,oy])*2/r
                logits,_=m.logits(g)
                h=[hardstats(x) for x in (logits>=0).reshape(n,r,r).numpy()]
                phase.append([bool(x['pass'] and not x['border_touch']) for x in h])
        for j in range(n):
            kin=k[j,inside];kout=k[j,~inside]
            rows.append(dict(max_inside=float(kin.max()),max_outside=float(kout.max()),p99_inside=float(torch.quantile(kin,.99)),max_contour=float(kc[j].max()),min_inside_singular=float(s[j,inside,1].min()),contour_max_abs=float(contour[j].abs().max()),phase_pass=sum(x[j] for x in phase)))
result=dict(scope='post-hoc sensitivity audit on same fit-only shapes; not a preregistered gate or independent validation',targets=len(rows),max_inside=max(r['max_inside'] for r in rows),max_outside=max(r['max_outside'] for r in rows),max_contour=max(r['max_contour'] for r in rows),median_p99_inside=float(np.median([r['p99_inside'] for r in rows])),inside_over3=sum(r['max_inside']>3 for r in rows),min_inside_singular=min(r['min_inside_singular'] for r in rows),max_contour_abs=max(r['contour_max_abs'] for r in rows),phase_pass=sum(r['phase_pass'] for r in rows),phase_total=len(rows)*8,all_phase_shapes=sum(r['phase_pass']==8 for r in rows))
assert len(rows)==51
(p/'CONDITION_AUDIT.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
