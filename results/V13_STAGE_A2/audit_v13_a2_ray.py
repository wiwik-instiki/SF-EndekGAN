"""Post-hoc fit-only coefficient-ray diagnostic, no optimizer, no held-out targets."""
from pathlib import Path
import json
import numpy as np
import torch
from v13_a2_stability import Warp,grid,jacobian,hardstats,sha
root=Path(__file__).parent
data=root/'KAGGLE_V12_MORPH_PRIVATE'
base=root/'V13_STAGE_A2'
assert all(sha(data/k)==v for k,v in json.loads((data/'SHA256SUMS.json').read_text()).items())
integrity=json.loads((base/'INTEGRITY.json').read_text())
with np.load(data/'morph.npz') as d:
    fit=np.flatnonzero(d['split']==0)
    assert len(fit)==51 and not set(d['source'][fit])&set(d['source'][d['split']!=0])
    masks=d['mask'][fit].astype(bool);src=d['source'][fit];cat=d['cat'][fit]
torch.set_num_threads(2)
results=[]
with torch.no_grad():
    for alpha in (0.,.25,.5,.75,1.):
        rows=[]
        for bi,batch in enumerate(np.array_split(np.arange(51),7)):
            f=base/'v13_stage_a2'/f'group_{bi:02d}.pt'
            assert sha(f)==integrity['checkpoint_sha256'][f.name]
            ck=torch.load(f,map_location='cpu',weights_only=True)
            n=len(batch);m=Warp(n).double();m.coeff.copy_(ck['coeff'].double()*alpha)
            g=grid(n,64,'cpu',torch.float64)
            logits,_=m.logits(g);pred=(logits>=0).reshape(n,64,64).numpy()
            hi,_=m.logits(grid(n,128,'cpu',torch.float64))
            high=(hi>=0).reshape(n,128,128).numpy()
            q=grid(n,64,'cpu',torch.float64);inside=q[0].square().sum(-1)<=.55**2
            th=torch.arange(1024,dtype=torch.float64)*2*torch.pi/1024
            c=.55*torch.stack((th.cos(),th.sin()),-1)[None].expand(n,-1,-1)
            xy,J,ld=jacobian(m,torch.cat((q,c),1))
            sv=torch.linalg.svdvals(J);k=sv[...,0]/sv[...,1]
            for j,i in enumerate(batch):
                a,b=hardstats(pred[j]),hardstats(high[j])
                rows.append(dict(iou=float((pred[j]&masks[i]).sum()/max(1,(pred[j]|masks[i]).sum())),top64=a['pass'],top128=b['pass'],border64=a['border_touch'],max_inside=float(k[j,:4096][inside].max()),p99_inside=float(torch.quantile(k[j,:4096][inside],.99)),max_contour=float(k[j,4096:].max()),min_singular_inside=float(sv[j,:4096,1][inside].min()),contour_max_abs=float(xy[j,4096:].abs().max())))
        a=dict(alpha=alpha,source_macro_iou=float(np.mean([np.mean([rows[j]['iou'] for j in range(51) if src[j]==s]) for s in np.unique(src)])),min_class_iou=min(float(np.mean([np.mean([rows[j]['iou'] for j in range(51) if cat[j]==k and src[j]==s]) for s in np.unique(src[cat==k])])) for k in range(4)),topology64=sum(x['top64'] for x in rows),topology128=sum(x['top128'] for x in rows),border64=sum(x['border64'] for x in rows),max_inside=max(x['max_inside'] for x in rows),median_p99_inside=float(np.median([x['p99_inside'] for x in rows])),max_contour=max(x['max_contour'] for x in rows),min_singular_inside=min(x['min_singular_inside'] for x in rows),contour_max_abs=max(x['contour_max_abs'] for x in rows))
        results.append(a);print(json.dumps(a),flush=True)
out=dict(scope='post-hoc fit-only deterministic coefficient scaling; no optimization, not a trained alternative, not a certified bound; 64 grid and 1024 contour points',targets=51,sources=20,results=results)
(base/'COEFFICIENT_RAY_AUDIT.json').write_text(json.dumps(out,indent=2))
