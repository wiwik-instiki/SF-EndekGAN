"""Final bounded V13 audit: frozen fit-only checkpoints, no training."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist
from v13_a2_a3_matched import Warp,grid,jacobian,hardstats,sha
root=Path(__file__).parent
audit=json.loads((root/'CHECKPOINT_AUDIT.json').read_text())
assert audit['status']=='PASS_REPRODUCTION'
torch.set_num_threads(2)
N=4096; R=.55
theta=torch.arange(N,dtype=torch.float64)*2*torch.pi/N
c=R*torch.stack((theta.cos(),theta.sin()),-1)
offsets=[(x,y) for x in (-.375,-.125,.125,.375) for y in (-.375,-.125,.125,.375)]
rows={}
with torch.no_grad():
    for arm in ('a2','a3'):
        out=[]
        for bi,batch in enumerate(np.array_split(np.arange(51),7)):
            f=root/'v13_a2_a3_matched'/arm/f'group_{bi:02d}.pt'
            assert sha(f)==audit['arms'][arm]['hashes'][f.name]
            ck=torch.load(f,map_location='cpu',weights_only=True)
            n=len(batch);m=Warp(n).double();m.coeff.copy_(ck['coeff'])
            xx,J,_=jacobian(m,c[None].expand(n,-1,-1))
            t=torch.stack((-theta.sin(),theta.cos()),-1)
            v=(J@ (R*t)[None,:,:,None]).squeeze(-1).numpy()
            # Periodic central difference of analytic first derivative.
            acc=(np.roll(v,-1,axis=1)-np.roll(v,1,axis=1))/(4*np.pi/N)
            speed=np.linalg.norm(v,axis=-1)
            curvature=np.abs(v[...,0]*acc[...,1]-v[...,1]*acc[...,0])/speed**3
            fails=[[] for _ in range(n)]
            for res in (64,128):
                for ox,oy in offsets:
                    g=grid(n,res,'cpu',torch.float64)+torch.tensor([ox,oy],dtype=torch.float64)*2/res
                    y,_=m.logits(g)
                    for j,mask in enumerate((y>=0).reshape(n,res,res).numpy()):
                        st=hardstats(mask)
                        if not st['pass'] or st['border_touch']:
                            fails[j].append(dict(res=res,offset=[ox,oy],**st))
            for j,i in enumerate(batch):
                x=xx[j].numpy()[::4]; seg=np.linalg.norm(np.roll(x,-1,axis=0)-x,axis=1)
                arc=np.r_[0,np.cumsum(seg[:-1])];L=seg.sum()
                ds=cdist(x,x);da=np.abs(arc[:,None]-arc[None,:])
                ds[np.minimum(da,L-da)<L/16]=np.inf
                rad=1/max(curvature[j].max(),1e-15)*32
                gap=ds.min()*16
                out.append(dict(target_index=int(i),min_radius_px64=float(rad),half_nonlocal_gap_px64=float(gap),failures=fails[j]))
            print(arm,'group',bi,'targets',len(out),flush=True)
        rows[arm]=out
summary={}
for arm,rr in rows.items():
    by={}
    for res in (64,128):
        bad=[r for r in rr if any(f['res']==res for f in r['failures'])]
        by[str(res)]=dict(passed=51*16-sum(sum(f['res']==res for f in r['failures']) for r in rr),total=51*16,affected_targets=len(bad),hole_events=sum(f['holes']>0 for r in rr for f in r['failures'] if f['res']==res),fragment_events=sum(f['components']!=1 for r in rr for f in r['failures'] if f['res']==res))
    summary[arm]=dict(phase=by,median_min_radius_px64=float(np.median([r['min_radius_px64'] for r in rr])),min_radius_px64=min(r['min_radius_px64'] for r in rr),median_half_nonlocal_gap_px64=float(np.median([r['half_nonlocal_gap_px64'] for r in rr])),min_half_nonlocal_gap_px64=min(r['half_nonlocal_gap_px64'] for r in rr))
result=dict(status='COMPLETE',scope='post-hoc fit-only frozen checkpoint audit; finite sampling, not certified reach or independent validation',optimizer_steps=0,contour_samples=N,phase_offsets=offsets,summary=summary,rows=rows)
(root/'FINAL_SAMPLING_AUDIT.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
