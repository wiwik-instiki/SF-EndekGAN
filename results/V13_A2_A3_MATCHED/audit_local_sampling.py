"""Local sampling geometry diagnostic; frozen checkpoints; no optimizer."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.ndimage import label
from v13_a2_a3_matched import Warp,sha
root=Path(__file__).parent
audit=json.loads((root/'CHECKPOINT_AUDIT.json').read_text())
r=json.loads((root/'CONTOUR_DECOMPOSITION.json').read_text())
torch.set_num_threads(2)
rows=[]
with torch.no_grad():
    for case in r['cases']['a3']:
        i=case['target_index']; defect=case['phase_checks'][0]['defects'][0]
        center=torch.tensor(defect['centroid_xy'],dtype=torch.float64)
        bi,j=next((bi,int(np.where(batch==i)[0][0])) for bi,batch in enumerate(np.array_split(np.arange(51),7)) if i in batch)
        for arm in ('a2','a3'):
            f=root/'v13_a2_a3_matched'/arm/f'group_{bi:02d}.pt';assert sha(f)==audit['arms'][arm]['hashes'][f.name]
            m=Warp(1).double();m.coeff.copy_(torch.load(f,map_location='cpu',weights_only=True)['coeff'][j:j+1])
            s=torch.arange(-1,2,dtype=torch.float64)
            y,x=torch.meshgrid(s,s,indexing='ij');q=torch.stack((x,y),-1).reshape(1,-1,2)*2/64+center
            z=m.logits(q)[0].reshape(3,3).numpy()
            # Densely sample the same physical 3x3-pixel neighborhood at 32 subdivisions per pixel.
            s=torch.arange(-48,49,dtype=torch.float64)/32
            y,x=torch.meshgrid(s,s,indexing='ij');q=torch.stack((x,y),-1).reshape(1,-1,2)*2/64+center
            zz=m.logits(q)[0].reshape(97,97).numpy()
            kind=defect['kind'];region=zz>=0 if kind=='component' else zz<0
            conn=np.ones((3,3)) if kind=='component' else None
            lab,n=label(region,structure=conn)
            k=int(lab[48,48])
            reaches_edge=bool(k and (np.any(lab[0]==k) or np.any(lab[-1]==k) or np.any(lab[:,0]==k) or np.any(lab[:,-1]==k)))
            rows.append(dict(target_index=i,arm=arm,kind=kind,coarse_3x3=(z>=0).astype(int).tolist(),coarse_center_logit=float(z[1,1]),fine_patch_step_px=1/32,fine_center_expected_sign=bool(k),fine_center_component_reaches_patch_edge=reaches_edge,fine_center_component_points=int((lab==k).sum()) if k else 0))
result=dict(scope='post-hoc same physical neighborhood; dense sampling evidence, not continuous certificate',optimizer_steps=0,rows=rows)
(root/'LOCAL_SAMPLING_DIAGNOSTIC.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
