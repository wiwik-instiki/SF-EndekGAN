"""Read-only CPU inference audit, no optimizer."""
from pathlib import Path
import json,sys,math,copy
import numpy as np
import torch
from v13_a2_stability import Warp,grid,evaluate,jacobian,sha
root=Path(__file__).parent
data=root/'KAGGLE_V12_MORPH_PRIVATE'
base=root/'V13_STAGE_A2'
out=base/'v13_stage_a2'
assert all(sha(data/k)==v for k,v in json.loads((data/'SHA256SUMS.json').read_text()).items())
r=json.loads((out/'STAGE_A2.json').read_text())
assert r['status']=='STAGE_A2_COMPLETE' and r['optimizer_steps']==1400 and r['targets']==51 and r['gpu']=='Tesla T4'
assert len(r['rows'])==51 and len(r['logs'])==28
assert all(math.isfinite(x[k]) for x in r['logs'] for k in ('loss','base','gradient_norm','dist','fov','topo','border'))
assert all(x['gradient_norm']>0 for x in r['logs'])
torch.set_num_threads(2)
with np.load(data/'morph.npz') as d:
    fit=np.flatnonzero(d['split']==0)
    masks=d['mask'][fit].astype(np.float32); cat=d['cat'][fit]; src=d['source'][fit]
assert len(fit)==51 and len(set(src))==20
rows=[]; hashes={}
for bi,batch in enumerate(np.array_split(np.arange(51),7)):
    f=out/f'group_{bi:02d}.pt'; hashes[f.name]=sha(f)
    ck=torch.load(f,map_location='cpu',weights_only=True)
    assert ck['seed']==42 and ck['group']==bi and ck['steps']==200
    m=Warp(len(batch));assert ck['coeff'].shape==m.coeff.shape
    assert torch.isfinite(ck['coeff']).all()
    m.coeff.data.copy_(ck['coeff'])
    target=torch.tensor(masks[batch]).reshape(len(batch),-1)
    a=evaluate(m,target,'cpu')
    b=evaluate(copy.deepcopy(m).double(),target.double(),'cpu')
    rows.extend(dict(final=x,fp64=y) for x,y in zip(a,b))
def ag(k):
    z=[x[k] for x in rows]
    return dict(mean_iou=float(np.mean([x['iou'] for x in z])),
        source_macro_iou=float(np.mean([np.mean([z[j]['iou'] for j in range(51) if src[j]==s]) for s in np.unique(src)])),
        class_macro_iou={str(k):float(np.mean([np.mean([z[j]['iou'] for j in range(51) if cat[j]==k and src[j]==s]) for s in np.unique(src[cat==k])])) for k in range(4)},
        topology64=sum(x['digital64']['pass'] for x in z),topology128=sum(x['digital128']['pass'] for x in z),border64=sum(x['digital64']['border_touch'] for x in z),
        max_inverse=max(x['inverse_max'] for x in z),max_logdet_cycle=max(x['logdet_cycle_max'] for x in z))
a=ag('final');b=ag('fp64')
# Compare FP64 digital counts and IoU; report numerical platform differences explicitly.
diff=max(abs(rows[j]['fp64']['iou']-r['rows'][j]['fp64']['iou']) for j in range(51))
match=sum(rows[j]['fp64']['digital64']==r['rows'][j]['fp64']['digital64'] and rows[j]['fp64']['digital128']==r['rows'][j]['fp64']['digital128'] for j in range(51))
assert diff<1e-6 and match==51
g=r['final']; gates=dict(source_macro_iou=g['source_macro_iou']>=.85,min_class=min(g['class_macro_iou'].values())>=.75,topology64=g['topology64']>=49,topology128=g['topology128']==51,border64=g['border64']==0,fp32_inverse=g['max_inverse']<=1e-4,fp32_logdet=g['max_logdet_cycle']<=1e-4)
report=dict(status='PASS_REPRODUCTION',groups=7,rows=51,logs=28,checkpoint_sha256=hashes,fp64_topology_exact_matches=match,fp64_max_iou_difference=diff,cpu_fp32=a,cpu_fp64=b,gates=gates,stage_b='GO_FOR_DESIGN_ONLY' if all(gates.values()) else 'HOLD',scope='fit-only oracle reconstruction; no text conditioning or independent test')
(base/'INTEGRITY.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
