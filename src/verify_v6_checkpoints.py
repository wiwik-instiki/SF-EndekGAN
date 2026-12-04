"""V6 validation and exposure audit; no local optimizer."""
from pathlib import Path
import sys,json,hashlib,math
import torch
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'07_PILOT_TRAINING'))
from sf_motif_grounded_v6 import HierarchicalGAN
from sf_grounded_v4 import ImageD,StructureD
p=R/'08_FULL_EXPERIMENT/MOTIF_GROUNDED_V6/sf_motif_grounded_v6'
c=json.loads((p/'completion.json').read_text())
assert c['status']=='COMPLETE' and c['optimizer_steps_G']==500 and c['optimizer_steps_joint_D']==500
v=json.loads((p/'vocab.json').read_text(encoding='utf-8'))
out={}
for step in (100,500):
    f=p/f'checkpoint_step{step}.pt'
    ck=torch.load(f,map_location='cpu',weights_only=True)
    assert ck['architecture']=='motif_grounded_v6_full' and ck['step']==step and ck['seed']==42 and ck['vocab']==v
    for key,model in [('G',HierarchicalGAN(len(v)+2)),('D',ImageD()),('S',StructureD())]:
        model.load_state_dict(ck[key],strict=True)
        assert all(torch.isfinite(t).all() for t in ck[key].values())
    out[f.name]=dict(bytes=f.stat().st_size,sha256=hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),strict_load_verified=True,step=step,seed=42)
(p/'CHECKPOINT_INTEGRITY.json').write_text(json.dumps(out,indent=2))
logs=[json.loads(l) for l in (p/'training.jsonl').read_text().splitlines() if l.strip()]
assert [l['step'] for l in logs]==list(range(25,501,25))
assert all(math.isfinite(v) for l in logs for v in l.values() if isinstance(v,(int,float)))
s=c['exposure']
assert all(isinstance(s[k],int) and s[k]>0 for k in ('anchor_boxes','repeat_pairs','anchor_relations','anchor_steps','repeat_steps'))
assert s['anchor_steps']<=500 and s['repeat_steps']<=500
keys=[('anchor','anchor_boxes'),('repeat','repeat_pairs'),('spatial_relation','anchor_relations')]
stats={}
for k,ct in keys:
    rows=[l for l in logs if l[ct]>0]
    stats[k]=dict(active_logged_batches=len(rows),mean_active_loss=sum(l[k] for l in rows)/len(rows) if rows else None,first_active=[rows[0]['step'],rows[0][k]] if rows else None,last_active=[rows[-1]['step'],rows[-1][k]] if rows else None)
audit=dict(exposure=s,logged_batches=len(logs),loss_diagnostics=stats,scope='Exposure totals count training uses, not unique objects. Loss statistics are sparse 25-step logged batches, not epoch averages or causal evidence.')
(p/'V6_EXPOSURE_AUDIT.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(dict(completion=c,checkpoints=out,audit=audit),indent=2))
