"""Strictly validate actual V5 Kaggle checkpoints before enabling Studio."""
from pathlib import Path
import sys,json,hashlib
import torch
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'07_PILOT_TRAINING'))
from sf_hierarchical_v5 import HierarchicalGAN
from sf_grounded_v4 import ImageD,StructureD
p=R/'08_FULL_EXPERIMENT/HIERARCHICAL_V5/sf_hierarchical_v5'
def main():
    c=json.loads((p/'completion.json').read_text())
    assert c['status']=='COMPLETE' and c['optimizer_steps_G']==500 and c['optimizer_steps_joint_D']==500
    v=json.loads((p/'vocab.json').read_text(encoding='utf-8'))
    out={}
    for step in (100,500):
        f=p/f'checkpoint_step{step}.pt'
        ck=torch.load(f,map_location='cpu',weights_only=True)
        assert ck['architecture']=='hierarchical_v5_full' and ck['step']==step and ck['seed']==42 and ck['vocab']==v
        for key,model in [('G',HierarchicalGAN(len(v)+2)),('D',ImageD()),('S',StructureD())]:
            model.load_state_dict(ck[key],strict=True)
            assert all(torch.isfinite(t).all() for t in ck[key].values())
        out[f.name]=dict(bytes=f.stat().st_size,sha256=hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),strict_load_verified=True,step=step,seed=42)
    tmp=p/'CHECKPOINT_INTEGRITY.tmp'
    tmp.write_text(json.dumps(out,indent=2));tmp.replace(p/'CHECKPOINT_INTEGRITY.json')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
