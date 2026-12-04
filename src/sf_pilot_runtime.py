"""Inference adapter for the actual full-image pilot, not untrained fallback."""
from pathlib import Path
import sys,hashlib,torch,time,re
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
P=ROOT/'07_PILOT_TRAINING'
sys.path.insert(0,str(P))
from sf_dual_path import DualPathGAN
from prompt_parser import encode_for_checkpoint
CHECKPOINT=ROOT/'08_FULL_EXPERIMENT'/'TECHNICAL_PILOT_V3'/'sf_technical_pilot_v3'/'checkpoint_step500.pt'
cache=None
def load():
    global cache
    if cache is not None:return cache
    if not CHECKPOINT.is_file():raise RuntimeError('HOLD: checkpoint pilot Kaggle step500 belum tersedia. Tidak menghasilkan citra dengan bobot acak.')
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    if ck.get('architecture')!='dual_path_v1_full_only' or ck.get('step')!=500 or ck.get('seed')!=42 or ck.get('route')!=0:raise RuntimeError('Checkpoint identity mismatch')
    v=ck['vocab'];g=DualPathGAN(len(v)+2)
    g.load_state_dict(ck['G'],strict=True)
    # CPU inference so the studio does not contend with other local GPU models.
    g.eval();cache=(g,v,hashlib.file_digest(CHECKPOINT.open('rb'),'sha256').hexdigest())
    return cache
def generate(prompt,seed):
    g,v,h=load();(s,p),spec=encode_for_checkpoint(prompt,v)
    t=time.perf_counter()
    with torch.inference_mode():
        z=torch.randn(1,100,generator=torch.Generator().manual_seed(seed))
        cs,cp,_,_=g.encode(s,p)
        im,*_=g.decode_routed(cs,cp,z,torch.zeros(1,dtype=torch.long))
    a=im[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().numpy()
    return Image.fromarray(a),dict(architecture='dual_path_v1_full_only',checkpoint_step=500,checkpoint_sha256=h,training_seed=42,latent_seed=seed,device='cpu',resolution=128,conditioning=spec,inference_seconds=time.perf_counter()-t,semantic_validated=False)
