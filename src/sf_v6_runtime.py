"""V6 diagnostic runtime. Deliberately refuses missing/unvalidated checkpoint."""
from pathlib import Path
import hashlib,json,sys,re,time
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'07_PILOT_TRAINING'))
from sf_motif_grounded_v6 import HierarchicalGAN
from prompt_parser import parse
BASE=ROOT/'08_FULL_EXPERIMENT/MOTIF_GROUNDED_V6/sf_motif_grounded_v6'
CHECKPOINT=BASE/'checkpoint_step500.pt'
cache=None
def load():
    global cache
    if cache is not None:return cache
    gate=BASE/'CHECKPOINT_INTEGRITY.json'
    if not CHECKPOINT.is_file() or not gate.is_file() or not (BASE/'completion.json').is_file():
        raise RuntimeError('HOLD: checkpoint V6 belum tersedia atau belum diverifikasi.')
    c=json.loads((BASE/'completion.json').read_text())
    h=hashlib.file_digest(CHECKPOINT.open('rb'),'sha256').hexdigest()
    v=json.loads(gate.read_text())
    if c.get('status')!='COMPLETE' or c.get('optimizer_steps_G')!=500 or v.get(CHECKPOINT.name,{}).get('sha256')!=h or v[CHECKPOINT.name].get('strict_load_verified') is not True:
        raise RuntimeError('HOLD: completion or integrity mismatch')
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    if ck.get('architecture')!='motif_grounded_v6_full' or ck.get('step')!=500 or ck.get('seed')!=42:raise RuntimeError('Wrong checkpoint')
    g=HierarchicalGAN(len(ck['vocab'])+2);g.load_state_dict(ck['G'],strict=True)
    g.eval();cache=g,ck['vocab'],h;return cache
def generate(prompt,seed):
    spec=parse(prompt)
    m=re.fullmatch(r'motif: (bunga|burung|belah ketupat|roset); layout: (baris horizontal|kisi diagonal)',spec['structure_prompt'])
    p=re.fullmatch(r'warna: (merah|biru); latar: hitam',spec['palette_prompt'])
    if not m or not p:raise ValueError('V6 terbatas pada 16 prompt pilot: bunga/burung/belah ketupat/roset, merah/biru, latar hitam, baris horizontal/kisi diagonal.')
    g,v,h=load();words=re.findall(r'\w+|[-]',spec['structure_prompt'])
    if any(w not in v for w in words):raise ValueError('Unknown token')
    ids=[v[w] for w in words];s=torch.tensor([ids+[0]*(64-len(ids))])
    cat=torch.tensor([{'bunga':0,'burung':1,'roset':2,'belah ketupat':3}[m[1]]]);layout=torch.tensor([1 if m[2]=='baris horizontal' else 2])
    fg=np.array([.85,.10,.12] if p[1]=='merah' else [.10,.24,.85]);bg=np.array([.045]*3)
    pal=torch.tensor(np.stack([bg,fg,.55*fg+.45*bg,.78*fg+.22])[None],dtype=torch.float32)
    t=time.perf_counter()
    with torch.inference_mode():
        z=torch.randn(1,100,generator=torch.Generator().manual_seed(seed));im,mask,*_=g(s,cat,layout,z,pal)
    a=im[0].permute(1,2,0).mul(255).round().byte().numpy()
    return Image.fromarray(a),dict(architecture='motif_grounded_v6_full',checkpoint_step=500,checkpoint_sha256=h,training_seed=42,latent_seed=seed,device='cpu',resolution=128,conditioning=spec,category_proxy=int(cat.item()),layout_proxy=int(layout.item()),explicit_palette=True,region_fractions=mask[0].mean((1,2)).tolist(),inference_seconds=time.perf_counter()-t,semantic_validated=False,scope='diagnostic only; CPU RNG differs from CUDA')