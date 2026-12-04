"""V4 checkpoint diagnostic inference; restricted to the 16 pilot prompts."""
from pathlib import Path
import sys,re,json,hashlib,time
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
P=ROOT/'07_PILOT_TRAINING';sys.path.insert(0,str(P))
from sf_grounded_v4 import GroundedGAN
from prompt_parser import parse
CHECKPOINT=ROOT/'08_FULL_EXPERIMENT/GROUNDED_V4/sf_grounded_v4/checkpoint_step500.pt'
SHA='66fa512ca1ac86e152c7f640d35baa71acef9d0d3a866d722b7a9661319fae83'
cache=None
def load():
    global cache
    if cache is not None:return cache
    if not CHECKPOINT.is_file() or hashlib.file_digest(CHECKPOINT.open('rb'),'sha256').hexdigest()!=SHA:raise RuntimeError('Checkpoint missing or hash mismatch')
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    assert ck['architecture']=='grounded_v4_full' and ck['step']==500 and ck['seed']==42
    g=GroundedGAN(len(ck['vocab'])+2);g.load_state_dict(ck['G'],strict=True);g.eval()
    cache=g,ck['vocab'];return cache
def generate(prompt,seed):
    spec=parse(prompt)
    m=re.fullmatch(r'motif: (bunga|burung|belah ketupat|roset); layout: (baris horizontal|kisi diagonal)',spec['structure_prompt'])
    p=re.fullmatch(r'warna: (merah|biru); latar: hitam',spec['palette_prompt'])
    if not m or not p:raise ValueError('V4 diagnostik: bunga/burung/belah ketupat/roset merah atau biru, latar hitam, pola baris horizontal atau kisi diagonal.')
    g,v=load();words=re.findall(r'\w+|[-]',spec['structure_prompt'])
    if any(w not in v for w in words):raise ValueError('Token not in checkpoint')
    ids=[v[w] for w in words];s=torch.tensor([ids+[0]*(64-len(ids))])
    cat=torch.tensor([{'bunga':0,'burung':1,'roset':2,'belah ketupat':3}[m[1]]])
    layout=torch.tensor([1 if m[2]=='baris horizontal' else 2])
    fg=np.array([.85,.10,.12] if p[1]=='merah' else [.10,.24,.85]);bg=np.array([.045]*3)
    pal=torch.tensor(np.stack([bg,fg,.55*fg+.45*bg,.78*fg+.22])[None],dtype=torch.float32)
    t=time.perf_counter()
    with torch.inference_mode():
        z=torch.randn(1,100,generator=torch.Generator().manual_seed(seed))
        im,mask,*_=g(s,cat,layout,z,pal)
    a=im[0].permute(1,2,0).mul(255).round().byte().numpy()
    return Image.fromarray(a),dict(architecture='grounded_v4_full',checkpoint_step=500,checkpoint_sha256=SHA,training_seed=42,latent_seed=seed,device='cpu',resolution=128,conditioning=spec,category_proxy=int(cat.item()),layout_proxy=int(layout.item()),explicit_palette=True,region_fractions=mask[0].mean((1,2)).tolist(),inference_seconds=time.perf_counter()-t,semantic_validated=False,scope='16 restricted pilot prompts; CPU latent RNG differs from Kaggle CUDA')
