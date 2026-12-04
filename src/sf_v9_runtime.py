"""V9 diagnostic fusion: V8 Expanded shape, frozen V8 Matched layout, optional V9 texture."""
from pathlib import Path
import sys,json,hashlib,re,time
import torch,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'07_PILOT_TRAINING/KAGGLE_KERNEL_V9_FUSION'))
import v9_fusion_bundle as b
sys.path.insert(0,str(ROOT/'07_PILOT_TRAINING'))
from prompt_parser import parse
D=ROOT/'07_PILOT_TRAINING/KAGGLE_V9_COMPONENTS_PRIVATE'
P=ROOT/'08_FULL_EXPERIMENT/V9_FUSION/v9_fusion'
cache=None
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
def load():
 global cache
 if cache is not None:return cache
 audit=json.loads((P/'V9_INTEGRITY_AUDIT.json').read_text());ref=json.loads((D/'SHA256SUMS.json').read_text())
 assert audit['texture']['mae']<audit['texture']['palette_mae']
 v=json.loads((D/'vocab.json').read_text());models={};hashes={}
 for name,cls,f,expected in [('parent_shape',b.V8Shape,D/'parent_shape.pt',ref['parent_shape.pt']),('layout',b.V8Layout,D/'parent_layout.pt',ref['parent_layout.pt']),('texture',b.V9Texture,P/'texture_step200.pt',audit['checkpoints']['texture']['sha256']),('candidate_shape',b.V8Shape,P/'shape_step200.pt',audit['checkpoints']['shape']['sha256'])]:
  h=sha(f);assert h==expected
  c=torch.load(f,map_location='cpu',weights_only=True);assert c['vocab']==v and c['seed']==42 and c['steps']==200
  m=cls(len(v)+2);m.load_state_dict(c['state'],strict=True);m.eval()
  models[name]=m;hashes[name]=h
 cache=models,v,hashes;return cache
def generate(prompt,seed,mode='selected_texture'):
 spec=parse(prompt)
 m=re.fullmatch(r'motif: (bunga|burung|belah ketupat|roset); layout: (baris horizontal|kisi diagonal)',spec['structure_prompt'])
 p=re.fullmatch(r'warna: (merah|biru); latar: hitam',spec['palette_prompt'])
 if not m or not p:raise ValueError('V9 terbatas pada 16 prompt pilot: bunga/burung/belah ketupat/roset, merah/biru, latar hitam, baris horizontal/kisi diagonal.')
 if mode not in ('selected_texture','selected_flat','candidate_flat'):raise ValueError('Unknown diagnostic mode')
 models,v,h=load()
 def tok(s):
  a=[v[w] for w in s.split()];return torch.tensor([a+[0]*(12-len(a))])
 t=time.perf_counter()
 with torch.inference_mode():
  z=torch.randn(1,32,generator=torch.Generator().manual_seed(seed))
  text=tok('motif '+m[1]);layout=tok('motif '+m[1]+' layout '+m[2])
  key='candidate_shape' if mode=='candidate_flat' else 'parent_shape'
  shape=(models[key].decode(text,z)>=.5).float();pos=models['layout'](layout)
  pal=torch.tensor([[.85,.1,.12] if p[1]=='merah' else [.1,.24,.85]])
  bg=torch.full((1,3),.045)
  flat=pal[:,:,None,None].expand(1,3,64,64)
  texture=models['texture'](text,shape,pal) if mode=='selected_texture' else flat
  im,alpha=b.composite(shape,texture,pos,bg)
  ref,alpha_ref=b.composite(shape,flat,pos,bg)
  assert torch.equal(alpha,alpha_ref)
  ar=im[0].permute(1,2,0).mul(255).round().byte().numpy()
  diff=float((im-ref).abs().sum()/(3*alpha.sum().clamp_min(1)))
 return Image.fromarray(ar),dict(mode=mode,architecture='selective_component_fusion_diagnostic',shape_checkpoint=key,checkpoint_hashes={k:h[k] for k in (key,'layout','texture') if k!='texture' or mode=='selected_texture'},training_seed=42,latent_seed=seed,conditioning=spec,explicit_palette=True,texture_mode='learned bounded residual' if mode=='selected_texture' else 'constant palette',resolution=128,device='cpu',inference_seconds=time.perf_counter()-t,foreground_fraction=float((alpha>.5).float().mean()),alpha_sha256=hashlib.sha256(alpha.numpy().tobytes()).hexdigest(),foreground_texture_delta_mae=diff,semantic_validated=False,scope='Two-instance diagnostic; V9 texture passed internal reconstruction only; no full textile or cultural validity.')
