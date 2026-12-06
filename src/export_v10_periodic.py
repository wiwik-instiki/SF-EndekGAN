"""Verify V10 outputs, archive safe aggregate data and generated outputs; no local optimization."""
from pathlib import Path
import sys,json,hashlib,math,shutil
import numpy as np,torch
from PIL import Image
R=Path(__file__).resolve().parent.parent
P=R/'07_PILOT_TRAINING';D=P/'KAGGLE_V10_PERIODIC_PRIVATE';K=P/'KAGGLE_KERNEL_V10_PERIODIC'
sys.path.insert(0,str(K));import v10_periodic_bundle as b
O=R/'08_FULL_EXPERIMENT/V10_PERIODIC/v10_periodic'
A=R/'10_PUBLICATION/GITHUB_EXPORT_20261203';dest=A/'results/V10_PERIODIC';dest.mkdir(exist_ok=True,parents=True)
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
assert all(sha(D/k)==v for k,v in json.loads((D/'SHA256SUMS.json').read_text()).items())
q=json.loads((D/'qc.json').read_text());sm=json.loads((K/'V10_DRY/SMOKE.json').read_text());assert sm['optimizer_steps']==0
for n,f in [('V10_SPATIAL_QC.json',D/'qc.json'),('V10_REAL_DATA_SMOKE.json',K/'V10_DRY/SMOKE.json')]:shutil.copy2(f,dest/n)
for n in ('audit_v10_spatial.py','v10_periodic_runner.py'):shutil.copy2(P/n,A/'src'/n)
shutil.copy2(K/'v10_periodic_bundle.py',A/'src/v10_periodic_bundle.py')
shutil.copy2(Path(__file__),A/'src'/Path(__file__).name)
complete=(O/'results.json').is_file()
if complete:
 torch.set_num_threads(2);r=json.loads((O/'results.json').read_text());assert r['status']=='COMPLETE_V10_DIAGNOSTIC' and r['steps']==200 and r['seed']==42
 assert [x['step'] for x in r['logs']]==list(range(20,201,20)) and all(math.isfinite(x['loss']) for x in r['logs'])
 v=json.loads((D/'vocab.json').read_text());ck=torch.load(O/'shape_step200.pt',map_location='cpu',weights_only=True)
 assert ck['steps']==200 and ck['seed']==42 and ck['vocab']==v and all(ck['parent_hashes'][n]==sha(D/f'parent_{n}.pt') for n in ('shape','layout','texture'))
 assert all(torch.isfinite(x).all() for x in ck['state'].values())
 model=b.V8Shape(len(v)+2);model.load_state_dict(ck['state'],strict=True);model.eval()
 parent=b.V8Shape(len(v)+2);parent.load_state_dict(torch.load(D/'parent_shape.pt',map_location='cpu',weights_only=True)['state'],strict=True);parent.eval()
 tex=b.V9Texture(len(v)+2);tex.load_state_dict(torch.load(D/'parent_texture.pt',map_location='cpu',weights_only=True)['state'],strict=True);tex.eval()
 d=dict(np.load(D/'components.npz'));a=np.flatnonzero(d['split']==1)
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)])
 names=['bunga','burung','roset','belah ketupat'];t=torch.from_numpy(d['txt'][a]).long();m=torch.from_numpy(d['mask'][a]).float().unsqueeze(1)
 report={}
 with torch.inference_mode():
  for stage,mod,key in [('parent',parent,'before'),('candidate',model,'after')]:
   out=dest/stage;out.mkdir(exist_ok=True);p,_,_=mod(t,m,False)
   di=b.aggregate(b.dice(p,m),d['source'][a]);io=b.aggregate(b.iou(p,m),d['source'][a])
   assert abs(di-r[key]['dice'])<.005 and abs(io-r[key]['iou'])<.005
   agree=[];rgb_agree=[];actual=[]
   for k,n in enumerate(names):
    ids=[v[w] for w in ['motif']+n.split()];tt=torch.tensor([ids+[0]*(12-len(ids))]*8);hard=(mod.decode(tt,z)>=.5).float();actual.append(hard)
    for j in range(8):
     f=O/stage/f'prior_{k}_{j}.png';ar=np.asarray(Image.open(f).convert('L'));assert ar.shape==(64,64)
     agree.append(float(np.mean((ar>0)==hard[j,0].numpy())));shutil.copy2(f,out/f.name)
   for g in q['render_proxies']:
    for j in range(2):
     mask=actual[3][j:j+1]
     try:e=b.extent(mask,*q['scale_px']['3'])
     except ValueError:continue
     for c,pal in [('red',[.85,.1,.12]),('blue',[.1,.24,.85])]:
      tt=torch.tensor([[v[w] for w in ['motif','belah','ketupat']]+[0]*9]);texture=tex(tt,mask,torch.tensor([pal]))
      im,u,count,over=b.lattice(mask,texture,torch.tensor(g['basis'],dtype=torch.float32),e,torch.full((3,),.045))
      f=O/stage/f"{g['id']}_{j}_{c}.png";ar=np.asarray(Image.open(f).convert('RGB'));ex=im[0].permute(1,2,0).mul(255).round().byte().numpy()
      rgb_agree.append(float(np.mean(np.abs(ar.astype(float)-ex.astype(float))<=1)));shutil.copy2(f,out/f.name)
   assert len(agree)==32 and min(agree)>.99 and (not rgb_agree or min(rgb_agree)>.99)
   report[stage]=dict(prior_count=len(agree),render_count=len(rgb_agree),min_prior_agreement=min(agree),min_render_agreement=min(rgb_agree) if rgb_agree else None,dice=di,iou=io)
 report['checkpoint']=dict(sha256=sha(O/'shape_step200.pt'),bytes=(O/'shape_step200.pt').stat().st_size,strict_load=True)
 (dest/'V10_INTEGRITY.json').write_text(json.dumps(report,indent=2));shutil.copy2(O/'results.json',dest/'results.json')
 print(json.dumps(report,indent=2))
else:
 out=dest/'parent_pretrain';out.mkdir(exist_ok=True)
 for f in (K/'V10_DRY/parent').glob('*.png'):shutil.copy2(f,out/f.name)
f=A/'README.md';s=f.read_text(encoding='utf-8');h='## V10 discriminative shape and explicit periodic diagnostic'
if h in s:s=s.split(h)[0].rstrip()+'\n\n'
s+='''
## V10 discriminative shape and explicit periodic diagnostic (2026-12-06)
All 295 training-pool images hash checked and screened for whole-image high-pass overlap correlation. 53 have candidate shifts, 31 have two non-collinear vectors (30 outside the repeated internal audit: flora 1, fauna 0, decorative 2, geometric 27). Calibrated median foreground size using 58 approximate shape targets from 18 fit sources, excluding 16 audit targets. Two visually inspected geometric repeat proxies only; other motif classes abstain. Retain V8 Expanded shape, freeze V8 Matched layout and V9 residual texture. CPU real-data smoke passed (zero optimizer steps); generated 32 prior masks and eight geometry-only composites, exact recolor alpha invariance, overlap proxy zero. Coverage improvement from explicit scale/lattice rendering, NOT learned lattice. Pilot: 200 shape updates with prototype contrast, inter-category soft overlap penalty and area preservation. Same weak internal audit, one seed; no official held-out or cultural evidence.
'''
s+=('Completed GPU results and integrity report archived; review actual images before semantic decisions.\n' if complete else 'Preparation only; no completed GPU result claimed.\n')
f.write_text(s,encoding='utf-8')
files=[x for x in A.rglob('*') if x.is_file() and '.git' not in x.parts and x.name!='SHA256SUMS.json']
assert not any(x.suffix in ('.pt','.npz','.zip','.safetensors','.pth') for x in files)
(A/'SHA256SUMS.json').write_text(json.dumps({x.relative_to(A).as_posix():sha(x) for x in files},indent=2))
print('Archived',len(files)+1,'files, complete=',complete)
