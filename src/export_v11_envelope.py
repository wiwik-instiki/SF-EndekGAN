"""V11 integrity and safe evidence export, CPU only."""
from pathlib import Path
import hashlib,json,shutil,sys,math,itertools
import numpy as np,torch
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent.parent;P=R/'07_PILOT_TRAINING';K=P/'KAGGLE_KERNEL_V11_ENVELOPE';D=P/'KAGGLE_V11_ENVELOPE_PRIVATE'
O=R/'08_FULL_EXPERIMENT/V11_ENVELOPE/v11_envelope';A=R/'10_PUBLICATION/GITHUB_EXPORT_20261203';dest=A/'results/V11_ENVELOPE';dest.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(K));import v11_envelope_bundle as b
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
assert all(sha(D/k)==v for k,v in json.loads((D/'SHA256SUMS.json').read_text()).items())
q=json.loads((D/'qc.json').read_text());sm=json.loads((K/'V11_DRY/SMOKE.json').read_text());assert sm['status']=='PASS_REAL_DATA' and sm['optimizer_steps']==0
shutil.copy2(D/'qc.json',dest/'V11_DATA_QC.json');shutil.copy2(K/'V11_DRY/SMOKE.json',dest/'V11_SMOKE.json')
for f in (P/'v11_envelope_runner.py',K/'v11_envelope_bundle.py',Path(__file__)):shutil.copy2(f,A/'src'/f.name)
protocol=dict(status='PREPARED_SMOKE_PASS',kernel='niluhwiwiksrirahayu/sf-endekgan-v11-envelope-seed42',seed=42,init='V8 Expanded shape step200',control_steps=200,topology_steps=200,only_difference='1.0 soft geodesic disconnect + 0.10 digital Euler loss',fit_targets=42,fit_sources=15,probe_targets=7,probe_sources=4,gate='Compare topology against matched control on all 32 prior masks: greater strict envelope pass count, no decrease in macro mean prior IoU to new probe targets, inspect semantic identity per class. Diversity and area must be reported; a higher connectivity score alone cannot establish semantic quality. No periodic rendering or full generator until visual identity gate passes.',scope='Outer silhouette only, not preservation of decorative ink holes; weak AI visual labels, one seed and four original training-pool probe sources excluded from prior component targets. No cultural or official independent test.')
(dest/'V11_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
for name in ('v8','v10'):
 t=dest/'baselines'/name;t.mkdir(exist_ok=True,parents=True)
 for f in (K/'V11_DRY'/name).glob('prior_*.png'):shutil.copy2(f,t/f.name)
 assert len(list(t.glob('prior_*.png')))==32
complete=(O/'results.json').is_file()
if complete:
 torch.set_num_threads(2);r=json.loads((O/'results.json').read_text());assert r['status']=='COMPLETE_V11_DIAGNOSTIC' and r['optimizer_steps']==400 and r['seed']==42
 v=json.loads((D/'vocab.json').read_text());d=dict(np.load(D/'envelopes.npz'));probe=np.flatnonzero(d['split']==1)
 assert len(probe)==7 and not set(d['source'][probe])&set(d['source'][d['split']==0])
 m=torch.from_numpy(d['mask'][probe]).float().unsqueeze(1);t=torch.from_numpy(d['txt'][probe]).long()
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)])
 names=['bunga','burung','roset','belah ketupat'];report={}
 panel=Image.new('RGB',(8*72,16*86),'white');pen=ImageDraw.Draw(panel)
 for stage_idx,stage in enumerate(('v8','v10','control','topology')):
  if stage in ('v8','v10'):f=D/f'parent_{stage}.pt'
  else:f=O/f'{stage}_step200.pt'
  ck=torch.load(f,map_location='cpu',weights_only=True);assert ck['seed']==42 and ck['steps']==200 and ck['vocab']==v
  if stage in ('control','topology'):
   assert ck['config']==stage and ck['parent_sha256']==sha(D/'parent_v8.pt')
   assert [x['step'] for x in r['logs'][stage]]==list(range(20,201,20))
   assert all(math.isfinite(x[k]) for x in r['logs'][stage] for k in ('loss','base','connectivity','euler'))
  mod=b.V8Shape(len(v)+2);mod.load_state_dict(ck['state'],strict=True);mod.eval()
  assert all(torch.isfinite(x).all() for x in ck['state'].values())
  out=dest/stage;out.mkdir(exist_ok=True);agree=[];passes=[];prior_iou=[];best=[];match=[];maps=[]
  with torch.inference_mode():
   rec,_,_=mod(t,m,False);post=b.aggregate(b.dice(rec,m),d['source'][probe])
   assert abs(post-r['results'][stage]['summary']['probe_posterior_dice'])<.005
   for k,name in enumerate(names):
    ids=[v[w] for w in ['motif']+name.split()];tt=torch.tensor([ids+[0]*(12-len(ids))]*8)
    hard=(mod.decode(tt,z)>=.5).float();maps.append(hard);h=[b.hardstats(x[0].numpy()) for x in hard]
    pcount=sum(x['pass_envelope'] for x in h);passes.append(pcount)
    target=m[np.flatnonzero(d['cat'][probe]==k)]
    sim=torch.stack([b.iou(hard,x.expand_as(hard)) for x in target.unsqueeze(1)])
    prior_iou.append(float(sim.mean()));best.append(float(sim.max(1).values.mean()))
    allsim=torch.stack([b.iou(hard,x.expand_as(hard)).mean() for x in m.unsqueeze(1)])
    scores=[float(allsim[np.flatnonzero(d['cat'][probe]==j)].mean()) for j in range(4)];match.append(int(np.argmax(scores))==k)
    for j in range(8):
     img=O/stage/f'prior_{k}_{j}.png';ar=np.asarray(Image.open(img).convert('L'));assert ar.shape==(64,64) and set(np.unique(ar))<={0,255}
     agree.append(float(np.mean((ar>0)==hard[j,0].numpy())));shutil.copy2(img,out/img.name)
     x=j*72;y=(stage_idx*4+k)*86;panel.paste(Image.open(img).convert('RGB'),(x,y+16));pen.text((x,y),f'{stage[:3]}:{name[:3]}{j}',fill='black')
   cross=float(np.mean([float(b.iou(maps[i],maps[j]).mean()) for i,j in itertools.combinations(range(4),2)]))
   metrics=dict(probe_posterior_dice=post,prior_envelope_pass=sum(passes),prior_probe_macro_iou=float(np.mean(prior_iou)),prior_probe_best_of8_macro_iou=float(np.mean(best)),nearest_probe_class_matches=sum(match),cross_category_iou=cross)
   ref=r['results'][stage]['summary'];assert all(abs(metrics[k]-ref[k])<.005 for k in metrics)
  assert len(agree)==32 and min(agree)>.99
  report[stage]=dict(checkpoint_sha256=sha(f),checkpoint_bytes=f.stat().st_size,strict_load=True,prior_count=32,min_prior_pixel_agreement=min(agree),metrics=metrics)
 panel.save(dest/'V11_PRIOR_COMPARISON.png');(dest/'V11_INTEGRITY.json').write_text(json.dumps(report,indent=2))
 shutil.copy2(O/'results.json',dest/'results.json')
 print(json.dumps(report,indent=2))
f=A/'README.md';s=f.read_text(encoding='utf-8');h='## V11 topology-constrained outer-envelope diagnostic'
if h in s:s=s.split(h)[0].rstrip()+'\n\n'
s+='''
## V11 topology-constrained outer-envelope diagnostic (2026-12-07)
Audit of 74 previous targets found inconsistent inner vs whole-object masks and 10 fit targets with more than one major connected component. V11 defines external object envelope, not internal textile ink; existing ring detail is not part of this shape task. Reviewed 56 candidates and rejected seven visually; 42 fit envelopes/15 source images, 7 probe envelopes/4 new source images absent from V8–V10 component targets (all original train pool, not official independent test; dHash minimum 15). Labels remain AI visual weak annotations. Matched control and topology variants initialize from V8 Expanded and use same fit sources, random seed42, 200 steps each; only addition is soft geodesic disconnected support and expected digital Euler loss. Baseline V8 vs V10 mean prior-to-probe IoU .510282 vs .378924, strict envelope pass 1/32 each. CPU real-data forward/backward and topology unit tests passed; zero local optimizer updates. No period renderer or full GAN training. See results/V11_ENVELOPE. 
'''
s+=('GPU outputs recovered and integrity verified; visual review and decision required.\n' if complete else 'Prepared only; no trained V11 result claimed.\n')
f.write_text(s,encoding='utf-8')
files=[x for x in A.rglob('*') if x.is_file() and '.git' not in x.parts and x.name!='SHA256SUMS.json']
assert not any(x.suffix in ('.pt','.npz','.zip','.safetensors','.pth') for x in files)
(A/'SHA256SUMS.json').write_text(json.dumps({x.relative_to(A).as_posix():sha(x) for x in files},indent=2))
print('Public files',len(files)+1,'complete=',complete)
