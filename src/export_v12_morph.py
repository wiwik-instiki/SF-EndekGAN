"""V12 preparation and reproducible CPU-only integrity export. No source data or weights published."""
from pathlib import Path
import json,hashlib,shutil,sys,math,itertools
import numpy as np,torch
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent.parent;P=R/'07_PILOT_TRAINING';K=P/'KAGGLE_KERNEL_V12_MORPH';D=P/'KAGGLE_V12_MORPH_PRIVATE'
O=R/'08_FULL_EXPERIMENT/V12_MORPH/v12_morph';A=R/'10_PUBLICATION/GITHUB_EXPORT_20261203';dest=A/'results/V12_MORPH';dest.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(K));import v12_morph_bundle as b
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
assert all(sha(D/k)==v for k,v in json.loads((D/'SHA256SUMS.json').read_text()).items())
q=json.loads((D/'qc.json').read_text());sm=json.loads((K/'V12_DRY/SMOKE.json').read_text());assert sm['status']=='PASS_REAL_DATA' and sm['optimizer_steps']==0
shutil.copy2(D/'qc.json',dest/'V12_DATA_QC.json');shutil.copy2(K/'V12_DRY/SMOKE.json',dest/'V12_SMOKE.json');shutil.copy2(P/'V12_MORPH_PRIVATE/MORPH_LOO.json',dest/'V12_MORPH_LOO.json')
for f in (P/'v12_morph_descriptor.py',P/'v12_morph_runner.py',K/'v12_morph_bundle.py',Path(__file__)):shutil.copy2(f,A/'src'/f.name)
protocol=dict(status='PREPARED_SMOKE_PASS',kernel='niluhwiwiksrirahayu/sf-endekgan-v12-morphology-seed42',seed=42,init='V11 topology step200',control_steps=200,morph_steps=200,only_difference='.5*(paired descriptor reconstruction + same-class nearest source distance + inter-class margin)',descriptor_dimension=23,fit_targets=51,fit_sources=20,new_probe_targets=8,new_probe_sources=4,legacy_probe_targets=7,legacy_probe_sources=4,fit_loo='11/20, macro recall .52917; fit-only warning, not independent classifier accuracy',gate='Compare morph against matched control: positive flower-rosette margin change on frozen new probe, no decrease in prior mean IoU or topology pass count, and improved qualitative distinct contour identity; report per-class diversity and cross-category IoU. No full training or periodic rendering until independent visual identity gate is satisfied.',scope='Weak AI outer contour approximations; not landmark-precise or cultural labels, no class-specific fixed templates. One seed and four original training-pool probe sources. No official independent test.')
(dest/'V12_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
t=dest/'baseline_v11';t.mkdir(exist_ok=True)
for f in (K/'V12_DRY/v11').glob('prior_*.png'):shutil.copy2(f,t/f.name)
assert len(list(t.glob('prior_*.png')))==32
complete=(O/'results.json').is_file()
if complete:
 torch.set_num_threads(2);r=json.loads((O/'results.json').read_text());assert r['status']=='COMPLETE_V12_DIAGNOSTIC' and r['optimizer_steps']==400 and r['seed']==42
 v=json.loads((D/'vocab.json').read_text());d=dict(np.load(D/'morph.npz'));probe=np.flatnonzero(d['split']==2);fit=np.flatnonzero(d['split']==0)
 assert len(probe)==8 and len(fit)==51 and not set(d['source'][probe])&set(d['source'][fit])
 m=torch.from_numpy(d['mask'][probe]).float().unsqueeze(1);t=torch.from_numpy(d['txt'][probe]).long();fm=torch.from_numpy(d['mask'][fit]).float().unsqueeze(1)
 mu,sd,bank,bc,_=b.fit_morph_bank(fm,d['cat'][fit],d['source'][fit]);assert b.loo_morph(fm,d['cat'][fit],d['source'][fit])==r['morph_loo']
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)])
 names=['bunga','burung','roset','belah ketupat'];report={}
 panel=Image.new('RGB',(8*72,12*86),'white');pen=ImageDraw.Draw(panel)
 for stage_idx,stage in enumerate(('v11','control','morph')):
  f=D/'parent_topology.pt' if stage=='v11' else O/f'{stage}_step200.pt'
  ck=torch.load(f,map_location='cpu',weights_only=True);assert ck['seed']==42 and ck['steps']==200 and ck['vocab']==v
  if stage!='v11':
   assert ck['config']==stage and ck['parent_sha256']==sha(D/'parent_topology.pt')
   assert [x['step'] for x in r['logs'][stage]]==list(range(20,201,20))
   assert all(math.isfinite(x[k]) for x in r['logs'][stage] for k in ('loss','base','connectivity','euler','morphology','morph_rec','morph_prior','morph_margin'))
  mod=b.V8Shape(len(v)+2);mod.load_state_dict(ck['state'],strict=True);mod.eval();assert all(torch.isfinite(x).all() for x in ck['state'].values())
  out=dest/stage;out.mkdir(exist_ok=True);agree=[];passes=[];prior_iou=[];best=[];match=[];desc_match=[];maps=[];all_scores=[]
  with torch.inference_mode():
   rec,_,_=mod(t,m,False);post=b.aggregate(b.dice(rec,m),d['source'][probe]);post_iou=b.aggregate(b.iou(rec,m),d['source'][probe])
   for k,name in enumerate(names):
    ids=[v[w] for w in ['motif']+name.split()];tt=torch.tensor([ids+[0]*(12-len(ids))]*8)
    hard=(mod.decode(tt,z)>=.5).float();maps.append(hard);h=[b.hardstats(x[0].numpy()) for x in hard]
    passes.append(sum(x['pass_envelope'] for x in h))
    target=m[np.flatnonzero(d['cat'][probe]==k)]
    sim=torch.stack([b.iou(hard,x.expand_as(hard)) for x in target.unsqueeze(1)])
    prior_iou.append(float(sim.mean()));best.append(float(sim.max(1).values.mean()))
    allsim=torch.stack([b.iou(hard,x.expand_as(hard)).mean() for x in m.unsqueeze(1)])
    scores=[float(allsim[np.flatnonzero(d['cat'][probe]==j)].mean()) for j in range(4)];all_scores.append(scores);match.append(int(np.argmax(scores))==k)
    desc_match.append(int((b.morph_dist(b.morphology(hard),mu,sd,bank,bc).argmin(1)==k).sum()))
    for j in range(8):
     img=O/stage/f'prior_{k}_{j}.png';ar=np.asarray(Image.open(img).convert('L'));assert ar.shape==(64,64) and set(np.unique(ar))<={0,255}
     agree.append(float(np.mean((ar>0)==hard[j,0].numpy())));shutil.copy2(img,out/img.name)
     x=j*72;y=(stage_idx*4+k)*86;panel.paste(Image.open(img).convert('RGB'),(x,y+16));pen.text((x,y),f'{stage[:3]}:{name[:3]}{j}',fill='black')
   cross=float(np.mean([float(b.iou(maps[i],maps[j]).mean()) for i,j in itertools.combinations(range(4),2)]))
   metrics=dict(probe_posterior_dice=post,probe_posterior_iou=post_iou,prior_envelope_pass=sum(passes),prior_probe_macro_iou=float(np.mean(prior_iou)),prior_probe_best_of8_macro_iou=float(np.mean(best)),nearest_probe_class_matches=sum(match),cross_category_iou=cross,fit_descriptor_matches=sum(desc_match),flower_rosette_margin=.5*((all_scores[0][0]-all_scores[0][2])+(all_scores[2][2]-all_scores[2][0])))
   ref=r['results'][stage]['summary'];assert all(abs(metrics[k]-ref[k])<.005 for k in metrics), (stage,metrics,ref)
  assert len(agree)==32 and min(agree)>.99
  report[stage]=dict(checkpoint_sha256=sha(f),checkpoint_bytes=f.stat().st_size,strict_load=True,prior_count=32,min_prior_pixel_agreement=min(agree),metrics=metrics)
 panel.save(dest/'V12_PRIOR_COMPARISON.png');(dest/'V12_INTEGRITY.json').write_text(json.dumps(report,indent=2));shutil.copy2(O/'results.json',dest/'results.json')
 print(json.dumps(report,indent=2))
f=A/'README.md';s=f.read_text(encoding='utf-8');h='## V12 morphological contour diagnostic'
if h in s:s=s.split(h)[0].rstrip()+'\n\n'
s+='''
## V12 morphological contour diagnostic (2026-12-07)
V11 reduced fragmented outer envelopes but flower and rosette remained visually ambiguous. V12 adds 17 accepted weak AI contour annotations from nine additional source images (two rejected partial bird bodies), yielding 51 fit targets/20 sources plus 7 legacy probe targets/4 sources and 8 new frozen probe targets/4 sources, all original train pool. New probe sources absent V8–V11 component supervision; minimum dHash distance 20; not official independent test. No expert/cultural validation or fine landmark supervision. The 23-dimensional differentiable descriptor combines centered shape moments, boundary compactness and radial angular harmonics. Source-balanced fit bank; fit-only leave-one-source-out correctly identifies 11/20 sources (macro recall .52917), particularly weak on bird and flower/rosette separation. The descriptor is an experimental hypothesis, not reliable semantic classification. Both configurations start from V11 topology checkpoint, same source-balanced supervision and seed42, 200 updates each. Both retain topology loss; only morphology arm adds .5*(paired descriptor reconstruction + nearest same-class source distance + inter-class margin). New probe is excluded from fit and loss. CPU real-data forward/backward passed; no local optimizer steps. No fixed class templates, periodic renderer or full GAN.
'''
s+=('GPU outputs recovered and integrity verified; visual review and decision required.\n' if complete else 'Prepared only; no trained V12 result claimed.\n')
f.write_text(s,encoding='utf-8')
files=[x for x in A.rglob('*') if x.is_file() and '.git' not in x.parts and x.name!='SHA256SUMS.json']
assert not any(x.suffix.lower() in ('.pt','.npz','.zip','.safetensors','.pth') for x in files)
(A/'SHA256SUMS.json').write_text(json.dumps({x.relative_to(A).as_posix():sha(x) for x in files},indent=2))
print('Safe export files',len(files)+1,'complete=',complete)
