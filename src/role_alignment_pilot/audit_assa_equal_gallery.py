"""Equal-gallery diagnostic, frozen source folds. No GAN optimization, GPU, development or test pixels."""
from pathlib import Path
import json,hashlib,ast,csv,collections
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'ASSA_CONTOUR_TOPOLOGY_20261210';M=P/'ASSA_MATCHED_DISCRIMINATION_20261210';Z=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';O=P/'ASSA_EQUAL_GALLERY_20261210';O.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
prior=read(S/'CONTOUR_TOPOLOGY_DECISION.json');prev=read(M/'MATCHED_DISCRIMINATION.json');mp=read(M/'MATCHED_PROTOCOL.json')
assert sha(S/'FEATURE_BANK_PRIVATE.npz')==prior['private_feature_bank_sha256']==mp['feature_bank_sha256'] and sha(S/'GROUP_SPLIT_PRIVATE.json')==prior['private_fold_manifest_sha256']==mp['fold_manifest_sha256']
oldsrc=R/'10_PUBLICATION/validate_assa_descriptors.py';assert sha(oldsrc)==mp['legacy_source_sha256']
seeds=(42,123,2025);cats=('flora','fauna','dekoratif','geometris')
rows=read(R/'03_DATASET/MAIN_COMBINED_20261209/PRIMARY_TRAIN_PRIVATE.json');ids=[r['source_sha256'] for r in rows];idx={h:i for i,h in enumerate(ids)}
with np.load(S/'FEATURE_BANK_PRIVATE.npz',allow_pickle=False) as z:
 assert z['source_hashes'].tolist()==ids
 y=z['labels'];groups=z['groups'];m=torch.from_numpy(z['morph']);patch=torch.from_numpy(z['patch'])
folds=[(np.array([idx[h] for h in f['train']]),np.array([idx[h] for h in f['validation']])) for f in read(S/'GROUP_SPLIT_PRIVATE.json')]
assert len(rows)==295 and len(set(groups))==295 and sorted(np.concatenate([b for a,b in folds]))==list(range(295))
assert all(not set(groups[a])&set(groups[b]) for a,b in folds)
galleries={}
for seed in seeds:
 galleries[str(seed)]=[]
 for fi,(a,b) in enumerate(folds):
  rng=np.random.default_rng(np.random.SeedSequence([seed,fi]));n=min(int((y[a]==k).sum()) for k in range(4))
  chosen=np.concatenate([rng.choice(a[y[a]==k],n,replace=False) for k in range(4)])
  assert len(set(chosen))==4*n and not set(groups[chosen])&set(groups[b]);galleries[str(seed)].append(chosen.tolist())
put(O/'GALLERIES_PRIVATE.json',galleries)
protocol={'status':'LOCKED_EQUAL_GALLERY_DIAGNOSTIC','seeds':list(seeds),'fold_manifest_sha256':sha(S/'GROUP_SPLIT_PRIVATE.json'),'feature_bank_sha256':sha(S/'FEATURE_BANK_PRIVATE.npz'),'gallery_manifest_sha256':sha(O/'GALLERIES_PRIVATE.json'),'gallery_policy':'Within each fold sample without replacement exactly min class training count from each class; same gallery for all descriptors; retain all validation sources. Fit normalization on full original training fold for both full and equal gallery to isolate reference availability, not normalization. Repeat 3 seed draws. No tuning.','methods':['legacy Euclidean','CTP pooled Euclidean','CTP Chamfer (contour/topology + patch matching)'],'classifier':'3 nearest per class, mean squared distance; exact same decision rule as prior audit','scope':'Descriptive repeated gallery subsampling, not independent training seeds or causal proof. No development/test pixels or optimizer.'}
put(O/'EQUAL_GALLERY_PROTOCOL.json',protocol)
node=next(n for n in ast.parse(oldsrc.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name=='desc');ns={'torch':torch,'F':F};exec(compile(ast.Module(body=[node],type_ignores=[]),str(oldsrc),'exec'),ns)
arr=[]
for r in rows:
 f=R/r['image_path'];assert sha(f)==r['source_sha256']
 with Image.open(f) as im:arr.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float64))
x=torch.tensor(np.stack(arr)).permute(0,3,1,2).contiguous()/127.5-1
with torch.no_grad():old=torch.cat([ns['desc'](b)[0] for b in x.float().split(16)]).double()
del x,arr
features={'legacy':old,'CTP_pooled':torch.cat((m,patch.mean(1),patch.std(1,unbiased=False)),1),'CTP_Chamfer':m}
def sq(a,b):return ((a[:,None]-b[None])**2).mean(-1)
def chamfer(a,b):
 ds=((a[:,None,:,None,:]-b[None,:,None,:,:])**2).mean(-1)
 return (ds.min(-1).values.mean(-1)+ds.min(-2).values.mean(-1))/2
def score(ds,lab):return torch.stack([ds[:,lab==k].topk(3,largest=False).values.mean(1) for k in range(4)],1)
def metric(p,margin):
 cm=np.zeros((4,4),int);np.add.at(cm,(y,p),1);rec=cm.diagonal()/cm.sum(1);pre=cm.diagonal()/cm.sum(0).clip(1);f1=2*rec*pre/np.maximum(rec+pre,1e-12)
 return {'BA':float(rec.mean()),'accuracy':float(cm.trace()/295),'macro_F1':float(f1.mean()),'recall':rec.tolist(),'precision':pre.tolist(),'confusion':cm.tolist(),'flora_FP':int(cm[1:,0].sum()),'flora_FPR':float(cm[1:,0].sum()/177),'flora_FP_by_actual_class':cm[1:,0].tolist(),'mean_margin':float(margin.mean()),'macro_margin':float(np.mean([margin[y==k].mean() for k in range(4)])),'margin_by_class':[float(margin[y==k].mean()) for k in range(4)]}
pred={k:{s:np.full(295,-1) for s in ('full',*map(str,seeds))} for k in features};marg={k:{s:np.zeros(295) for s in ('full',*map(str,seeds))} for k in features};foldcounts=[]
for fi,(a,b) in enumerate(folds):
 loc={j:i for i,j in enumerate(a)};foldcounts.append({'fold':fi,'full_counts':np.bincount(y[a],minlength=4).tolist(),'equal_per_class':min(np.bincount(y[a],minlength=4)).item(),'validation':len(b)})
 for name,f in features.items():
  mu=f[a].mean(0);sd=f[a].std(0,unbiased=False).clamp_min(.02);ds=sq((f[b]-mu)/sd,(f[a]-mu)/sd)
  if name=='CTP_Chamfer':
   pu=patch[a].mean((0,1));ps=patch[a].std((0,1),unbiased=False).clamp_min(.02);pa=(patch[a]-pu)/ps;pb=(patch[b]-pu)/ps
   ds=ds+torch.cat([chamfer(pb[i:i+4],pa) for i in range(0,len(pb),4)])
  for key in ('full',*map(str,seeds)):
   ix=np.arange(len(a)) if key=='full' else np.array([loc[j] for j in galleries[key][fi]])
   sc=score(ds[:,ix],y[a[ix]]);pred[name][key][b]=sc.argmin(1).numpy()
   truth=torch.tensor(y[b],dtype=torch.long);pos=sc[torch.arange(len(b)),truth];neg=sc.masked_fill(F.one_hot(truth,4).bool(),torch.inf).min(1).values;marg[name][key][b]=((neg-pos)/(neg+pos+1e-12)).numpy()
 print('FOLD',fi,foldcounts[-1],flush=True)
res={}
for name in features:
 q={key:metric(pred[name][key],marg[name][key]) for key in pred[name]}
 base=prev['morphology'][name+'/balanced3NN'];assert q['full']['confusion']==base['confusion'] and abs(q['full']['mean_margin']-base['mean_relative_correct_margin'])<1e-12
 keys=('BA','accuracy','macro_F1','flora_FP','flora_FPR','mean_margin','macro_margin')
 mean={k:float(np.mean([q[str(s)][k] for s in seeds])) for k in keys};std={k:float(np.std([q[str(s)][k] for s in seeds],ddof=1)) for k in keys}
 mean['recall']=np.mean([q[str(s)]['recall'] for s in seeds],axis=0).tolist();mean['precision']=np.mean([q[str(s)]['precision'] for s in seeds],axis=0).tolist();mean['margin_by_class']=np.mean([q[str(s)]['margin_by_class'] for s in seeds],axis=0).tolist();mean['flora_FP_by_actual_class']=np.mean([q[str(s)]['flora_FP_by_actual_class'] for s in seeds],axis=0).tolist()
 trans=[]
 for s in seeds:
  p=pred[name][str(s)];f=pred[name]['full'];trans.append({'seed':s,'nonflora_FP_removed':int(((y!=0)&(f==0)&(p!=0)).sum()),'nonflora_FP_added':int(((y!=0)&(f!=0)&(p==0)).sum()),'flora_TP_lost':int(((y==0)&(f==0)&(p!=0)).sum()),'flora_TP_gained':int(((y==0)&(f!=0)&(p==0)).sum())})
 res[name]={'runs':q,'equal_mean':mean,'equal_sd':std,'delta_equal_minus_full':{k:mean[k]-q['full'][k] for k in keys},'transition_counts':trans}
np.savez_compressed(O/'OOF_EQUAL_GALLERY_PRIVATE.npz',source_hashes=np.array(ids),labels=y,**{name+'__'+s:p for name,v in pred.items() for s,p in v.items()},**{'margin__'+name+'__'+s:p for name,v in marg.items() for s,p in v.items()})
# Audit only known lineage, no test pixels or inference of physical-design identity.
contract=read(Z/'AUXILIARY_COMPARISON_CONTRACT.json');assert sha(Z/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json')==contract['manifest_sha256']['FULL_CATALOG_WEAK_CAPTION_PRIVATE.json']
aux=read(Z/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json');lookup={r['source_sha256']:r for r in aux};assert all(h in lookup for h in ids)
rr=[lookup[h] for h in ids];assert all(q['sampling_group']==g for q,g in zip(rr,groups))
A=S/'EXPERT_REVIEW_PRIVATE'
def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
blank=csvread(A/'REVIEWER_BLIND_TEMPLATE.csv');key=csvread(A/'DRAFT_REFERENCE_KEY_PRIVATE.csv');sheets=sorted((A/'CONTACT_SHEETS').glob('*.jpg'))
assert len(blank)==len(key)==332 and len({q['review_id'] for q in blank})==332 and {q['review_id'] for q in blank}=={q['review_id'] for q in key}
assert set(ids)=={q['source_sha256'] for q in key if q['split']=='train'} and len(sheets)==17
allgroups=collections.Counter(q['sampling_group'] for q in aux)
audit={'train_sources':295,'unique_sha256':len(set(ids)),'recorded_source_groups':len(set(groups)),'fold_overlap_groups':0,'catalog_mapping_verified':295,'catalog_groups_with_other_views':sum(allgroups[g]>1 for g in groups),'independent_design_verified_field':dict(collections.Counter(str(q['independent_design_verified']) for q in rr)),'source_medium':dict(collections.Counter(str(q['source_medium']) for q in rr)),'caption_provenance':dict(collections.Counter(q['caption_provenance'] for q in rows)),'expert_template_rows':len(blank),'template_status_counts':dict(collections.Counter(q['review_status'] for q in blank)),'template_completed_with_reviewer_and_class':sum(q['review_status']=='VERIFIED' and bool(q['reviewer_id']) and bool(q['motif_class']) for q in blank),'additional_csv_files_in_review_folder':[f.name for f in A.glob('*.csv') if f.name not in ('REVIEWER_BLIND_TEMPLATE.csv','DRAFT_REFERENCE_KEY_PRIVATE.csv')],'contact_sheets':len(sheets),'contact_sheet_hashes_match_previous':all(sha(f)==prior['expert_review']['sheet_sha256'][f.name] for f in sheets),'template_hash_match_previous':sha(A/'REVIEWER_BLIND_TEMPLATE.csv')==prior['expert_review']['template_sha256'],'draft_key_hash_match_previous':sha(A/'DRAFT_REFERENCE_KEY_PRIVATE.csv')==prior['expert_review']['private_key_sha256'],'unverified_development_group_rows':sum(q['source_group']=='unverified_development_group' for q in key if q['split']=='development'),'limitations':'Template and folder audit only; no expert responses inferred outside folder. Catalog groups and exact hashes do not prove independent physical fabric designs or absence of near duplicates; no new near-duplicate search. Development only metadata from existing review key; no development/test image pixels.'}
put(O/'EXPERT_LINEAGE_AUDIT.json',audit)
out={'status':'COMPLETE_CPU_EQUAL_GALLERY','results':res,'fold_counts':foldcounts,'audit':audit,'optimizer_steps':0,'gpu_used':False,'architecture_changed':False,'development_pixels_accessed':False,'test_accessed':False,'limitations':['Three repeated gallery seeds reuse the same 295 OOF sources; SD is gallery sensitivity, not confidence interval. Equal-gallery changes reference coverage as well as class-count imbalance; effects are not causal estimates of density alone.','Normalization held fixed on full training fold by design. CTP Chamfer uses a different distance, pooled CTP offers matched Euclidean contrast. No independent labels or new held-out evaluation.']}
put(O/'EQUAL_GALLERY_RESULTS.json',out)
print('RESULT',json.dumps({'folds':foldcounts,'results':{k:{'full':{i:v['runs']['full'][i] for i in keys},'equal':v['equal_mean'],'sd':v['equal_sd'],'transitions':v['transition_counts']} for k,v in res.items()},'audit':audit}),flush=True)
