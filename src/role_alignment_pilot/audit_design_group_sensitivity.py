"""Provisional design-group leakage sensitivity. CPU, no model optimization or split mutation."""
from pathlib import Path
import json,hashlib,ast,collections
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'ASSA_CONTOUR_TOPOLOGY_20261210';M=P/'ASSA_MATCHED_DISCRIMINATION_20261210';L=P/'SOURCE_LINEAGE_AUDIT_20261210';O=P/'ASSA_DESIGN_LEAKAGE_SENSITIVITY_20261210';O.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
mp=read(M/'MATCHED_PROTOCOL.json');lv=read(L/'LINEAGE_VERIFICATION.json');lp=read(L/'LINEAGE_PROTOCOL.json');prior=read(M/'MATCHED_DISCRIMINATION.json')
assert sha(S/'FEATURE_BANK_PRIVATE.npz')==mp['feature_bank_sha256'] and sha(S/'GROUP_SPLIT_PRIVATE.json')==mp['fold_manifest_sha256']
assert sha(L/'PROVISIONAL_DESIGN_GROUP_SPLIT_PRIVATE.json')==lv['artifact_sha256']['PROVISIONAL_DESIGN_GROUP_SPLIT_PRIVATE.json']
meta=R/'03_DATASET/MAIN_COMBINED_20261209';assert all(sha(meta/n)==h for n,h in lp['protected_manifest_sha256'].items())
rows=read(meta/'PRIMARY_TRAIN_PRIVATE.json');ids=[r['source_sha256'] for r in rows];ix={h:i for i,h in enumerate(ids)}
with np.load(S/'FEATURE_BANK_PRIVATE.npz',allow_pickle=False) as z:
 assert z['source_hashes'].tolist()==ids;y=z['labels'];m=torch.from_numpy(z['morph']);patch=torch.from_numpy(z['patch'])
assert len(ids)==len(set(ids))==295
gd=read(L/'PROVISIONAL_DESIGN_GROUP_SPLIT_PRIVATE.json');assert gd['status']=='PROVISIONAL_NOT_ADOPTED'
gm={h:c['group'] for c in gd['strong_clusters'] for h in c['members']};g=np.array([gm[h] for h in ids]);assert len(set(g))==291
cc=collections.Counter(g);flag=np.array([cc[k]>1 for k in g]);assert int(flag.sum())==8
def folds(a):return [(np.array([ix[h] for h in f['train']]),np.array([ix[h] for h in f['validation']])) for f in a]
old=folds(read(S/'GROUP_SPLIT_PRIVATE.json'));new=folds(gd['folds']);purged=[(a[~np.isin(g[a],g[b])],b) for a,b in old]
for fs in (old,new,purged):
 assert sorted(np.concatenate([b for a,b in fs]))==list(range(295))
 assert all(not set(a)&set(b) for a,b in fs)
assert all(not set(g[a])&set(g[b]) for fs in (new,purged) for a,b in fs)
removed=[len(a)-len(c) for (a,b),(c,e) in zip(old,purged)];assert sum(removed)==8
# Two sensitivity designs: full regrouping vs same validation folds with flagged siblings removed.
protocol={'status':'LOCKED_DIAGNOSTIC','scope':'295 primary training sources, 291 provisional design groups, four suspected pairs only. No development/test pixels.','conditions':{'old':'original source-group folds','purged_old':'same old validation folds, remove any training reference sharing a provisional group with a validation source; refit normalization on remaining train references','proposed':'proposed 291-group five folds, no group overlap'},'classifiers':['nearest centroid','per-class 3 nearest neighbors with mean squared distance'],'normalization':'train fold coordinate mean, population SD floor .02; same rule as matched diagnostic','descriptors':['Legacy 72','Contour/topology 78','CTP pooled 126','CTP Chamfer (3NN only)'],'old_fold_sha256':sha(S/'GROUP_SPLIT_PRIVATE.json'),'proposed_fold_sha256':sha(L/'PROVISIONAL_DESIGN_GROUP_SPLIT_PRIVATE.json'),'feature_bank_sha256':sha(S/'FEATURE_BANK_PRIVATE.npz'),'limits':'Provisional group membership not ground truth. Same sources and labels reused. Regrouping changes other train references; purging is more targeted but may change normalization and gallery density. No inference of leakage causality or independent validation. No hyperparameter search.'}
put(O/'SENSITIVITY_PROTOCOL.json',protocol)
source=R/'10_PUBLICATION/validate_assa_descriptors.py';assert sha(source)==mp['legacy_source_sha256']
node=next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name=='desc');ns={'torch':torch,'F':F};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
arr=[]
for q in rows:
 f=R/q['image_path'];assert sha(f)==q['source_sha256']
 with Image.open(f) as im:arr.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float64))
x=torch.tensor(np.stack(arr)).permute(0,3,1,2).contiguous()/127.5-1
with torch.no_grad():legacy=torch.cat([ns['desc'](b)[0] for b in x.float().split(16)]).double()
del x,arr
feat={'legacy':legacy,'contour_topology':m,'CTP_pooled':torch.cat((m,patch.mean(1),patch.std(1,unbiased=False)),1)}
def norm(a,b):
 mu=a.mean(0);sd=a.std(0,unbiased=False).clamp_min(.02);return (a-mu)/sd,(b-mu)/sd
def sq(a,b):return ((a[:,None]-b[None])**2).mean(-1)
def knn(ds,l):return torch.stack([ds[:,l==k].topk(3,largest=False).values.mean(1) for k in range(4)],1)
def chamfer(a,b):
 d=((a[:,None,:,None,:]-b[None,:,None,:,:])**2).mean(-1);return (d.min(-1).values.mean(-1)+d.min(-2).values.mean(-1))/2
def stats(p,truth):
 cm=np.zeros((4,4),int);np.add.at(cm,(truth,p),1);rec=cm.diagonal()/cm.sum(1).clip(1);pre=cm.diagonal()/cm.sum(0).clip(1);f1=2*rec*pre/np.maximum(rec+pre,1e-12)
 return {'BA':float(rec.mean()),'macro_F1':float(f1.mean()),'accuracy':float(cm.trace()/cm.sum()),'recall':rec.tolist(),'precision':pre.tolist(),'flora_FP':int(cm[1:,0].sum()),'flora_FPR':float(cm[1:,0].sum()/cm[1:,:].sum()),'flora_FP_by_class':cm[1:,0].tolist(),'confusion':cm.tolist()}
names=[f'{k}/{h}' for k in feat for h in ('centroid','balanced3NN')]+['CTP_Chamfer/balanced3NN']
pred={s:{k:np.full(295,-1) for k in names} for s in ('old','purged_old','proposed')};margin={s:{k:np.zeros(295) for k in names} for s in pred}
sizes={}
for s,fs in [('old',old),('purged_old',purged),('proposed',new)]:
 sizes[s]=[]
 for fi,(a,b) in enumerate(fs):
  sizes[s].append({'fold':fi,'train':len(a),'validation':len(b),'provisional_group_overlap':len(set(g[a])&set(g[b])),'train_class_counts':np.bincount(y[a],minlength=4).tolist(),'validation_class_counts':np.bincount(y[b],minlength=4).tolist()})
  def save(k,sc):
   pred[s][k][b]=sc.argmin(1).numpy();t=torch.tensor(y[b],dtype=torch.long);pos=sc[torch.arange(len(b)),t];neg=sc.masked_fill(F.one_hot(t,4).bool(),torch.inf).min(1).values;margin[s][k][b]=((neg-pos)/(neg+pos+1e-12)).numpy()
  for k,f in feat.items():
   aa,bb=norm(f[a],f[b]);ds=sq(bb,aa);cent=torch.stack([aa[y[a]==i].mean(0) for i in range(4)])
   save(k+'/centroid',sq(bb,cent));save(k+'/balanced3NN',knn(ds,y[a]))
  aa,bb=norm(m[a],m[b]);pu=patch[a].mean((0,1));ps=patch[a].std((0,1),unbiased=False).clamp_min(.02);pa=(patch[a]-pu)/ps;pb=(patch[b]-pu)/ps
  save('CTP_Chamfer/balanced3NN',knn(sq(bb,aa)+torch.cat([chamfer(pb[i:i+4],pa) for i in range(0,len(pb),4)]),y[a]))
  print('FOLD',s,fi,flush=True)
out={}
with np.load(M/'OOF_PREDICTIONS_PRIVATE.npz',allow_pickle=False) as z:
 assert z['source_hashes'].tolist()==ids
 for k in names:
  assert np.array_equal(pred['old'][k],z[k.replace('/','__')])
  assert np.max(np.abs(margin['old'][k]-z['margin_'+k.replace('/','__')]))<1e-12
  v={s:{**stats(p[k],y),'macro_margin':float(np.mean([margin[s][k][y==i].mean() for i in range(4)])),'candidate_correct':int((p[k][flag]==y[flag]).sum()),'other_correct':int((p[k][~flag]==y[~flag]).sum())} for s,p in pred.items()}
  assert all(v['old'][i]==prior['morphology'][k][i] for i in ('confusion','BA','macro_F1','flora_FP'))
  for s in ('purged_old','proposed'):
   a,b=pred['old'][k],pred[s][k];v[s]['changed_predictions']=int((a!=b).sum());v[s]['candidate_changed']=int((a[flag]!=b[flag]).sum());v[s]['correct_to_wrong']=int(((a==y)&(b!=y)).sum());v[s]['wrong_to_correct']=int(((a!=y)&(b==y)).sum());v[s]['delta_vs_old']={i:v[s][i]-v['old'][i] for i in ('BA','macro_F1','flora_FP','macro_margin')};v[s]['delta_vs_old']['flora_recall']=v[s]['recall'][0]-v['old']['recall'][0]
  out[k]=v
assert all(sha(meta/n)==h for n,h in lp['protected_manifest_sha256'].items())
np.savez_compressed(O/'OOF_SENSITIVITY_PRIVATE.npz',source_hashes=np.array(ids),labels=y,provisional_groups=g,candidate_mask=flag,**{s+'__'+k.replace('/','__'):p for s,v in pred.items() for k,p in v.items()},**{'margin__'+s+'__'+k.replace('/','__'):p for s,v in margin.items() for k,p in v.items()})
result={'status':'COMPLETE_CPU_PROVISIONAL_GROUP_SENSITIVITY','sources':295,'provisional_groups':291,'candidate_sources':8,'candidate_pairs':4,'expert_confirmed_pairs':0,'old_cross_fold_candidate_edges':4,'purged_reference_occurrences':sum(removed),'purged_by_fold':removed,'fold_sizes':sizes,'results':out,'prediction_count':295*7*3,'old_predictions_exactly_reproduced':True,'official_manifest_hashes_unchanged':True,'gpu_used':False,'optimizer_steps':0,'architecture_changed':False,'development_pixels_accessed':False,'test_accessed':False,'limitations':protocol['limits']+' All labels remain provisional. No expert adjudication performed; only potential within-training CV leakage, not official holdout leakage.','decision':'HOLD GPU and adoption of design-group split pending independent annotation and lineage review. Keep ABSE and structural diversity objective as candidate.'}
put(O/'DESIGN_LEAKAGE_SENSITIVITY.json',result)
print('RESULT',json.dumps({'purged':removed,'results':{k:{s:{i:q[i] for i in ('BA','macro_F1','flora_FP','recall','macro_margin','candidate_correct','other_correct')}|({'changed_predictions':q['changed_predictions'],'candidate_changed':q['candidate_changed'],'delta':q['delta_vs_old']} if s!='old' else {}) for s,q in v.items()} for k,v in out.items()}}),flush=True)
