"""Matched-head descriptor diagnostic; CPU only, frozen original 5-fold source groups."""
from pathlib import Path
import json,hashlib,ast,collections,itertools,csv
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'ASSA_CONTOUR_TOPOLOGY_20261210';O=P/'ASSA_MATCHED_DISCRIMINATION_20261210';O.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
prior=read(S/'CONTOUR_TOPOLOGY_DECISION.json');assert sha(S/'FEATURE_BANK_PRIVATE.npz')==prior['private_feature_bank_sha256'] and sha(S/'GROUP_SPLIT_PRIVATE.json')==prior['private_fold_manifest_sha256']
newsrc=R/'10_PUBLICATION/validate_assa_contour_topology.py';oldsrc=R/'10_PUBLICATION/validate_assa_descriptors.py';assert sha(newsrc)==prior['runner_sha256']
def funcs(p,names,ns):
 tree=ast.parse(p.read_text(encoding='utf-8-sig'));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns);return ns
old=funcs(oldsrc,{'desc'},{'torch':torch,'F':F})['desc']
ns=funcs(newsrc,{'field','soft_euler','descriptor','transform'},{'torch':torch,'F':F});new=ns['descriptor']
rows=read(R/'03_DATASET/MAIN_COMBINED_20261209/PRIMARY_TRAIN_PRIVATE.json');ids=[r['source_sha256'] for r in rows];idx={h:i for i,h in enumerate(ids)}
with np.load(S/'FEATURE_BANK_PRIVATE.npz',allow_pickle=False) as z:
 assert z['source_hashes'].tolist()==ids
 y=z['labels'];l=z['layout_labels'];groups=z['groups'];m=torch.from_numpy(z['morph']);lay=torch.from_numpy(z['layout']);patch=torch.from_numpy(z['patch'])
folds=[(np.array([idx[h] for h in f['train']]),np.array([idx[h] for h in f['validation']])) for f in read(S/'GROUP_SPLIT_PRIVATE.json')]
assert len(rows)==295 and len(set(groups))==295 and all(not set(groups[a])&set(groups[b]) and len(a)+len(b)==295 for a,b in folds)
assert sorted(np.concatenate([b for a,b in folds]))==list(range(295))
gates=read(S/'LOCKED_GATES.json')
protocol={'status':'LOCKED_MATCHED_DIAGNOSTIC','fold_manifest_sha256':sha(S/'GROUP_SPLIT_PRIVATE.json'),'feature_bank_sha256':sha(S/'FEATURE_BANK_PRIVATE.npz'),'legacy_source_sha256':sha(oldsrc),'contour_source_sha256':sha(newsrc),'classifiers':['nearest centroid','class-balanced 3-NN (three nearest per class, uniform priors)'],'normalization':'training fold coordinate mean and population SD floor 0.02, squared Euclidean mean; patch Chamfer supplementary under same balanced 3-NN','CTP_vector':'78 contour/topology coordinates plus per-coordinate mean and population SD across 16 patches (48 additional coordinates); no learned feature weighting','orientation':'both legacy and C4 descriptors evaluated using same nearest centroid, four-rotation train augmentation and orbit-averaged class scores; also unaugmented centroid for comparison. Same directional subset.','gates':gates,'scope':'fixed diagnostic comparisons, no candidate selection or tuning; repeated CV on provisional labels; no development or official test pixels; no GAN optimization'}
put(O/'MATCHED_PROTOCOL.json',protocol)
arr=[]
for r in rows:
 f=R/r['image_path'];assert sha(f)==r['source_sha256']
 with Image.open(f) as im:arr.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float64))
x=torch.tensor(np.stack(arr)).permute(0,3,1,2).contiguous()/127.5-1
def bat(fun,x):
 with torch.no_grad():out=[fun(b) for b in x.split(16)]
 return [torch.cat([o[i] for o in out]).double() for i in range(len(out[0]))]
oldm,oldl=bat(old,x.float());mm,ll,pp=bat(new,x)
assert torch.allclose(mm,m,atol=1e-10,rtol=1e-10) and torch.allclose(ll,lay,atol=1e-10,rtol=1e-10) and torch.allclose(pp,patch,atol=1e-10,rtol=1e-10)
feat={'legacy':oldm,'contour_topology':m,'CTP_pooled':torch.cat((m,patch.mean(1),patch.std(1,unbiased=False)),1)}
def norm(a,b):
 mu=a.mean(0);sd=a.std(0,unbiased=False).clamp_min(.02);return (a-mu)/sd,(b-mu)/sd
def sq(a,b):return ((a[:,None]-b[None])**2).mean(-1)
def centroid(a,b,labels,n):return sq(b,torch.stack([a[labels==k].mean(0) for k in range(n)]))
def knn(ds,labels,n):return torch.stack([ds[:,labels==k].topk(3,largest=False).values.mean(1) for k in range(n)],1)
def chamfer(a,b):
 d=((a[:,None,:,None,:]-b[None,:,None,:,:])**2).mean(-1)
 return (d.min(-1).values.mean(-1)+d.min(-2).values.mean(-1))/2
def stats(p,t,n):
 cm=np.zeros((n,n),int);np.add.at(cm,(t,p),1);rec=cm.diagonal()/cm.sum(1).clip(1);pre=cm.diagonal()/cm.sum(0).clip(1);f1=2*rec*pre/np.maximum(rec+pre,1e-12)
 q={'BA':float(rec.mean()),'accuracy':float(cm.trace()/cm.sum()),'macro_F1':float(f1.mean()),'recall':rec.tolist(),'precision':pre.tolist(),'confusion':cm.tolist(),'prediction_counts':cm.sum(0).tolist()}
 if n==4:q.update(flora_FP=int(cm[1:,0].sum()),flora_FPR=float(cm[1:,0].sum()/cm[1:,:].sum()),flora_FN=int(cm[0,1:].sum()),flora_FP_by_actual_class=cm[1:,0].tolist())
 return q
# OOF distances and predictions; pairwise separation measured in fold-calibrated space.
pred={f'{k}/{h}':np.full(295,-1) for k in feat for h in ('centroid','balanced3NN')};pred['CTP_Chamfer/balanced3NN']=np.full(295,-1)
margin={k:np.zeros(295) for k in pred};sep={k:[] for k in feat}
for fi,(a,b) in enumerate(folds):
 for k,f in feat.items():
  aa,bb=norm(f[a],f[b]);ds=sq(bb,aa)
  # per-class nearest centroid distances yield cross-class confusion geometry
  cd=centroid(aa,bb,y[a],4);kd=knn(ds,y[a],4)
  for h,score in [('centroid',cd),('balanced3NN',kd)]:
   name=f'{k}/{h}';pred[name][b]=score.argmin(1).numpy()
   tr=torch.tensor(y[b],dtype=torch.long);pos=score[torch.arange(len(b)),tr];neg=score.masked_fill(F.one_hot(tr,4).bool(),torch.inf).min(1).values
   margin[name][b]=((neg-pos)/(neg+pos+1e-12)).numpy()
  sep[k].append({'fold':fi,'class_mean_distance_matrix':[[float(ds[y[b]==i][:,y[a]==j].mean()) for j in range(4)] for i in range(4)]})
 aa,bb=norm(m[a],m[b]);pu=patch[a].mean((0,1));ps=patch[a].std((0,1),unbiased=False).clamp_min(.02);pa=(patch[a]-pu)/ps;pb=(patch[b]-pu)/ps
 score=knn(sq(bb,aa)+torch.cat([chamfer(pb[i:i+4],pa) for i in range(0,len(pb),4)]),y[a],4)
 name='CTP_Chamfer/balanced3NN';pred[name][b]=score.argmin(1).numpy();tr=torch.tensor(y[b],dtype=torch.long);pos=score[torch.arange(len(b)),tr];neg=score.masked_fill(F.one_hot(tr,4).bool(),torch.inf).min(1).values;margin[name][b]=((neg-pos)/(neg+pos+1e-12)).numpy()
 print('MORPH_FOLD',fi,flush=True)
results={k:{**stats(v,y,4),'mean_relative_correct_margin':float(margin[k].mean()),'mean_margin_by_class':[float(margin[k][y==i].mean()) for i in range(4)],'per_fold_BA':[stats(v[b],y[b],4)['BA'] for a,b in folds]} for k,v in pred.items()}
# Orientation geometry: real rotated inputs; do not assume legacy descriptor transforms exactly.
rot={'legacy':[oldl],'C4':[lay]}
for k in (1,2,3):
 rx=torch.rot90(x,k,(-2,-1));rot['legacy'].append(bat(old,rx.float())[1]);rot['C4'].append(bat(new,rx)[1])
valid=l>=0;hv=(l==0)|(l==1);perm=np.array([1,0,2]);lp={};rp={};geom={}
for name,rr in rot.items():
 for head in ('centroid','orbit_centroid'):
  key=name+'/'+head;lp[key]=np.full(295,-1);rp[key]=np.full(295,-1)
  for a,b in folds:
   a=a[valid[a]];b=b[valid[b]];labels=l[a]
   if head=='centroid':
    aa,bb=norm(rr[0][a],rr[0][b]);mu=rr[0][a].mean(0);sd=rr[0][a].std(0,unbiased=False).clamp_min(.02);p0=torch.stack([aa[labels==i].mean(0) for i in range(3)])
    lp[key][b]=sq(bb,p0).argmin(1).numpy();rp[key][b]=sq((rr[1][b]-mu)/sd,p0).argmin(1).numpy()
   else:
    tr=torch.cat([rr[k][a] for k in range(4)]);lab=np.concatenate([perm[labels] if k%2 else labels for k in range(4)])
    mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(.02);p0=torch.stack([((tr-mu)/sd)[lab==i].mean(0) for i in range(3)])
    def orbit(k):
     a=[]
     for j in range(4):
      s=sq((rr[(j+k)%4][b]-mu)/sd,p0);a.append(s[:,perm] if j%2 else s)
     return torch.stack(a).mean(0).argmin(1).numpy()
    lp[key][b]=orbit(0);rp[key][b]=orbit(1)
  geom[key]={**stats(lp[key][valid],l[valid],3),'joint_HV_correct':float(((lp[key][hv]==l[hv])&(rp[key][hv]==1-l[hv])).mean()),'rotation_label_consistency':float((rp[key][valid]==perm[lp[key][valid]]).mean()),'HV_count':int(hv.sum())}
 print('LAYOUT',name,flush=True)
# Fixed orientation-specific geometry (edge directional energy; horizontal edges have vertical normal).
ori=lay.reshape(295,3,20)[:,:,:4].mean(1);hvscore=(ori[:,1]-ori[:,0])/(ori[:,1]+ori[:,0]+1e-12);diagscore=(ori[:,2]+ori[:,3]-ori[:,0]-ori[:,1])
geometry={'horizontal_vertical_normal_contrast_by_label':{str(k):{'median':float(hvscore[l==k].median()),'mean':float(hvscore[l==k].mean()),'n':int((l==k).sum())} for k in range(3)},'diagonal_directional_contrast_by_label':{str(k):float(diagscore[l==k].median()) for k in range(3)},'interpretation':'Directional gradient normal is not necessarily motif repeat direction; diagonal responses have different sampling lengths. Descriptive, not calibrated angle classifier.'}
summary={'status':'COMPLETE_CPU_MATCHED_DIAGNOSTIC','source_count':295,'folds':5,'morphology':results,'separation':sep,'layout':geom,'orientation_geometry':geometry,'expert_verified_rows':0,'optimizer_steps':0,'architecture_changed':False,'test_accessed':False,'development_accessed':False,'limitations':['Matched classifier/normalization and split; pooled patch summaries differ from Chamfer correspondence, explicitly distinguished. Legacy original float32 features vs CTP float64 computation.','Three nearest neighbours per class equalizes vote counts, not distribution density. Larger classes can still have closer neighbours.','All labels provisional. Reused training source CV is exploratory, not independent confirmation. Orientation subset not expert verified. No GPU release.']}
put(O/'MATCHED_DISCRIMINATION.json',summary)
np.savez_compressed(O/'OOF_PREDICTIONS_PRIVATE.npz',source_hashes=np.array(ids),labels=y,layout_labels=l,**{k.replace('/','__'):v for k,v in pred.items()},**{'margin_'+k.replace('/','__'):v for k,v in margin.items()},**{'layout_'+k.replace('/','__'):v for k,v in lp.items()})
print('RESULT',json.dumps({'morphology':results,'layout':geom,'orientation_geometry':geometry}),flush=True)
