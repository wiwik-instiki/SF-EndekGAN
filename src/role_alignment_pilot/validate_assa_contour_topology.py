"""ASSA contour/topology/patch diagnostic. CPU, fixed source-group folds, no optimizer or official test."""
from pathlib import Path
import json,hashlib,csv,collections,ast,itertools,sys,math
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from PIL import Image,ImageDraw,ImageOps
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';O=P/'ASSA_CONTOUR_TOPOLOGY_20261210';O.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(rows):
 a=[]
 for r in rows:
  f=R/r['image_path'];assert sha(f)==r['source_sha256']
  with Image.open(f) as im:a.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float64))
 return torch.tensor(np.stack(a))/127.5-1
def layout(s):
 q=[i for i,k in enumerate(('horizontal','vertikal','diagonal')) if k in s.casefold()];return q[0] if len(q)==1 else -1
cats=('flora','fauna','dekoratif','geometris')
gate={'morph_BA_min':.45,'flora_recall_min':.50,'minimum_class_recall':.40,'layout_BA_min':.60,'layout_min_support':3,'joint_rotation_min':.70,'permutation_max':1e-5,'layout_equivariance_max':1e-8,'gradient_min':1e-9,'independent_expert_labels_required':True,'scope':'New candidate engineering gates fixed before CV. Previous gates not changed. No reuse of development pixels for model selection; 5 folds inside primary training only. No official test.'}
put(O/'LOCKED_GATES.json',gate)
meta=R/'03_DATASET/MAIN_COMBINED_20261209';tr=read(meta/'PRIMARY_TRAIN_PRIVATE.json');dev=read(S/'DEVELOPMENT_PRIVATE.json');aux=read(S/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json');gm={q['source_sha256']:q['sampling_group'] for q in aux}
assert len(tr)==295 and len(dev)==37 and not set(q['source_sha256'] for q in tr)&set(q['source_sha256'] for q in dev)
groups=np.array([gm[q['source_sha256']] for q in tr]);assert len(set(groups))==295
y=np.array([cats.index(q['category']) for q in tr]);l=np.array([layout(q['verified_layout']) for q in tr])
folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y,groups))
assert all(not set(groups[a])&set(groups[b]) for a,b in folds) and sorted(np.concatenate([b for a,b in folds]))==list(range(295))
put(O/'GROUP_SPLIT_PRIVATE.json',[{'fold':i,'train':[tr[k]['source_sha256'] for k in a],'validation':[tr[k]['source_sha256'] for k in b]} for i,(a,b) in enumerate(folds)])
# Blind review worksheet; drafts separate, private. Reviewers see IDs and photos only.
A=O/'EXPERT_REVIEW_PRIVATE';A.mkdir(exist_ok=True);(A/'CONTACT_SHEETS').mkdir(exist_ok=True)
allrows=tr+dev;order=sorted(range(len(allrows)),key=lambda i:hashlib.sha256(('ASSA_REVIEW_V1'+allrows[i]['source_sha256']).encode()).hexdigest())
fields=['review_id','reviewer_id','motif_class','primary_shape','secondary_shape','contour_closed','topology_holes','branching','layout_orientation','repeat_pattern','symmetry','confidence','ambiguous','notes','review_status']
draftfields=['review_id','source_sha256','image_path','split','source_group','provisional_class','provisional_morphology','provisional_layout','caption_provenance']
with (A/'REVIEWER_BLIND_TEMPLATE.csv').open('w',encoding='utf-8-sig',newline='') as f,(A/'DRAFT_REFERENCE_KEY_PRIVATE.csv').open('w',encoding='utf-8-sig',newline='') as g:
 w=csv.DictWriter(f,fields);w.writeheader();dw=csv.DictWriter(g,draftfields);dw.writeheader()
 for j,i in enumerate(order):
  q=allrows[i];key=f'E{j+1:04d}';w.writerow({'review_id':key,'review_status':'PENDING'})
  dw.writerow(dict(review_id=key,source_sha256=q['source_sha256'],image_path=q['image_path'],split='train' if i<295 else 'development',source_group=gm.get(q['source_sha256'],'unverified_development_group'),provisional_class=q['category'],provisional_morphology=q['verified_morphology'],provisional_layout=q['verified_layout'],caption_provenance=q['caption_provenance']))
for k in range(0,len(order),20):
 sheet=Image.new('RGB',(1000,840),'white');dr=ImageDraw.Draw(sheet)
 for j,i in enumerate(order[k:k+20]):
  q=allrows[i];f=R/q['image_path'];assert sha(f)==q['source_sha256'];xx=(j%5)*200;yy=(j//5)*210
  with Image.open(f) as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(190,180)),(xx+5,yy+5))
  dr.text((xx+8,yy+187),f'E{k+j+1:04d}',fill='black')
 sheet.save(A/'CONTACT_SHEETS'/f'SHEET_{k//20+1:02d}.jpg',quality=93)
(A/'REVIEW_PROTOCOL.txt').write_text("""ASSA independent Endek review. Two reviewers independently copy the blank CSV; no access to draft key until adjudication. Use contact sheet ID, consult full original if needed via coordinator. Motif class: flora/fauna/dekoratif/geometris/mixed/uncertain. Describe visible primary and secondary shapes without assuming cultural meaning; closed contour yes/no/uncertain; holes and branching none/few/many/uncertain; layout horizontal/vertical/diagonal/grid/mixed/unspecified, orientation is motif repeat direction (not camera tilt). Repeat regular/irregular/uncertain; symmetry mirror/rotational/none/uncertain; confidence 1-5; ambiguous yes/no; notes with evidence. Review status VERIFIED only after reviewer signs own record; disagreement adjudicated by independent expert, not silently overwritten. Keep original CSVs, report agreement (Cohen kappa for categorical fields) and adjudication. No human labels currently verified. Do not infer physical-design independence from hashes. Development labels remain diagnostic. Keep all private sheets and draft key local.""",encoding='utf-8')
print('ANNOTATION_READY',len(order),flush=True)
# Rotation-equivariant directional field. Periodic centered opposite differences, channel norm.
def field(a):
 d=[]
 for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
  p=torch.roll(a,(dy,dx),(-2,-1));q=torch.roll(a,(-dy,-dx),(-2,-1))
  d.append(((p-q).square().mean(1)+1e-10).sqrt()/4)
 return torch.stack(d,1)
def soft_euler(a):
 # Expected Euler characteristic of union of independently occupied pixel squares:
 # V-E+F. Vertices/edges use probability of union of incident faces, zero outside.
 p=F.pad(a,(1,1,1,1));h,w=a.shape[-2:]
 f=a.sum((-1,-2));eh=(1-(1-p[:,:h+1,1:w+1])*(1-p[:,1:h+2,1:w+1])).sum((-1,-2));ev=(1-(1-p[:,1:h+1,:w+1])*(1-p[:,1:h+1,1:w+2])).sum((-1,-2))
 vtx=(1-(1-p[:,:h+1,:w+1])*(1-p[:,1:h+2,:w+1])*(1-p[:,:h+1,1:w+2])*(1-p[:,1:h+2,1:w+2])).sum((-1,-2))
 return (vtx-eh-ev+f)/(h*w)
def descriptor(x):
 m=[];lay=[];patch=[]
 for scale in (1,2,4):
  a=F.avg_pool2d(x,scale) if scale>1 else x
  d=field(a);g=d[:,:2].square().mean(1).add(1e-10).sqrt()
  n=g/g.mean((-1,-2),keepdim=True).clamp_min(.005)
  # Multiscale contour statistics and expected Euler characteristic across soft thresholds
  m.extend([g.mean((-1,-2))[:,None],g.std((-1,-2),unbiased=False)[:,None]])
  for threshold in (.5,1.,1.5,2.):
   occ=torch.sigmoid((n-threshold)*5)
   m.extend([occ.mean((-1,-2))[:,None],soft_euler(occ)[:,None]])
  # contour turning/coherence proxies from sorted directional magnitudes and spatial covariance
  ori=d.mean((-1,-2));m.append(torch.sort(ori/(ori.sum(1,keepdim=True)+1e-8),dim=1).values)
  for lag in (1,2,4):
   n0=n-n.mean((-1,-2),keepdim=True);ac=torch.stack([(n0*torch.roll(n0,(dy,dx),(-2,-1))).mean((-1,-2))/(n0.square().mean((-1,-2))+1e-8) for dy,dx in ((0,lag),(lag,0),(lag,lag),(lag,-lag))],1)
   m.append(torch.sort(ac,dim=1).values)
  # 16 corresponding patches per scale; rotation-agnostic patch vector; spatial matching
  size=a.shape[-1]//4
  patches=n.reshape(len(a),4,size,4,size).permute(0,1,3,2,4).reshape(-1,size,size)
  fs=[patches.mean((-1,-2)),patches.std((-1,-2),unbiased=False)]
  for t in (.5,1.,1.5):
   o=torch.sigmoid((patches-t)*5);fs.extend([o.mean((-1,-2)),soft_euler(o)])
  patch.append(torch.stack(fs,1).reshape(len(a),16,-1))
  # exact action: orientation swaps H/V and diagonals; pooled edge field rotates.
  lay.append(torch.cat((ori/(ori.sum(1,keepdim=True)+1e-8),F.adaptive_avg_pool2d(g[:,None],(4,4)).flatten(1)),1))
 return torch.cat(m,1),torch.cat(lay,1),torch.cat(patch,2)
def transform(l):
 a=l.reshape(-1,3,20);return torch.cat((a[:,:,[1,0,3,2]],torch.rot90(a[:,:,4:].reshape(-1,3,4,4),1,(-2,-1)).reshape(-1,3,16)),2).reshape(-1,60)
def bat(x):
 with torch.no_grad():q=[descriptor(b) for b in x.split(12)]
 return tuple(torch.cat([z[i] for z in q]) for i in range(3))
def fitnorm(x,axes):return x.mean(axes,keepdim=True),x.std(axes,unbiased=False,keepdim=True).clamp_min(.02)
def ba(pred,truth,n):
 cm=np.zeros((n,n),int)
 for t,p in zip(truth,pred):cm[t,p]+=1
 rec=np.divide(cm.diagonal(),cm.sum(1),out=np.zeros(n,float),where=cm.sum(1)>0)
 return {'BA':float(rec.mean()),'accuracy':float(cm.diagonal().sum()/cm.sum()),'recall':rec.tolist(),'counts':cm.sum(1).tolist(),'confusion':cm.tolist()}
x=load(tr);x=x.permute(0,3,1,2).contiguous();m,L,patch=bat(x)
# Original descriptor on same folds (extract only function, no top-level rerun).
source=ast.parse((R/'10_PUBLICATION/validate_assa_descriptors.py').read_text(encoding='utf-8-sig'));node=next(a for a in source.body if isinstance(a,ast.FunctionDef) and a.name=='desc');ns={'torch':torch,'F':F};exec(compile(ast.Module(body=[node],type_ignores=[]),'baseline','exec'),ns)
with torch.no_grad():old=torch.cat([ns['desc'](b)[0] for b in x.float().split(16)]).double()
# symmetric Chamfer correspondence between patches; bounded class-balanced k-nearest source scores.
def patchdist(a,b):
 ds=((a[:,None,:,None,:]-b[None,:,None,:,:])**2).mean(-1)
 return (ds.min(-1).values.mean(-1)+ds.min(-2).values.mean(-1))/2
def scores(a,b,pa,pb,labels,patch_weight):
 ds=((a[:,None]-b[None])**2).mean(-1)
 if patch_weight:
  ds=ds+patch_weight*torch.cat([patchdist(pa[i:i+4],pb) for i in range(0,len(pa),4)])
 return torch.stack([ds[:,labels==k].topk(3,largest=False).values.mean(1) for k in range(4)],1)
pred={k:np.full(295,-1) for k in ('legacy_centroid','contour_topology','contour_topology_patch')};lp=np.full(295,-1);rp=np.full(295,-1);foldstats=[]
for fi,(a,b) in enumerate(folds):
 mu,sd=fitnorm(m[a],0);aa,bb=(m[a]-mu)/sd,(m[b]-mu)/sd;pu,ps=fitnorm(patch[a],(0,1));pa,pb=(patch[a]-pu)/ps,(patch[b]-pu)/ps
 ou,os=fitnorm(old[a],0);op=(old[a]-ou)/os;ov=(old[b]-ou)/os;proto=torch.stack([op[y[a]==k].mean(0) for k in range(4)])
 pred['legacy_centroid'][b]=((ov[:,None]-proto[None])**2).mean(-1).argmin(1).numpy()
 for name,w in [('contour_topology',0.),('contour_topology_patch',1.)]:pred[name][b]=scores(bb,aa,pb,pa,y[a],w).argmin(1).numpy()
 # rotation-equivariant classifier: augment all 4 rotations and fit train-only centroid;
 # symmetrize logits over C4 for exact label action. class 0<->1 on odd rotations.
 la=L[a][l[a]>=0];ya=l[a][l[a]>=0];rotlabels=np.array([1,0,2]);aug=[];labs=[]
 for k in range(4):aug.append(la);labs.append(ya);la=transform(la);ya=rotlabels[ya]
 aug=torch.cat(aug);labs=np.concatenate(labs);lu,ls=fitnorm(aug,0);p0=torch.stack([((aug-lu)/ls)[labs==k].mean(0) for k in range(3)])
 def lscores(q):
  out=[]
  for k in range(4):
   s= -((((q-lu)/ls)[:,None]-p0[None])**2).mean(-1)
   if k%2:s=s[:,[1,0,2]]
   out.append(s);q=transform(q)
  return torch.stack(out).mean(0)
 lp[b]=lscores(L[b]).argmax(1).numpy();rp[b]=lscores(transform(L[b])).argmax(1).numpy()
 foldstats.append({'fold':fi,'train':len(a),'validation':len(b),'overlap_groups':0,'validation_class_counts':np.bincount(y[b],minlength=4).tolist(),'layout_counts':np.bincount(l[b][l[b]>=0],minlength=3).tolist()});print('FOLD',fi,flush=True)
mm={k:ba(v,y,4) for k,v in pred.items()};lm=ba(lp[l>=0],l[l>=0],3);hv=(l==0)|(l==1);joint=float(np.mean((lp[hv]==l[hv])&(rp[hv]==1-l[hv])))
# all 295 training sources x five channel permutations, plus actual 90-degree transformation.
perms=[]
for p in itertools.permutations(range(3)):
 if p==(0,1,2):continue
 z=bat(x[:,p]);perms.append(max(float((a-b).abs().max()) for a,b in zip((m,L,patch),z)))
mr,lr,pr=bat(torch.rot90(x,1,(-2,-1)));eq=float((lr-transform(L)).abs().max())
# Save feature banks private for reproducibility, not weights.
np.savez_compressed(O/'FEATURE_BANK_PRIVATE.npz',morph=m.numpy(),layout=L.numpy(),patch=patch.numpy(),labels=y,layout_labels=l,groups=groups,source_hashes=np.array([q['source_sha256'] for q in tr]))
# Quantify descriptor gradients at real inputs, with same/different class patch distances.
# Fixed source selection first distinct class pair and one same-class source. No optimizer.
a=x[:4].float().clone().requires_grad_();ma,la,pa=descriptor(a);mb,lb,pb=descriptor(torch.roll(a.detach(),1,-1))
loss=(ma-mb).square().mean()+(la-lb).square().mean()+patchdist(pa,pb).diag().mean()
g=torch.autograd.grad(loss,a)[0];grad={'loss':float(loss.detach()),'image_gradient_norm':float(g.norm()),'finite':bool(torch.isfinite(g).all())}
# Shape-only perturbation: block rearrangement and general channel gain not claimed invariant.
q=x[:37];m0,l0,p0=bat(q);idx=torch.randperm(16,generator=torch.Generator().manual_seed(42));sh=q.reshape(37,3,4,32,4,32).permute(0,2,4,1,3,5).reshape(37,16,3,32,32)[:,idx].reshape(37,4,4,3,32,32).permute(0,3,1,4,2,5).reshape(37,3,128,128)
ms,ls,ps=bat(sh);mg,lg,pg=bat((q*torch.tensor([.7,1.15,.9])[None,:,None,None]).clamp(-1,1))
pert={'shuffle_median_raw_morph_rms':float((m0-ms).square().mean(1).sqrt().median()),'shuffle_median_layout_rms':float((l0-ls).square().mean(1).sqrt().median()),'gain_median_raw_morph_rms':float((m0-mg).square().mean(1).sqrt().median()),'gain_median_layout_rms':float((l0-lg).square().mean(1).sqrt().median())}
new=mm['contour_topology_patch'];gates={'morph_BA':new['BA']>=gate['morph_BA_min'],'flora_recall':new['recall'][0]>=gate['flora_recall_min'],'minimum_class_recall':min(new['recall'])>=gate['minimum_class_recall'],'layout_BA':lm['BA']>=gate['layout_BA_min'],'layout_support':min(lm['counts'])>=gate['layout_min_support'],'joint_rotation':joint>=gate['joint_rotation_min'],'palette_permutation':max(perms)<=gate['permutation_max'],'layout_equivariance':eq<=gate['layout_equivariance_max'],'gradient':grad['finite'] and grad['image_gradient_norm']>gate['gradient_min'],'independent_expert_labels':False}
result={'status':'COMPLETE_CPU_GROUP_CV','morphology':mm,'layout':lm,'joint_rotation_HV':joint,'HV_count':int(hv.sum()),'layout_equivariance_max':eq,'palette_permutation_max':max(perms),'permutation_images':295*5,'feature_dimensions':[m.shape[1],L.shape[1],list(patch.shape[1:])],'perturbations':pert,'gradient':grad,'gates':gates,'folds':foldstats,'source_count':295,'known_groups':295,'development_pixels_used_for_metrics':False,'development_photos_used_only_for_private_expert_sheets':True,'test_accessed':False,'optimizer_steps':0,'architecture_changed':False,'expert_review_rows':332,'expert_verified_rows':0,'limitations':['Source groups from existing lineage catalog; not independent physical designs. CV labels provisional, not expert ground truth. No official development metrics used for tuning this candidate.','Contour statistics and soft Euler of probabilistic occupied pixels are topology proxies, not verified motif segmentation or persistent homology. Chamfer matches local patch descriptors, not explicit geometric correspondence.','Rotation equivariance exact by construction for periodic differences and 90-degree rotations; not arbitrary angles. Arbitrary recoloring not invariant.','Gradient probe on four real images only, not generator or training efficacy; structural diversity objective retained as candidate, not released.','New candidate fixed classifier and distance; no tuning on held-out folds. CV is exploratory and cannot replace final expert review.']}
put(O/'CONTOUR_TOPOLOGY_CV.json',result);print('RESULT',json.dumps(result),flush=True)
