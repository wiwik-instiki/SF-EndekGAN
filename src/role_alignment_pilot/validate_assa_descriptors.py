"""ASSA descriptor feasibility, fixed train-only calibration, frozen CPU checkpoints.
No learned weights, no optimizer, no official test. Development labels are provisional."""
from pathlib import Path
import json,hashlib,sys,itertools,collections,math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';Z=P/'ABSE_FACTORIAL_PILOT_20261210';T=P/'KAGGLE_ABSE_FACTORIAL_OUTPUT/abse_factorial';O=P/'ASSA_DESCRIPTOR_PREFLIGHT_20261210';O.mkdir(exist_ok=True)
sys.path[:0]=[str(Z),str(S)]
from run_abse_factorial import inputs,texts,mask,ClassAwareSampler,prepare
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,make_vocab,g_objective
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def v(x):return float(x.detach())
# Fixed, heuristic diagnostic gates before opening development pixels. No tuning after result.
gate={'permutation_max_abs':1e-5,'morphology_balanced_accuracy_min':.45,'layout_balanced_accuracy_min':.60,'layout_min_dev_per_class':3,'rotation_correct_fraction_min':.70,'layout_shuffle_median_ratio_min':10.,'gradient_min':1e-9,'provenance_required':'Human/expert-verified morphology and layout labels for independent semantic claim and GPU release','scope':'Engineering feasibility thresholds, not literature standards or statistical significance. No test access.'}
put(O/'PREFLIGHT_GATES.json',gate)
# Smooth invariant gradient magnitude and directional responses on RGB vector differences.
# x in [-1,1], distances divided by 2; no trainable layers.
def desc(x):
 ms=[];ls=[]
 for scale in (1,2,4):
  a=F.avg_pool2d(x,scale) if scale>1 else x
  # four directions, shared valid support, Euclidean RGB magnitude
  o=a[:,:,:-1,:-1];d=torch.stack([((o-b).square().mean(1)+1e-8).sqrt()/2 for b in (a[:,:,:-1,1:],a[:,:,1:,:-1],a[:,:,1:,1:],a[:,:,:-1,1:])],1)
  # replace fourth with anti-diagonal
  anti=((a[:,:,1:,:-1]-a[:,:,:-1,1:]).square().mean(1)+1e-8).sqrt()/2
  d=torch.cat((d[:,:3],anti[:,None]),1)
  g=d[:,:2].square().mean(1,keepdim=True).sqrt()
  # spatially pooled edge statistics, no absolute position for morphology
  m=[g.mean((2,3)),g.std((2,3),unbiased=False)]
  for k in (.02,.05,.1,.2):
   m.append(torch.sigmoid((g-k)*40).mean((2,3)))
  for k in (2,4,8):
   p=F.avg_pool2d(g,k,stride=k);m.extend([p.std((2,3),unbiased=False),p.square().mean((2,3)).sqrt()])
  # orientation-invariant autocorrelation at axis/diagonal offsets, grouped by length
  for lag in (1,2,4,8):
   q=g-g.mean((2,3),keepdim=True);var=q.square().mean((2,3)).clamp_min(1e-8)
   ac=[(q[:,:,:,lag:]*q[:,:,:,:-lag]).mean((2,3))/var,(q[:,:,lag:,:]*q[:,:,:-lag,:]).mean((2,3))/var,(q[:,:,lag:,lag:]*q[:,:,:-lag,:-lag]).mean((2,3))/var,(q[:,:,lag:,:-lag]*q[:,:,:-lag,lag:]).mean((2,3))/var]
   ac=torch.cat(ac,1);m.extend([ac[:,:2].mean(1,keepdim=True),ac[:,2:].mean(1,keepdim=True),ac.std(1,keepdim=True,unbiased=False)])
   ls.append(ac)
  ms.extend(m)
  orient=d.mean((2,3));ls.extend([orient/orient.sum(1,keepdim=True).clamp_min(1e-8),F.adaptive_avg_pool2d(g,(4,4)).flatten(1),g.mean(2).std(2,unbiased=False),g.mean(3).std(2,unbiased=False)])
 return torch.cat(ms,1),torch.cat(ls,1)
def load(rows):
 out=[]
 for r in rows:
  f=R/r['image_path'];assert sha(f)==r['source_sha256']
  with Image.open(f) as im:out.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32))
 return torch.tensor(np.stack(out)).permute(0,3,1,2)/127.5-1
def bat(x):
 with torch.no_grad():
  a=[desc(b) for b in x.split(16)]
 return tuple(torch.cat([v[i] for v in a]) for i in range(2))
def layout(s):
 found=[k for k,t in enumerate(('horizontal','vertikal','diagonal')) if t in s.lower()]
 return found[0] if len(found)==1 else -1
def dist(a,b):return (a-b).square().mean(-1).add(1e-12).sqrt()
def logits(f,proto):return -((f[:,None]-proto[None])**2).mean(-1)
def metrics(pred,y,n):
 cm=np.zeros((n,n),int)
 for a,b in zip(y,pred):cm[int(a),int(b)]+=1
 rec=np.divide(cm.diagonal(),cm.sum(1),out=np.zeros(n,float),where=cm.sum(1)>0)
 return {'balanced_accuracy':float(rec.mean()),'accuracy':float(cm.diagonal().sum()/cm.sum()),'counts':cm.sum(1).tolist(),'recall':rec.tolist(),'confusion':cm.tolist()}
def classification(f,y,fd,yd,n):
 proto=torch.stack([f[y==i].mean(0) for i in range(n)])
 pred=logits(fd,proto).argmax(1).numpy();truth=yd.numpy();mt=metrics(pred,truth,n)
 rng=np.random.default_rng(42);null=[metrics(pred,rng.permutation(truth),n)['balanced_accuracy'] for _ in range(1999)]
 mt['permutation_p_exploratory']=(1+sum(s>=mt['balanced_accuracy']-1e-12 for s in null))/2000
 return proto,mt
meta=R/'03_DATASET/MAIN_COMBINED_20261209';parent=read(S/'AUXILIARY_COMPARISON_CONTRACT.json');assert sha(S/'DEVELOPMENT_PRIVATE.json')==parent['manifest_sha256']['DEVELOPMENT_PRIVATE.json']
tr=read(meta/'PRIMARY_TRAIN_PRIVATE.json');dev=read(S/'DEVELOPMENT_PRIVATE.json');pooled=read(S/'POOLED_TRAIN_PRIVATE.json')
assert len(tr)==295 and len(dev)==37 and len(set(r['source_sha256'] for r in tr))==295
assert set(r['source_sha256'] for r in tr)<=set(r['source_sha256'] for r in pooled) and not set(r['source_sha256'] for r in tr)&set(r['source_sha256'] for r in dev)
cats=('flora','fauna','dekoratif','geometris')
ym=torch.tensor([cats.index(r['category']) for r in tr]);ydm=torch.tensor([cats.index(r['category']) for r in dev]);yl=torch.tensor([layout(r['verified_layout']) for r in tr]);ydl=torch.tensor([layout(r['verified_layout']) for r in dev])
x=load(tr);d=load(dev);f=bat(x);fd=bat(d)
# train-only standardization with floor; avoids magnifying nearly constant coordinates
mu=[a.mean(0) for a in f];std=[a.std(0,unbiased=False).clamp_min(.01) for a in f]
def norm(a):return tuple((b-m)/s for b,m,s in zip(a,mu,std))
fm,fl=norm(f);dm,dl=norm(fd)
pm,mm=classification(fm,ym,dm,ydm,4);pl,lm=classification(fl[yl>=0],yl[yl>=0],dl[ydl>=0],ydl[ydl>=0],3)
# Palette invariance on all 332 original photos, all five nonidentity permutations.
allx=torch.cat((x,d));original=norm(bat(allx));perms=[]
for p in itertools.permutations(range(3)):
 if p==(0,1,2):continue
 other=norm(bat(allx[:,p]));perms.append({'perm':p,'max_abs':[v((a-b).abs().max()) for a,b in zip(original,other)]})
# General recoloring is NOT guaranteed: channel gain and offset stress, clipping included.
stress=norm(bat((d*torch.tensor([.7,1.15,.9])[None,:,None,None]+torch.tensor([.1,-.1,.05])[None,:,None,None]).clamp(-1,1)))
# spatial shuffle 4x4 blocks, preserves pixels; rotation changes H/V orientation.
rng=torch.Generator().manual_seed(42);idx=torch.randperm(16,generator=rng)
sh=d.reshape(37,3,4,32,4,32).permute(0,2,4,1,3,5).reshape(37,16,3,32,32)[:,idx].reshape(37,4,4,3,32,32).permute(0,3,1,4,2,5).reshape(37,3,128,128)
shm,shl=norm(bat(sh));rm,rl=norm(bat(torch.rot90(d,1,(-2,-1))))
hv=(ydl==0)|(ydl==1);rot_pred=logits(rl[hv],pl).argmax(1);orig_pred=logits(dl[hv],pl).argmax(1)
rot={'n':int(hv.sum()),'original_correct':v((orig_pred==ydl[hv]).float().mean()),'rotated_expected_correct':v((rot_pred==1-ydl[hv]).float().mean()),'flip_both_correct':v(((orig_pred==ydl[hv])&(rot_pred==1-ydl[hv])).float().mean())}
pert={'permutations':perms,'max_permutation_error':max(max(q['max_abs']) for q in perms),'channel_gain_offset_median_distance':[v(dist(a,b).median()) for a,b in zip((dm,dl),stress)],'block_shuffle_median_distance':[v(dist(a,b).median()) for a,b in zip((dm,dl),(shm,shl))],'rotation_median_distance':[v(dist(a,b).median()) for a,b in zip((dm,dl),(rm,rl))],'rotation':rot}
# Structural diversity calibration: pair different train sources within same class AND coarse layout.
pairs=[(i,j) for i,j in itertools.combinations(range(len(tr)),2) if ym[i]==ym[j] and yl[i]>=0 and yl[i]==yl[j]]
cal=torch.tensor(pairs);ds=(dist(fm[cal[:,0]],fm[cal[:,1]])+dist(fl[cal[:,0]],fl[cal[:,1]]))/2
q25,q75=torch.quantile(ds,torch.tensor([.25,.75])).tolist()
calib={'pairs':len(pairs),'q25':q25,'q75':q75,'median':v(ds.median()),'scope':'Train source pairs with same provisional class and coarse orientation; not identical text or independent physical design. Bounded descriptor distances only.'}
put(O/'REAL_DESCRIPTOR_VALIDATION.json',{'morphology':mm,'layout':lm,'perturbations':pert,'calibration':calib,'train_layout_counts':dict(collections.Counter(map(str,yl.tolist()))),'dev_layout_counts':dict(collections.Counter(map(str,ydl.tolist()))),'dimensions':[fm.shape[1],fl.shape[1]],'train':295,'development':37,'caption_provenance':dict(collections.Counter(r['caption_provenance'] for r in dev)),'source_hash_overlap':0})
print('REAL',json.dumps({'morph':mm,'layout':lm,'perturb':pert,'calib':calib}),flush=True)
# Fixed prototype contrastive objective: class positives, other prototypes negatives; no unverified same-class negatives.
# Frozen descriptors; alignment term is CE, not true fine-grained motif matching.
def ce(f,proto,y):
 return F.cross_entropy(logits(f,proto),y)
def margin(f,proto,y):
 s=logits(f,proto);target=s.gather(1,y[:,None]).squeeze(1);other=s.masked_fill(F.one_hot(y,len(proto)).bool(),-torch.inf).max(1).values
 return v((target-other).mean())
syn={}
for name,proto in [('morph',pm),('layout',pl)]:
 y=torch.arange(len(proto));syn[name]={'correct':v(ce(proto,proto,y)),'swapped':v(ce(proto,proto,y.roll(1))),'correct_margin':margin(proto,proto,y),'swapped_margin':margin(proto,proto,y.roll(1))}
# Frozen T3 milestones; two independent z for same prompts. Role-label targets derived from first fixed
# class-balanced batch of original training rows with unambiguous layout if available.
data=prepare(R,S);rows,dev2,xt,p,elig,ids,bids,roles,*_=data
sampler=ClassAwareSampler(rows,seed=42);ix=sampler.next();n=len(rows);cat=[rows[i]['category'] for i in ix]
myl=torch.tensor([cats.index(k) for k in cat]);lyl=torch.tensor([layout(rows[i]['verified_layout']) for i in ix]);ok=lyl>=0;assert ok.any()
pair=ix+[i+n for i in ix];allowed=mask(cat,p[ix],elig[ix],True)
z1=torch.randn(8,100,generator=torch.Generator().manual_seed(42));z2=torch.randn(8,100,generator=torch.Generator().manual_seed(123))
records=[]
for step in (100,200,300):
 file=T/'T3'/f'checkpoint_{step:03d}.pt';h=sha(file);assert h==read(T/'T3/RUN_LOG.json')['checkpoints'][file.name]
 ck=torch.load(file,map_location='cpu',weights_only=False);E=RoleSemanticStudent(584).eval();G=Generator().eval();D=Discriminator().eval()
 for model,k in [(E,'E'),(G,'G'),(D,'D')]:model.load_state_dict(ck[k]);model.requires_grad_(False)
 c=E(bids[pair],roles[pair],True).detach().requires_grad_();z=torch.cat((z1,z1)).requires_grad_();im=G(z,c);alt=G(z2,c[:8])
 m,l=norm(desc(im));m2,l2=norm(desc(alt));labels=myl.repeat(2);lay=lyl.repeat(2);valid=lay>=0
 lmorph=ce(m,pm,labels);llayout=ce(l[valid],pl,lay[valid])
 distances=(dist(m[:8],m2)+dist(l[:8],l2))/2
 ldiv=(F.relu(q25-distances)+F.relu(distances-q75)).mean()
 base,parts=g_objective(D,im,c,allowed,p[ix].float()/100,elig[ix],'D')
 vals={};vec={}
 for k,loss in [('base',base),('morph',lmorph),('layout',llayout),('diversity',ldiv),('palette_ranking',parts['E2']),('equivariance',parts['E1'])]:
  gc,gz,gi=torch.autograd.grad(loss,(c,z,im),retain_graph=True,allow_unused=True)
  assert all(g is not None and torch.isfinite(g).all() for g in (gc,gz,gi))
  vec[k]=gc.flatten();vals[k]={'loss':v(loss),'condition_grad_l2':v(gc.norm()),'noise_grad_l2':v(gz.norm()),'image_grad_l2':v(gi.norm())}
 rec={'step':step,'sha256':h,'loss_gradients':vals,'condition_gradient_cosine_to_base':{k:v(F.cosine_similarity(g,vec['base'],dim=0,eps=1e-12)) for k,g in vec.items() if k!='base'},'generated_structural_diversity_mean':v(distances.mean()),'generated_structural_diversity_below_q25':int((distances<q25).sum()),'morphology_prototype_margin':margin(m,pm,labels),'layout_prototype_margin':margin(l[valid],pl,lay[valid]),'layout_eligible_count':int(ok.sum())}
 records.append(rec);print('GRAD',json.dumps(rec),flush=True)
 del E,G,D,ck,c,z,im,alt,m,l,m2,l2,base,parts,lmorph,llayout,ldiv,vec
gates={'channel_permutation':pert['max_permutation_error']<=gate['permutation_max_abs'],'morphology_discrimination':mm['balanced_accuracy']>=gate['morphology_balanced_accuracy_min'],'layout_discrimination':lm['balanced_accuracy']>=gate['layout_balanced_accuracy_min'],'layout_support':min(lm['counts'])>=gate['layout_min_dev_per_class'],'rotation_consistency':rot['flip_both_correct']>=gate['rotation_correct_fraction_min'],'shuffle_sensitivity':pert['block_shuffle_median_distance'][1]>=10*max(pert['max_permutation_error'],1e-8),'finite_nonzero_gradient':all(r['loss_gradients'][k]['condition_grad_l2']>gate['gradient_min'] for r in records for k in ('morph','layout','diversity')),'expert_label_validation':False}
summary={'status':'COMPLETE_CPU_DESCRIPTOR_PREFLIGHT','gates':gates,'all_pass':all(gates.values()),'synthetic_prototype_checks':syn,'gradient_probes':records,'optimizer_steps':0,'architecture_changed':False,'test_accessed':False,'decision':'HOLD GPU factorial; evaluate and repair failed descriptor/label checks before release. No new training.','limitations':['Morphology proxy is class-level nearest centroid using texture statistics, not individual motif shape. Layout labels reduced to coarse orientation from provisional captions.','Exact channel permutation invariance does not imply arbitrary recoloring invariance; spatial shuffle adds boundary artifacts.','Gradient probes are one batch, eval mode; no causal or training benefit claim. Diversity band uses distinct sources with possibly different prompts; not a final target.','Development set reused, no independent human validation or physical-design lineage confirmation.']}
put(O/'ASSA_PREFLIGHT_SUMMARY.json',summary);print('COMPLETE',json.dumps(gates),flush=True)
