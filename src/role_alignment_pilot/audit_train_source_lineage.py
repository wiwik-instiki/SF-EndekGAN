"""Training-only lineage screening, CPU, no official split mutation."""
from pathlib import Path
import json,hashlib,csv,itertools,collections,math
import numpy as np
import cv2
from scipy.fft import dctn
from skimage.metrics import structural_similarity
from sklearn.model_selection import StratifiedGroupKFold
from PIL import Image,ImageDraw,ImageOps
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'ASSA_CONTOUR_TOPOLOGY_20261210';Z=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';O=P/'SOURCE_LINEAGE_AUDIT_20261210';O.mkdir(exist_ok=True)
cv2.setNumThreads(2);cv2.setRNGSeed(42)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta=R/'03_DATASET/MAIN_COMBINED_20261209';tr=read(meta/'PRIMARY_TRAIN_PRIVATE.json');ids=[q['source_sha256'] for q in tr];N=len(tr);assert N==295 and len(set(ids))==N
parent=read(S/'CONTOUR_TOPOLOGY_DECISION.json');assert sha(S/'GROUP_SPLIT_PRIVATE.json')==parent['private_fold_manifest_sha256']
# Only read training images. Hash official manifest files as bytes, not test pixels.
protected={p.name:sha(p) for p in meta.glob('*.json') if p.name.endswith('PRIVATE.json')}
folds=read(S/'GROUP_SPLIT_PRIVATE.json')
aux=read(Z/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json');gm={q['source_sha256']:q['sampling_group'] for q in aux};assert len({gm[h] for h in ids})==295
policy={'scope':'295 primary training photographs only; all unordered pairs coarse screen. No development/test image access.','hash':'63-bit DCT pHash excluding DC, minimum Hamming over all 16 orientation pairs','screen':'all pairs low-resolution grayscale centered correlation max over all 16 orientation pairs; shortlist union Hamming <=10 or corr >=0.90 or top 3 neighbors per metric per source','fine':'maximum over C4 of geometric mean of max(0,SSIM) at 128,64,32 (multiscale SSIM aggregate, NOT canonical MS-SSIM); SIFT rotation-invariant local patches, reciprocal Lowe ratio 0.75, affine partial RANSAC, spatial inlier coverage','candidate':'aligned strong: hamming <=10 and multiscale >=0.72 OR correlation >=0.90 and multiscale >=0.72; geometric strong: >=12 reciprocal affine inliers, fraction >=0.60 and min convex hull area fraction >=0.10; review borderline if multiscale >=0.60 and hamming <=14, or >=8 inliers, fraction >=0.5 and coverage >=0.06','clustering':'connected components on strong edges ONLY, all borderline edges retained for review; transitive merge not verified. No official change.','limits':'Heuristic screening, not calibrated identity classifier. Grayscale, resampling, repeated motifs, perspective, crop and illumination can cause misses/false matches. Candidate same design not evidence same physical textile.','protected_manifest_sha256':protected}
put(O/'LINEAGE_PROTOCOL.json',policy)
def load(q):
 p=R/q['image_path'];assert sha(p)==q['source_sha256']
 with Image.open(p) as im:
  im=ImageOps.exif_transpose(im).convert('RGB')
  return np.asarray(ImageOps.contain(im,(384,384)),dtype=np.uint8)
rgb=[load(q) for q in tr];gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb]
def ph(a):
 x=dctn(cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA).astype(float),norm='ortho')[:8,:8].ravel()[1:]
 return x>np.median(x)
def low(a):
 x=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA).astype(float).ravel();x-=x.mean();return x/max(np.linalg.norm(x),1e-12)
hs=np.array([[ph(np.rot90(a,k)) for k in range(4)] for a in gray])
ls=np.array([[low(np.rot90(a,k)) for k in range(4)] for a in gray])
h=np.minimum.reduce([np.min(np.count_nonzero(hs[:,k,None,None,:]!=hs[None,:,:,:],axis=-1),axis=-1) for k in range(4)])
co=np.maximum.reduce([np.max(np.einsum('id,jkd->ijk',ls[:,k],ls),axis=-1) for k in range(4)])
# Both metrics are symmetric over full C4, verify.
assert np.array_equal(h,h.T) and np.max(np.abs(co-co.T))<1e-10
short=set()
for i in range(N):
 for j in range(i+1,N):
  if h[i,j]<=10 or co[i,j]>=.90:short.add((i,j))
 for v in (h[i].astype(float),-co[i].copy()):
  v[i]=np.inf
  for j in np.argsort(v,kind='stable')[:3]:short.add(tuple(sorted((i,int(j)))))
put(O/'SCREEN_COUNTS.json',{'sources':N,'all_pairs':N*(N-1)//2,'shortlist':len(short),'hash_threshold_pairs':int(np.triu(h<=10,1).sum()),'corr_threshold_pairs':int(np.triu(co>=.90,1).sum())})
print('SCREEN',N,len(short),flush=True)
sift=cv2.SIFT_create(nfeatures=400);bf=cv2.BFMatcher(cv2.NORM_L2)
def local(a):
 k,d=sift.detectAndCompute(a,None)
 return np.array([v.pt for v in k],np.float32),d,a.shape
features=[local(a) for a in gray]
small=[cv2.resize(a,(128,128),interpolation=cv2.INTER_AREA) for a in gray]
def multi(a,b):
 vals=[]
 for k in range(4):
  rr=np.rot90(b,k)
  ss=[float(structural_similarity(cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA),cv2.resize(rr,(n,n),interpolation=cv2.INTER_AREA),data_range=255)) for n in (128,64,32)]
  vals.append((float(np.prod(np.maximum(ss,0))**(1/3)),k,ss))
 return max(vals,key=lambda z:z[0])
def geom(f,g):
 x,a,sh=f;y,b,sw=g
 if a is None or b is None or min(len(a),len(b))<2:return 0,0,0.,0.
 def rat(a,b):
  return {m.queryIdx:m.trainIdx for v in bf.knnMatch(a,b,k=2) if len(v)==2 for m,n in [v] if m.distance<.75*n.distance}
 ab=rat(a,b);ba=rat(b,a);ij=[(i,j) for i,j in ab.items() if ba.get(j)==i]
 if len(ij)<4:return len(ij),0,0.,0.
 xx=np.array([x[i] for i,j in ij]);yy=np.array([y[j] for i,j in ij]);cv2.setRNGSeed(42)
 mat,mask=cv2.estimateAffinePartial2D(xx,yy,method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=1000,confidence=.99)
 if mat is None:return len(ij),0,0.,0.
 ok=mask.ravel().astype(bool);n=int(ok.sum())
 cov=min(cv2.contourArea(cv2.convexHull(xx[ok]))/(sh[0]*sh[1]),cv2.contourArea(cv2.convexHull(yy[ok]))/(sw[0]*sw[1])) if n>=3 else 0.
 return len(ij),n,n/len(ij),float(cov)
def tier(h,c,s,n,f,v):
 align=(h<=10 or c>=.90) and s>=.72;g=n>=12 and f>=.6 and v>=.10
 return 'STRONG' if align or g else 'BORDERLINE' if (s>=.60 and h<=14) or (n>=8 and f>=.5 and v>=.06) else 'NOT_FLAGGED'
# Known transformation sanity on 12 fixed sources (3/class), independent of thresholds.
sanity=[]
for cat in ('flora','fauna','dekoratif','geometris'):
 for i in [j for j,q in enumerate(tr) if q['category']==cat][:3]:
  a=gray[i];b=np.ascontiguousarray(np.rot90(a));hh=min(int(np.count_nonzero(ph(a)!=ph(np.rot90(b,k)))) for k in range(4));s,k,_=multi(small[i],cv2.resize(b,(128,128),interpolation=cv2.INTER_AREA))
  g,n,f,v=geom(features[i],local(b));sanity.append({'rotation_hash':hh,'rotation_multiscale':s,'inliers':n,'coverage':v})
assert all(q['rotation_hash']==0 and q['rotation_multiscale']>.99999 for q in sanity)
put(O/'SYNTHETIC_ROTATION_SANITY.json',{'cases':sanity,'scope':'Exact 90 degree rotation positives only; not validation on distinct real fabric identity.'})
results=[]
for z,(i,j) in enumerate(sorted(short)):
 s,k,ss=multi(small[i],small[j]);g,n,f,v=geom(features[i],features[j]);t=tier(int(h[i,j]),float(co[i,j]),s,n,f,v)
 results.append({'i':i,'j':j,'hash_hamming':int(h[i,j]),'correlation':float(co[i,j]),'multiscale_ssim_aggregate':s,'rotation_quarterturn':k,'ssim_by_scale':ss,'reciprocal_matches':g,'affine_inliers':n,'inlier_fraction':f,'inlier_hull_min_fraction':v,'tier':t})
 if (z+1)%250==0:print('FINE',z+1,len(short),flush=True)
put(O/'PAIR_SCORES_PRIVATE.json',results)
np.savez_compressed(O/'COARSE_PAIR_MATRICES_PRIVATE.npz',source_hashes=np.array(ids),hamming=h,correlation=co)
flag=[q for q in results if q['tier']!='NOT_FLAGGED'];strong=[q for q in flag if q['tier']=='STRONG']
root=list(range(N))
def find(i):
 while root[i]!=i:root[i]=root[root[i]];i=root[i]
 return i
for q in strong:
 a,b=find(q['i']),find(q['j']);root[max(a,b)]=min(a,b)
groups=np.array([find(i) for i in range(N)]);clusters=collections.defaultdict(list)
for i,g in enumerate(groups):clusters[int(g)].append(i)
non=[v for v in clusters.values() if len(v)>1]
# Actual old fold assignments and candidate cross-fold links (not official leakage claim).
oldfold={idx:fi for fi,f in enumerate(folds) for idx in f['validation']}
assert len(oldfold)==N
cross=sum(oldfold[ids[q['i']]]!=oldfold[ids[q['j']]] for q in strong)
y=np.array([q['category'] for q in tr])
proposed=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(N),y,groups))
assert all(not set(groups[a])&set(groups[b]) for a,b in proposed)
put(O/'PROVISIONAL_DESIGN_GROUP_SPLIT_PRIVATE.json',{'status':'PROVISIONAL_NOT_ADOPTED','strong_clusters':[{'group':str(g),'members':[ids[i] for i in v]} for g,v in clusters.items()],'folds':[{'fold':fi,'train':[ids[i] for i in a],'validation':[ids[i] for i in b]} for fi,(a,b) in enumerate(proposed)],'limitation':'Strong-screen edges only. Rebuild after expert decisions; rejected or borderline edges may change grouping. No official split overwritten.'})
A=O/'EXPERT_PAIR_REVIEW_PRIVATE';A.mkdir(exist_ok=True);(A/'PAIR_SHEETS').mkdir(exist_ok=True)
flag.sort(key=lambda q:(q['tier']!='STRONG',-q['multiscale_ssim_aggregate'],-q['affine_inliers'],q['i'],q['j']))
with (A/'PAIR_REVIEW_TEMPLATE.csv').open('w',newline='',encoding='utf-8-sig') as f,(A/'PAIR_KEY_PRIVATE.csv').open('w',newline='',encoding='utf-8-sig') as g:
 w=csv.writer(f);dw=csv.writer(g);w.writerow(['pair_id','reviewer_id','decision','confidence_1_5','evidence','review_status']);dw.writerow(['pair_id','source_a_sha256','source_b_sha256','source_a_path','source_b_path','screen_tier'])
 for n,q in enumerate(flag,1):
  k=f'L{n:04d}';i,j=q['i'],q['j'];w.writerow([k,'','','','','PENDING']);dw.writerow([k,ids[i],ids[j],tr[i]['image_path'],tr[j]['image_path'],q['tier']])
  im=Image.new('RGB',(800,420),'white');dr=ImageDraw.Draw(im);dr.text((8,8),k+' | A and B (original orientation)',fill='black')
  for a,p in [(rgb[i],(8,30)),(rgb[j],(408,30))]:im.paste(ImageOps.contain(Image.fromarray(a),(384,370)),p)
  im.save(A/'PAIR_SHEETS'/f'{k}.jpg',quality=92)
(A/'REVIEW_PROTOCOL.txt').write_text('Review independently without score/tier key. Decisions: SAME_PHYSICAL_TEXTILE, SAME_DESIGN_DIFFERENT_OR_UNKNOWN_TEXTILE, RELATED_MOTIF_NOT_SAME_DESIGN, DIFFERENT_DESIGN, UNCERTAIN. Record visible evidence (repeat unit, distinctive irregularity, alignment, weaving defects) and confidence; physical identity requires corroborating provenance. Two reviewers independently, disagreements adjudicated; do not accept cluster transitivity automatically. Use source key privately for full-resolution images. Do not change official split until approved.',encoding='utf-8')
assert all(sha(meta/n)==v for n,v in protected.items())
summary={'status':'COMPLETE_CPU_TRAIN_LINEAGE_SCREEN','sources':N,'all_pairs':N*(N-1)//2,'shortlist':len(short),'strong_edges':len(strong),'borderline_edges':len(flag)-len(strong),'candidate_pairs':len(flag),'provisional_groups':len(clusters),'nontrivial_clusters':len(non),'sources_in_nontrivial_clusters':sum(map(len,non)),'cluster_sizes':dict(collections.Counter(str(len(v)) for v in non)),'cross_class_strong_edges':sum(tr[q['i']]['category']!=tr[q['j']]['category'] for q in strong),'strong_edges_cross_old_cv_folds':cross,'candidate_review_rows':len(flag),'expert_verified_pairs':0,'proposed_fold_group_overlap':0,'proposed_fold_sizes':[{'train':len(a),'validation':len(b),'validation_classes':dict(collections.Counter(y[b].tolist()))} for a,b in proposed],'rotation_sanity':len(sanity),'official_split_unchanged':True,'development_pixels_accessed':False,'test_accessed':False,'gpu_used':False,'optimizer_steps':0,'architecture_changed':False,'limitations':policy['limits']+' No fine matching for non-shortlisted pairs, no measured real-world recall, no expert-verified identity. Development/train or test/train overlap not evaluated.','decision':'HOLD S0-S3 GPU; retain ABSE and structural diversity candidate. Adjudicate pair flags and verify lineage before approving new design-group split.'}
put(O/'LINEAGE_SUMMARY.json',summary);print('RESULT',json.dumps(summary),flush=True)
