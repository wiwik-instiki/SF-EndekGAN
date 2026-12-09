"""Prepare full-catalog weak-label auxiliary input, without altering main training or evaluation."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,random,heapq,math
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];S=R/'03_DATASET/MAIN_COMBINED_20261209';B=S/'BALANCED_SAMPLING';O=B/'AUXILIARY_FULL_CATALOG';O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def palette(im):
 x=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.int16);a=np.sort(x,axis=-1);mask=(a[:,:,2]-a[:,:,0]>=32)&(a[:,:,2]-a[:,:,1]>=8);top=x.argmax(-1)
 n=np.array([(mask&(top==k)).sum() for k in range(3)]);p=n/n.sum() if n.sum() else np.ones(3)/3
 q=p*100;lo=np.floor(q).astype(int);lo[np.argsort(-(q-lo),kind='stable')[:100-lo.sum()]]+=1
 return lo.tolist(),bool(mask.mean()>=.10 and .5*abs(p-p[[2,0,1]]).sum()>=.2)
source=B/'ALL_CATALOG_GROUPED_AUXILIARY_PRIVATE.json';raw=json.loads(source.read_text(encoding='utf-8'));assert len(raw)==4422
primary=json.loads((S/'PRIMARY_TRAIN_PRIVATE.json').read_text(encoding='utf-8'));pooled=json.loads((S/'POOLED_TRAIN_PRIVATE.json').read_text(encoding='utf-8'));dev=json.loads((S/'DEVELOPMENT_PRIVATE.json').read_text(encoding='utf-8'))
with (R/'03_DATASET/00_TABULAR/CAPTION_REVIEW/SOURCE_CAPTION_REVIEW.csv').open(encoding='utf-8-sig',newline='') as f:original=list(csv.DictReader(f))
sealed={x['source_sha256'] for x in original if x['split'] in ('validation','test')};assert len(sealed)==74
excluded=[x for x in raw if x['source_sha256'] in sealed];rows=[];paired={x['source_sha256']:x for x in pooled}
for x in raw:
 h=x['source_sha256']
 if h in sealed:continue
 p=R/x['image_path'];assert sha(p)==h
 with Image.open(p) as im:
  resolution=[im.width,im.height];target,eligible=palette(im)
 v=paired.get(h)
 q=dict(x,verified_morphology=v['verified_morphology'] if v else 'motif '+x['category'],verified_layout=v['verified_layout'] if v else 'tata letak tidak ditentukan',target_palette_percent=target,palette_edit_eligible=eligible,caption_provenance=v['caption_provenance'] if v else 'WEAK_AI_CLASS_LABEL_ONLY',native_resolution=resolution,scope='PRIMARY_OR_DOCUMENTED_ENDEK' if v else 'AUXILIARY_TEXTURE_ONLY',cloud_training_released=bool(v),independent_design_verified=False)
 rows.append(q)
assert len({x['source_sha256'] for x in rows})==len(rows) and not ({x['source_sha256'] for x in rows}&sealed)
# Deterministic coverage epoch: 2 samples of distinct groups per class; cover every
# retained view once before reusing that view, except unavoidable minority-class padding.
classes=('flora','fauna','dekoratif','geometris');rng=random.Random(42);groups={k:defaultdict(list) for k in classes}
for i,x in enumerate(rows):groups[x['category']][x['sampling_group']].append(i)
steps=max(max(math.ceil(sum(map(len,g.values()))/2),max(map(len,g.values()))) for g in groups.values())
byclass={}
for k,g in groups.items():
 for q in g.values():rng.shuffle(q)
 heap=[(-len(q),key) for key,q in g.items()];heapq.heapify(heap)
 original_groups={key:list(q) for key,q in g.items()};keys=sorted(g);padding_counter=Counter();pairs=[]
 for t in range(steps):
  used=[];pair=[];pending=[]
  for j in range(2):
   if heap:
    neg,key=heapq.heappop(heap);assert key not in used
    pair.append(g[key].pop());used.append(key)
    if g[key]:pending.append((-len(g[key]),key))
   else:
    key=min((key for key in keys if key not in used),key=lambda q:(padding_counter[q],q))
    q=original_groups[key];pair.append(q[padding_counter[key]%len(q)]);padding_counter[key]+=1;used.append(key)
  for v in pending:heapq.heappush(heap,v)
  assert len(set(used))==2;pairs.append(pair)
 assert not heap and all(not q for q in g.values())
 byclass[k]=pairs
batches=[];counts=Counter();covered=set()
for t in range(steps):
 ix=[i for k in classes for i in byclass[k][t]];rng.shuffle(ix)
 assert len(ix)==len(set(ix))==8 and len({rows[i]['sampling_group'] for i in ix})==8
 assert Counter(rows[i]['category'] for i in ix)==dict.fromkeys(classes,2)
 covered.update(ix);counts.update(rows[i]['category'] for i in ix);batches.append(ix)
assert len(covered)==len(rows)
put(O/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json',rows);put(O/'BALANCED_COVERAGE_EPOCH_PRIVATE.json',batches)
s={'status':'AUXILIARY_CATALOG_PREPARED_NOT_RELEASED','source_catalog_sha256':sha(source),'retained_unique_images':len(rows),'exact_sealed_overlap_excluded':len(excluded),'class_counts':dict(Counter(x['category'] for x in rows)),'caption_provenance_counts':dict(Counter(x['caption_provenance'] for x in rows)),'weak_caption_rows':sum(x['caption_provenance']=='WEAK_AI_CLASS_LABEL_ONLY' for x in rows),'native_resolution_40x40':sum(x['native_resolution']==[40,40] for x in rows),'known_primary_and_documented_endek_rows':sum(x['cloud_training_released'] for x in rows),'coverage_epoch_batches':steps,'coverage_epoch_draws':steps*8,'coverage_unique_views':len(covered),'coverage_sampling_groups':len({x['sampling_group'] for x in rows}),'per_class_draws':dict(counts),'palette_edit_eligible':sum(x['palette_edit_eligible'] for x in rows),'manifest_sha256':sha(O/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json'),'schedule_sha256':sha(O/'BALANCED_COVERAGE_EPOCH_PRIVATE.json'),'optimizer_steps':0,'limitations':['All retained views assigned to the existing four classes and numeric palette targets calculated from pixels. Weak class-only captions are not expert or instance descriptions.','No validation/test pixels decoded in this preparation. Exact sealed hash check is not proof of no near duplicates.','Full coverage epoch deliberately repeats minority classes and includes augmentation siblings across batches; does not imply independent source count.','WoofNET third-party origin, non-Endek textile type, 40px data and domain shift remain unresolved. Full catalog not uploaded or trained. Use only as a separately documented auxiliary experiment, not evidence of Endek fidelity.','Existing 295/300 GPU comparison untouched; do not queue another job.']}
put(O/'FULL_CATALOG_PREPARATION_SUMMARY.json',s);print(json.dumps(s,indent=2,ensure_ascii=False))
