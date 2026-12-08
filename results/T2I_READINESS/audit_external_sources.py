"""External acquisition integrity and source-group screening, never trains or opens official test pixels."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,re,zipfile,io
from PIL import Image,ImageOps
import numpy as np
R=Path(__file__).resolve().parents[1]; D=R/'03_DATASET'; T=D/'00_TABULAR'; X=D/'CONDITIONAL_READINESS'/'EXTERNAL_CANDIDATES'
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,a):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def bits(im):
    a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    return (a[:,1:]>a[:,:-1]).reshape(-1)
def transforms(im):
    return np.stack([bits(im),bits(ImageOps.mirror(im)),bits(ImageOps.flip(im)),bits(im.transpose(Image.Transpose.ROTATE_180)),bits(im.transpose(Image.Transpose.ROTATE_90)),bits(im.transpose(Image.Transpose.ROTATE_270)),bits(im.transpose(Image.Transpose.TRANSPOSE)),bits(im.transpose(Image.Transpose.TRANSVERSE))])
def openim(b):
    with Image.open(io.BytesIO(b)) as im:return ImageOps.exif_transpose(im).convert('RGB')
orig=rows(T/'CAPTION_REVIEW'/'SOURCE_CAPTION_REVIEW.csv');train=[r for r in orig if r['split']=='train']
old=[]
for r in train:
    b=Path(r['image_path']).read_bytes();old.append((sha(b),transforms(openim(b))))
oh=np.stack([x[1] for x in old]);oldsha={x[0] for x in old}|{r['source_sha256'] for r in orig}
fs=sorted(p for p in (X/'WOOFNET_EXTRACTED').rglob('*') if p.is_file())
groups=defaultdict(list);unknown=[]
for f in fs:
    m=re.search(r'(hp[12]|internet)_(.+?)\s*\((\d+)\)$',f.stem,re.I)
    if not m:unknown.append(f.name);continue
    g=':'.join([m[1].lower(),m[2].lower(),m[3]])
    groups[g].append((f,m.start()==0))
assert len(fs)==3600
candidate=[]; imgs=[]; conflicts=[]
for g,items in sorted(groups.items()):
    originals=[p for p,isorig in items if isorig]
    if len(originals)!=1:conflicts.append(g);continue
    f=originals[0];b=f.read_bytes();im=openim(b)
    h=sha(b);q=bits(im); dist=np.count_nonzero(oh!=q,axis=-1).min(axis=1);mn=int(dist.min())
    record=dict(dataset='WoofNET',candidate_id=g,source_path=str(f.relative_to(R)),archive_category=f.parent.name,archive_split=f.parent.parent.name,source_medium=g.split(':')[0],sha256=h,width=im.width,height=im.height,variants=len(items),split_count=len({p.parent.parent.name for p,_ in items}),exact_overlap_known=h in oldsha,min_train_dhash=mn,nearest_train_source_sha256=train[int(dist.argmin())]['source_sha256'],within_external_min_dhash='',within_external_exact_duplicate='',caption_status='MISSING_VERIFIED_CAPTION',rights_status='PENDING',design_lineage='PENDING',eligibility='HOLD')
    candidate.append(record);imgs.append(transforms(im))
# Bali JSON has repeated original-file keys; quarantine conflicting/multiple entries, extract only nominal originals.
meta=json.loads((X/'336 bali motifs.json').read_text(encoding='utf-8-sig')); bg=defaultdict(list)
for r in meta:
    if 'endek' in r['jenis'].lower():bg[Path(r['file_original']).name].append(r)
bali_dir=X/'BALI_ENDEK_ORIGINAL_CANDIDATES';bali_dir.mkdir(exist_ok=True)
bali_missing=[];bali_dup=[]
with zipfile.ZipFile(X/'336 Bali Traditional Textile Motif Image Dataset.zip') as z:
    assert z.testzip() is None
    metadata_entry=[n for n in z.namelist() if n.endswith('/336 bali motifs.json')]
    assert len(metadata_entry)==1 and sha(z.read(metadata_entry[0]))==sha((X/'336 bali motifs.json').read_bytes())
    for n,rr in sorted(bg.items()):
        matches=[v for v in z.namelist() if '/Augmented/' in v and Path(v).name==n]
        if len(matches)!=1:bali_missing.append(n);continue
        if len(rr)>1:bali_dup.append(n)
        b=z.read(matches[0]);f=bali_dir/n
        if f.exists():assert f.read_bytes()==b
        else:f.write_bytes(b)
        im=openim(b);h=sha(b);q=bits(im);dist=np.count_nonzero(oh!=q,axis=-1).min(axis=1)
        candidate.append(dict(dataset='Bali2026',candidate_id=n,source_path=str(f.relative_to(R)),archive_category=';'.join(sorted({c for r in rr for c in r['category']})),archive_split='unassigned',source_medium='documented_metadata',sha256=h,width=im.width,height=im.height,variants=len(rr),split_count=0,exact_overlap_known=h in oldsha,min_train_dhash=int(dist.min()),nearest_train_source_sha256=train[int(dist.argmin())]['source_sha256'],within_external_min_dhash='',within_external_exact_duplicate='',caption_status='METADATA_CONFLICT_OR_DUPLICATE' if len(rr)>1 else 'METADATA_UNVERIFIED',rights_status='PENDING',design_lineage='PENDING',eligibility='HOLD'));imgs.append(transforms(im))
a=np.stack(imgs);hs=Counter(r['sha256'] for r in candidate)
for i,r in enumerate(candidate):
    ds=np.count_nonzero(a!=a[i,0],axis=-1).min(axis=1);ds[i]=65
    r['within_external_min_dhash']=int(ds.min());r['within_external_exact_duplicate']=hs[r['sha256']]>1
save(T/'EXTERNAL_METADATA'/'EXTERNAL_IMAGE_CANDIDATES.csv',candidate)
w=[r for r in candidate if r['dataset']=='WoofNET'];b=[r for r in candidate if r['dataset']=='Bali2026']
report=dict(status='HOLD_PENDING_PROVENANCE_AND_CAPTIONS',woofnet=dict(total_images=len(fs),nominal_source_groups=len(groups),original_candidates=len(w),derivatives=len(fs)-len(w),unknown_names=len(unknown),ambiguous_source_groups=len(conflicts),group_size_distribution=dict(Counter(len(v) for v in groups.values())),groups_spanning_archive_splits=sum(r['split_count']>1 for r in w),source_media=dict(Counter(r['source_medium'] for r in w))),bali=dict(metadata_rows=len(meta),endek_metadata_rows=sum(map(len,bg.values())),unique_endek_file_keys=len(bg),image_candidates=len(b),duplicate_metadata_keys=len(bali_dup),missing_images=len(bali_missing)),screen=dict(total_candidates=len(candidate),train_images_screened=len(train),official_test_pixels_opened=0,exact_overlap_known=sum(r['exact_overlap_known'] for r in candidate),train_dhash_le8=sum(r['min_train_dhash']<=8 for r in candidate),within_external_dhash_le8=sum(r['within_external_min_dhash']<=8 for r in candidate),within_external_exact_duplicate_rows=sum(r['within_external_exact_duplicate'] for r in candidate),limitations='dHash 8 transforms on train images only; exact byte hashes include known source hashes from all split metadata; dHash not proof of design independence, can miss crops and other transformations. Original WoofNET split invalid as independent source split if variants cross it.'),validated_external_sources=0,verified_rgb_caption_pairs=0,optimizer_steps=0)
(X/'EXTERNAL_IMAGE_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
