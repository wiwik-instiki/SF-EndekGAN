"""Fail-closed readiness checker; does not generate approvals or train models."""
from pathlib import Path
import csv,json,hashlib,math
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import label
Q=Path(__file__).resolve().parent
def read(name):
    with (Q/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
train=[r for r in read('TRAIN_ANNOTATION_QUEUE.csv') if r['priority']=='PILOT_48']
dev=read('DEV_ANNOTATION_QUEUE.csv');ext=read('EXTERNAL_ACQUISITION_QUEUE.csv')
assert (len(train),len(dev),len(ext))==(48,16,32)
known={r['source_sha256']:r for r in train+dev}
assert len(known)==64
revdir=Q/'REVIEWS';revdir.mkdir(exist_ok=True)
records=defaultdict(dict);errors=[]
for p in sorted(revdir.glob('SF_ENDEK_REVIEW_*.json')):
    try:
        rows=json.loads(p.read_text(encoding='utf-8-sig'))
        assert isinstance(rows,list) and rows and len({r['reviewer'].strip().casefold() for r in rows})==1
        for r in rows:
            h=r['source_sha256'];who=r['reviewer'].strip().casefold()
            assert h in known and who and r['category']==known[h]['category']
            assert r['split']==('train' if h in {x['source_sha256'] for x in train} else 'development')
            if who in records[h] and records[h][who]!=r:
                errors.append('Conflicting records for same source and reviewer; resolve before release')
            else:records[h][who]=r
    except Exception as e:errors.append(f'{p.name}: invalid export ({type(e).__name__})')
fields=('motif','shape1','shape2','color','background','layout','caption')
def polygon_mask(r):
    points=r['polygon']
    assert len(points)>=3 and len({tuple(x) for x in points})>=3
    assert all(len(x)==2 and all(isinstance(y,(int,float)) and math.isfinite(y) and 0<=y<=1 for y in x) for x in points)
    im=Image.new('1',(512,512));ImageDraw.Draw(im).polygon([(round(x*511),round(y*511)) for x,y in points],fill=1)
    a=np.asarray(im,dtype=bool);assert a.sum()>0
    return a
def topology(a):
    # Filled outer envelope only; evaluate both foreground and background connectivity.
    _,n=label(a,np.ones((3,3)));b,k=label(~a)
    outside=set(np.r_[b[0],b[-1],b[:,0],b[:,-1]])
    return n==1 and not any(i not in outside for i in range(1,k+1))
def eligible(r):
    return r.get('decision')=='APPROVED' and r.get('draft_seen') is False and all(str(r.get(f,'')).strip() for f in fields) and r.get('eligible') in ('ELIGIBLE','INELIGIBLE') and bool(str(r.get('reviewed_at','')).strip())
def compare(h):
    rr=list(records[h].values())
    if len(rr)<2:return 'PENDING_TWO_REVIEWS',None
    if len(rr)!=2 or not all(eligible(r) for r in rr):return 'NEEDS_REVIEW_OR_ADJUDICATION',None
    a,b=rr
    if a['eligible']!=b['eligible']:return 'ELIGIBILITY_DISAGREEMENT',None
    if a['eligible']=='INELIGIBLE':
        return ('RGB_ONLY_REVIEWED' if all(str(r.get('notes','')).strip() for r in rr) else 'NEEDS_EXCLUSION_REASON'),None
    try:
        assert all(str(r.get('instance','')).strip() for r in rr)
        x,y=map(polygon_mask,rr)
        v=float((x&y).sum()/(x|y).sum())
        return ('GEOMETRY_AGREEMENT' if v>=.85 and topology(x) and topology(y) else 'GEOMETRY_ADJUDICATION'),v
    except Exception:return 'INVALID_POLYGON',None
private=[];summary={}
for split,rr in [('train',train),('development',dev)]:
    states=defaultdict(int);metadata=0
    for r in rr:
        h=r['source_sha256'];state,iou=compare(h);states[state]+=1
        # Provenance and explicit final adjudication are separate from automatic polygon agreement.
        meta=all(str(r.get(k,'')).strip() for k in ('fabric_design_group','provenance_evidence','rights_status'))
        metadata+=int(meta)
        private.append(dict(source_sha256=h,split=split,reviewers=len(records[h]),automatic_check=state,polygon_iou=iou,provenance_fields_present=bool(meta)))
    summary[split]=dict(candidates=len(rr),states=dict(states),provenance_fields_complete=metadata)
ext_meta=sum(all(str(r.get(k,'')).strip() for k in ('source_sha256','source_uri','acquisition_date','fabric_design_group','photographer_or_owner','rights_status','independence_evidence','reviewer_1','reviewer_2','verified_caption')) and r.get('reviewer_1','').strip().casefold()!=r.get('reviewer_2','').strip().casefold() for r in ext)
groups=defaultdict(set)
for split,rr in [('train',train),('development',dev),('external',ext)]:
    for r in rr:
        g=r.get('fabric_design_group','').strip().casefold()
        if g:groups[g].add(split)
collisions=sum(len(v)>1 for v in groups.values())
report=dict(status='HOLD',scope='automatic preliminary consistency checker; not expert approval or training authorization',review_exports=len(list(revdir.glob('SF_ENDEK_REVIEW_*.json'))),internal=summary,external=dict(slots=len(ext),metadata_complete=ext_meta,independence_verified_by_this_script=0),cross_split_design_group_collisions=collisions,errors=errors,optimizer_steps=0,manual_release_requirements=['Independent caption and same-instance ROI adjudication; verified rights and physical fabric/design lineage','Normalized 64x64 masks and topology check after rasterization; exclusion accounting','New external source images and independent reviews verified by custodian; resolve or quarantine flagged duplicate pair','Freeze approved data manifest, signed experimental protocol and evaluator access before GPU authorization'])
(Q/'VALIDATION_GATE.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(Q/'VALIDATION_DETAILS_PRIVATE.json').write_text(json.dumps(private,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
