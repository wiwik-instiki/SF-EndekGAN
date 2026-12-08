"""Technical integrity and synthetic evaluator controls; no generation, fitting or official test pixels."""
from pathlib import Path
import csv,json,hashlib
from collections import Counter
import numpy as np
from PIL import Image
from independent_rgb_evaluator import hard,score,semantic
P=Path(__file__).resolve().parent;R=P.parent;D=R/'03_DATASET';T=D/'00_TABULAR';Q=D/'CONDITIONAL_READINESS'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source={r['source_sha256']:r for r in read(T/'CAPTION_REVIEW'/'SOURCE_CAPTION_REVIEW.csv')}
train=[r for r in read(T/'ANNOTATION_QUEUES'/'TRAIN_ANNOTATION_QUEUE.csv') if r['priority']=='PILOT_48']
dev=read(T/'ANNOTATION_QUEUES'/'DEV_ANNOTATION_QUEUE.csv')
assert len(train)==48 and len(dev)==16 and len({r['source_sha256'] for r in train+dev})==64
flags=read(T/'DATA_AUDIT'/'CROSS_SPLIT_TRANSFORM_SCREEN.csv');flagged={r[k] for r in flags if r['flag'].lower()=='true' for k in ('sha_a','sha_b')}
summary={}
for name,rows,split in [('train',train,'train'),('development',dev,'validation')]:
    assert all(source[r['source_sha256']]['split']==split for r in rows)
    assert not ({r['source_sha256'] for r in rows}&flagged)
    stats=[]
    for r in rows:
        src=source[r['source_sha256']];p=D/'PRIMARY_ENDEK_IMAGES'/src['source_filename']
        assert sha(p)==r['source_sha256']
        with Image.open(p) as f:
            f.load();size=f.size;mode=f.mode
            x=np.asarray(f.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)).transpose(2,0,1)
        a,c=hard(x);e=bool(c>=.10 and .5*np.abs(a-a[[2,0,1]]).sum()>=.20)
        stats.append((r['category'],size,mode,e))
    summary[name]={'hash_verified':len(rows),'split_matches':len(rows),'decode_pass':len(stats),'dimensions':dict(Counter(f'{s[1][0]}x{s[1][1]}' for s in stats)),'edit_eligible':sum(s[3] for s in stats),'eligible_by_category':dict(Counter(s[0] for s in stats if s[3])),'provenance_fields_present':sum(all(r.get(k,'').strip() for k in ('fabric_design_group','provenance_evidence','rights_status')) for r in rows),'approved_caption_rows':sum(r.get('review_status')=='APPROVED' and bool(r.get('verified_caption','').strip()) for r in rows)}
# Synthetic controls are explicitly not generator output. Two different noise arrays per source.
x=np.zeros((4,2,2,3,128,128),np.uint8);x[...,0,:,:]=230;x[...,1,:,:]=50;x[...,2,:,:]=20
x[:,:,1,0,::2,:]=180
y=x[:,:,:,[2,0,1],:,:].copy();t=np.array([[100,0,0],[100,0,0]]);e=np.ones(2,dtype=bool)
exact=score(x,y,t,e);gray=score(np.zeros_like(x),np.zeros_like(y),t,e);wrong=score(x,x,t,e)
assert all(exact[a]['palette_tv_error']==0 and exact[a]['structure_error']<1e-12 and exact[a]['pixel_l1_diversity_proxy']>0 for a in exact)
assert all(gray[a]['palette_tv_error']==1 and gray[a]['pixel_l1_diversity_proxy']==0 and wrong[a]['palette_tv_error']==.5 for a in exact)
k=[{'trial_id':a+str(i),'arm':a,'source_id':'SYNTHETIC_'+str(i),'noise_id':'0','correct_choice':str(1+i%2)} for a in 'ABCD' for i in range(2)]
ans=[{'reviewer':who,'trial_id':v['trial_id'],'choice':v['correct_choice']} for who in ('SYNTHETIC_A','SYNTHETIC_B') for v in k]
s=semantic(k,ans);assert all(v['matched_caption_accuracy']==1 for v in s.values())
try:semantic(k,ans[:-1])
except ValueError:incomplete_rejected=True
else:raise AssertionError('accepted incomplete reviews')
report={'status':'TECHNICAL_QA_PASS_APPROVAL_HOLD','internal':summary,'known_flagged_sources_in_pilot':0,'review_exports':len(list((Q/'REVIEWS').glob('SF_ENDEK_REVIEW_*.json'))),'official_test_pixels_opened':0,'optimizer_steps':0,'synthetic_evaluator_controls':{'exact_transform':exact['A']['palette_tv_error'],'exact_structure':exact['A']['structure_error'],'gray_palette_error':gray['A']['palette_tv_error'],'gray_diversity':gray['A']['pixel_l1_diversity_proxy'],'wrong_edit_palette_error':wrong['A']['palette_tv_error'],'complete_synthetic_reviews_accuracy':s['A']['matched_caption_accuracy'],'incomplete_review_rejected':incomplete_rejected},'development_coverage_pass':summary['development']['edit_eligible']>=8 and len(summary['development']['eligible_by_category'])==4,'limitations':['Technical validation opened only selected training/development source pixels for decode and prespecified palette eligibility, no model evaluation.','Exact hashes are not design independence; absent provenance and actual review remain blocking.','Synthetic controls validate arithmetic, not actual generation or independent reviewer agreement.','No approved bundle, generated output archive or real judgments.']}
(Q/'RGB_EVALUATOR_AND_DATA_QA.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
