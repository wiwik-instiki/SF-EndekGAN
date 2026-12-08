"""Four-arm paired RGB smoke on actual train images, random init, no optimizer or held-out pixels."""
from pathlib import Path
from collections import Counter
import hashlib,csv,json,time
import numpy as np
from PIL import Image
import torch
from sf_endekgan_role_alignment import *
P=Path(__file__).resolve().parent;R=P.parent;DSET=R/'03_DATASET';T=DSET/'00_TABULAR';Q=DSET/'CONDITIONAL_READINESS'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
torch.set_num_threads(3)
rows=[r for r in read(T/'ANNOTATION_QUEUES'/'TRAIN_ANNOTATION_QUEUE.csv') if r['priority']=='PILOT_48']
source={r['source_sha256']:r for r in read(T/'CAPTION_REVIEW'/'SOURCE_CAPTION_REVIEW.csv') if r['split']=='train'}
assert len(rows)==48 and len({r['source_sha256'] for r in rows})==48
ims=[]
for r in rows:
    assert r['source_sha256'] in source
    p=DSET/'PRIMARY_ENDEK_IMAGES'/source[r['source_sha256']]['source_filename']
    assert sha(p)==r['source_sha256']
    with Image.open(p) as f:ims.append(np.array(f.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32))
X=torch.tensor(np.stack(ims)).permute(0,3,1,2)/127.5-1
p,cov=hard_palette(X);pp,_=hard_palette(cycle(X))
assert torch.allclose(pp,p[:,[2,0,1]],atol=1e-6)
eligible=(cov>=.10)&(.5*(p-pp).abs().sum(1)>=.20)
# Neutral grammar for absent chroma; ineligible for ranking/edit loss.
p=torch.where(p.sum(1,keepdim=True)>0,p,torch.full_like(p,1/3))
qi=palette_text(p);target=qi.float()/100
t0=[prompt(r['draft_motif'],palette_phrase(qi[i]),r['draft_layout']) for i,r in enumerate(rows)]
t1=[prompt(r['draft_motif'],palette_phrase(qi[i,[2,0,1]]),r['draft_layout']) for i,r in enumerate(rows)]
vocab=make_vocab(t0+t1)
for a,b in zip(t0,t1):
    aa,bb=parse(a),parse(b);assert aa[0]==bb[0] and aa[2]==bb[2]
allids,allroles=encode(t0+t1,vocab)
sel=[next(i for i,r in enumerate(rows) if r['category']==k and eligible[i]) for k in ('flora','fauna','dekoratif','geometris')]
ids=torch.cat((allids[sel],allids[[i+48 for i in sel]]))
roles=torch.cat((allroles[sel],allroles[[i+48 for i in sel]]))
x=X[sel];real=torch.cat((x,cycle(x)));p=target[sel];e=eligible[sel]
cats=[rows[i]['category'] for i in sel]*2;allowed=global_allowed(cats)
assert allowed.sum(1).min()==7 and e.all()
# Direct formula checks (not GAN performance). Exact paired edit has zero E1 and gray is penalized in metric.
eq,rank=edit_losses(x,cycle(x),p,e);assert eq.item()==0.
m=edit_metrics(x,cycle(x),p,e);gray=edit_metrics(torch.zeros_like(x),torch.zeros_like(x),p,e)
assert m['structure_error']<1e-6 and gray['palette_tv_error']==1.0 and gray['generated_low_chroma_pairs']==len(sel)
assert all(v>=0 for v in m.values())
# Verify per-loss gradients to both paired branches for nontrivial random inputs.
torch.manual_seed(43)
u=(torch.randn(4,3,16,16)*.2).requires_grad_();v=(torch.randn_like(u)*.2).requires_grad_()
eq,rank=edit_losses(u,v,p,e)
gradcheck={}
for name,l in [('E1',eq),('E2',rank)]:
    g=torch.autograd.grad(l,(u,v),retain_graph=True)
    assert all(torch.isfinite(a).all() and a.abs().sum()>0 for a in g)
    gradcheck[name]=[float(a.norm()) for a in g]
def gradcounts(m):
    assert all(a.grad is None or torch.isfinite(a.grad).all() for a in m.parameters())
    return sum(a.grad is not None and a.grad.abs().sum()>0 for a in m.parameters())
runs={}
for arm,(aware,wr,we) in ARMS.items():
    t=time.perf_counter();torch.manual_seed(42)
    E=RoleSemanticStudent(len(vocab)+2);G=Generator();D=Discriminator()
    z=torch.randn(len(sel),100);zz=torch.cat((z,z))
    counts={k:sum(v.numel() for v in m.parameters()) for k,m in [('E',E),('G',G),('D',D)]}
    with torch.no_grad():c=E(ids,roles,aware);fake=G(zz,c)
    dl=d_objective(D,real,fake,c,allowed);dl.backward()
    assert all(a.grad is None for m in (E,G) for a in m.parameters())
    dg=gradcounts(D);assert dg>0
    D.zero_grad(set_to_none=True);D.requires_grad_(False);D.eval()
    c=E(ids,roles,aware);fake=G(zz,c)
    gl,parts=g_objective(D,fake,c,allowed,p,e,arm);gl.backward()
    assert fake.shape==(8,3,128,128) and torch.isfinite(fake).all()
    assert all(a.grad is None for a in D.parameters())
    eg,gg=gradcounts(E),gradcounts(G);assert eg>0 and gg>0
    assert torch.isfinite(dl) and torch.isfinite(gl)
    expected=parts['adv']+parts['global_alignment']+wr*parts['E2']+we*parts['E1'];assert torch.allclose(gl,expected)
    runs[arm]={'parameters':counts,'role_aware':aware,'rank_weight':wr,'eq_weight':we,'gradient_tensors':{'E':int(eg),'G':int(gg),'D':int(dg)},'losses':{'D':float(dl.detach()),'G':float(gl.detach()),**{k:float(v.detach()) for k,v in parts.items()}},'seconds_cpu':round(time.perf_counter()-t,3),'output_shape':list(fake.shape)}
    print('ARM',arm,'PASS',runs[arm]['gradient_tensors'],flush=True)
    del E,G,D,c,fake,dl,gl,parts
assert all(r['parameters']==runs['A']['parameters'] for r in runs.values())
r={'status':'FOUR_ARM_RANDOM_INIT_SMOKE_PASS_TRAINING_HOLD','scope':'Train-only unapproved draft text; no fitting or optimization','source_hashes_verified':48,'resized_rgb_edit_eligible':int(eligible.sum()),'eligible_by_category':dict(Counter(r['category'] for i,r in enumerate(rows) if eligible[i])),'vocab_size':len(vocab)+2,'max_token_count':int(allids.ne(0).sum(1).max()),'sources_in_gradient_smoke':len(sel),'paired_images_per_arm':8,'formula_pair_metrics':m,'gray_failure_control':gray,'isolated_loss_grad_norms':gradcheck,'arms':runs,'matched_parameter_counts':True,'optimizer_steps':0,'development_or_test_pixels_opened':0,'review_exports':len(list((Q/'REVIEWS').glob('*.json'))),'limitations':['Structured three-role text only; natural-language parser and textual palette mapping not validated.','Draft captions and rights/provenance not approved. Role pooling A is parameter-matched global attention control, not exact legacy baseline.','E2 is reciprocal synthetic palette ranking, no claim of verified naturally matched same-category negatives.','Metrics are engineering proxies; neither morphology recognition nor semantic generalization proven.','No standalone training runner or resume/independent semantic evaluator yet.']}
(Q/'ROLE_ALIGNMENT_IMPLEMENTATION_SMOKE.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
print(json.dumps(r,indent=2),flush=True)
