"""Design-only attribute-bound input encoding and counterfactual-negative audit.
CPU only. No optimizer, no trained new embeddings, no test set, no production modification.
"""
from pathlib import Path
import json,hashlib,sys,collections,math,itertools
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';A=P/'SEMANTIC_CONDITIONING_AUDIT_20261210';O=P/'ATTRIBUTE_BOUND_ENCODING_20261210';O.mkdir(exist_ok=True)
sys.path.insert(0,str(S))
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,ARMS,prompt,palette_phrase,encode,make_vocab,global_allowed
from sf_endekgan_candidate import contrastive
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def val(t):return float(t.detach())
def rms(t):return val(t.square().mean().sqrt())
colors=('merah','hijau','biru')
def validate(p):
 if len(p)!=3 or any(type(v) not in (int,np.int64,np.int32) or not 0<=v<=100 for v in p) or sum(p)!=100:raise ValueError('invalid integer RGB simplex')
 return tuple(int(v) for v in p)
def cyc(p):return (p[2],p[0],p[1])
def tv(p,q):return sum(abs(a-b) for a,b in zip(p,q))/200
def bound(p):return tuple(f'{color}{v}' for color,v in zip(colors,validate(p)))
def old_sig(p):return tuple(sorted(palette_phrase(validate(p)).split()))
def new_sig(p):return tuple(sorted(bound(p)))
simplex=[(a,b,100-a-b) for a in range(101) for b in range(101-a)]
old=len({old_sig(p) for p in simplex});new=len({new_sig(p) for p in simplex})
eligible=[p for p in simplex if tv(p,cyc(p))>=.20]
assert new==len(simplex) and all(old_sig(p)==old_sig(cyc(p)) for p in simplex) and all(new_sig(p)!=new_sig(cyc(p)) for p in eligible)
for p in [(-1,1,100),(20,20,20),(101,0,-1),(30.5,20,49.5)]:
 try:validate(p);raise AssertionError('invalid accepted')
 except ValueError:pass
contract=read(S/'AUXILIARY_COMPARISON_CONTRACT.json');assert all(sha(S/n)==h for n,h in contract['manifest_sha256'].items())
for n in ('sf_endekgan_role_alignment.py','sf_endekgan_candidate.py'):assert sha(S/n)==contract['code_sha256'][n]
dev=read(S/'DEVELOPMENT_PRIVATE.json');train=read(S/'POOLED_TRAIN_PRIVATE.json')+read(S/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json')
def text(r,p):return prompt(r['verified_morphology'],palette_phrase(p),r['verified_layout'])
vocab=make_vocab([text(r,(100,0,0)) for r in train]);assert len(vocab)==279
# Keep all old token IDs and all sequence lengths. Replace ONLY the numeric token
# following each color in the palette role. Add a grammar-fixed 3 x 101 token table.
bv=dict(vocab)
for color in colors:
 for v in range(101):
  key=f'{color}{v}';assert key not in bv;bv[key]=len(bv)+2
def pair_inputs(rows,pal):
 texts=[text(r,p) for r,p in zip(rows,pal)]
 ids,roles=encode(texts,vocab);changed=ids.clone()
 for i,p in enumerate(pal):
  loc=torch.where(roles[i]==2)[0];assert len(loc)==12
  for j,color in enumerate(colors):
   assert ids[i,loc[j*4]]==vocab[color] and ids[i,loc[j*4+2]]==vocab[str(p[j])]
   changed[i,loc[j*4+2]]=bv[f'{color}{p[j]}']
 return ids,changed,roles
pal=[validate(tuple(r['target_palette_percent'])) for r in dev];rows=dev+dev;ps=pal+[cyc(p) for p in pal]
ids,bids,roles=pair_inputs(rows,ps)
elig=torch.tensor([r['palette_edit_eligible'] for r in dev]);assert int(elig.sum())==36
assert torch.equal(ids.ne(0),bids.ne(0))
def stats(c,n=37,mask=elig):
 x,y=c[:n][mask],c[n:][mask];d=(x-y).norm(dim=1)/x.norm(dim=1).clamp_min(1e-9)
 return {'relative_l2_mean':val(d.mean()),'relative_l2_min':val(d.min()),'cosine_mean':val(F.cosine_similarity(x,y,dim=1).mean()),'nonidentical_pairs':int((d>1e-6).sum()),'pairs':len(d)}
def expand(e,seed):
 # Parameter-matched old and new tokenizers share this expanded lookup table.
 # Existing rows copied exactly; new rows random, not trained, scale matches old weights.
 n=RoleSemanticStudent(len(bv)+2).eval();state=e.state_dict();w=state.pop('emb.weight')
 g=torch.Generator().manual_seed(seed)
 extra=torch.randn(303,128,generator=g)*w[2:].square().mean().sqrt()
 state['emb.weight']=torch.cat((w,extra));n.load_state_dict(state)
 return n
audit=read(A/'SEMANTIC_CONDITIONING_AUDIT.json');records=[];objective=[]
# 8 sources, two different sources per class. Include original/edit paired with same noise.
cats=('flora','fauna','dekoratif','geometris')
idx=[i for k in cats for i in [j for j,r in enumerate(dev) if r['category']==k and bool(elig[j])][:2]]
assert len(idx)==8 and len(set(idx))==8
cat=[dev[i]['category'] for i in idx]*2
ix=idx+[i+37 for i in idx];n=16
base=global_allowed(cat);mask=base.clone();partners=(torch.arange(n)+8)%16
for i in range(n):
 assert tv(pal[idx[i%8]],cyc(pal[idx[i%8]]))>=.19 or bool(elig[idx[i%8]])
 # conservative original eligibility guard AND actual integer palette TV >=0.20
 if tv(pal[idx[i%8]],cyc(pal[idx[i%8]]))>=.20:mask[i,partners[i]]=True
assert torch.equal(mask,mask.T)
added=int((mask & ~base).sum());assert added>0
# Construct ideal controlled embeddings, distinct orthogonal pair attributes.
ideal=torch.eye(n,128);swapped=ideal[partners];collapsed=F.normalize(ideal+swapped,dim=1)
def ce(feat,cond,m):return val(contrastive(feat,cond,m))
def obj(feat,c,m):
 good=ce(feat,c,m);bad=ce(feat,c[partners],m)
 return {'correct':good,'swapped':bad,'swap_penalty':bad-good}
synthetic={name:{'old':obj(feat,cond,base),'attribute_mask':obj(feat,cond,mask)} for name,feat,cond in [('ideal_distinct',ideal,ideal),('palette_collapsed',collapsed,collapsed)]}
# All sixteen compatible auxiliary checkpoints, identical old weights; new rows untrained.
for rec in audit['records']:
 if rec['family']!='auxiliary':continue
 path=P/rec['checkpoint'];assert sha(path)==rec['sha256']
 ck=torch.load(path,map_location='cpu',weights_only=False)
 e=RoleSemanticStudent(len(vocab)+2).eval();e.load_state_dict(ck['E'])
 arm=rec['arm'];role=ARMS[arm][0];results=[]
 with torch.no_grad():
  legacy=e(ids,roles,role)
  for seed in (42,123,2025):
   nmodel=expand(e,seed)
   orig=nmodel(ids,roles,role);assert torch.allclose(orig,legacy,atol=1e-6,rtol=1e-6)
   alt=nmodel(bids,roles,role)
   nmodel.pos.zero_();zero_old=nmodel(ids,roles,role);zero_new=nmodel(bids,roles,role)
   results.append({'initialization_seed':seed,'old':stats(orig),'bound_untrained':stats(alt),'old_zero_pos':stats(zero_old),'bound_zero_pos_untrained':stats(zero_new)})
   if rec['step']==1782 and seed==42:
    # Frozen discriminator / generator; objective swap test uses identical generated image features for all variants.
    g=Generator().eval();g.load_state_dict(ck['G']);d=Discriminator().eval();d.load_state_dict(ck['D'])
    z=torch.randn(8,100,generator=torch.Generator().manual_seed(42));z=torch.cat((z,z))
    origc=orig[ix];newc=alt[ix];imgs=g(z,origc);_,feat=d(imgs,origc);imgsnew=g(z,newc)
    objective.append({'arm':arm,'regime':rec['regime'],'legacy_embedding':{'old_mask':obj(feat,origc,base),'attribute_mask':obj(feat,origc,mask)},'untrained_bound_embedding_same_image_features':{'old_mask':obj(feat,newc,base),'attribute_mask':obj(feat,newc,mask)},'old_generated_edit_l1':val((imgs[:8]-imgs[8:]).abs().mean()/2),'bound_generated_edit_l1_untrained':val((imgsnew[:8]-imgsnew[8:]).abs().mean()/2),'caution':'Counterfactual untrained lookup rows; not generation quality or learned semantic alignment.'})
  recout={'checkpoint':rec['checkpoint'],'sha256':rec['sha256'],'arm':arm,'regime':rec['regime'],'step':rec['step'],'probes':results}
  records.append(recout);put(O/'PROGRESS.json',{'completed':len(records),'records':records})
  print('AUDITED',len(records),arm,rec['regime'],rec['step'],results[0]['old']['relative_l2_mean'],results[0]['bound_untrained']['relative_l2_mean'],flush=True)
 del ck,e
assert len(records)==16 and len(objective)==8
# Analytic codebook reference: phi(p)=p/100. injective; exact L1 relation 2 TV, Euclidean smoothness.
# It is an analysis reference, not an added network layer or trained embedding.
p=np.array(simplex,dtype=np.float64)/100
assert np.max(np.abs(np.sum(np.abs(p-p[:,[2,0,1]]),axis=1)/2-np.array([tv(v,cyc(v)) for v in simplex])))<1e-12
training_coverage={k:set() for k in colors}
# grammar covers all possible values; learned counts require actual training palette computation;
# use manifest numeric targets for indicative coverage only (runner recomputes from resized pixels).
for row in train:
 if 'target_palette_percent' not in row:continue
 t=tuple(row['target_palette_percent'])
 try:t=validate(t)
 except ValueError:continue
 for q in (t,cyc(t)):
  for k,v in zip(colors,q):training_coverage[k].add(v)
summary={'status':'COMPLETE_DESIGN_ONLY_CPU','simplex':{'total':len(simplex),'old_unique_token_multisets':old,'bound_unique_token_multisets':new,'old_collision_excess':len(simplex)-old,'bound_collision_excess':len(simplex)-new,'eligible_cyclic_pairs':len(eligible),'old_distinguished_eligible_cyclic_pairs':0,'bound_distinguished_eligible_cyclic_pairs':len(eligible),'dev_eligible_pairs':int(elig.sum())},'vocabulary':{'old':len(vocab),'bound':len(bv),'added_rows':303,'added_trainable_parameters_if_released':303*128,'unchanged_transformer_generator_discriminator':True,'parameter_matched_old_control':'same expanded table with 303 unused rows','manifest_value_coverage_indicative':{k:len(v) for k,v in training_coverage.items()}},'mask':{'batch':16,'old_negatives_per_row':(base.sum(1)-1).tolist(),'new_negatives_per_row':(mask.sum(1)-1).tolist(),'added_directed_pairs':added,'rule':'only paired same-source verified synthetic palette edit with integer target TV >= 0.20; retain cross-class negatives; exclude all other same-class pairs'},'synthetic_objective':synthetic,'checkpoint_probes':records,'frozen_objective_probes':objective,'limitations':['New embedding rows randomly initialized and not trained. Separation is representation capacity, not learned correctness, monotonic numeric reasoning or quality. Existing weights evaluated unchanged apart from disposable lookup expansion and zero-position counterfactual.','Fixed development prompts are diagnostic and not a held-out final evaluation. Three initialization seeds, not three training seeds.','Larger vocabulary adds 38,784 lookup parameters, not a new architectural block. Matched parameter control required.','Synthetic objective tests mechanism only. Frozen generated images need not satisfy target palette. No new loss weights selected; no GPU training authorized.','Manifest coverage only indicative because training runner recomputes palette from resized image. No test pixels accessed.'],'optimizer_steps':0,'device':'CPU','checkpoint_files_modified':False,'production_code_modified':False}
put(O/'ATTRIBUTE_BOUND_ENCODING_AUDIT.json',summary);print('COMPLETE',json.dumps({'simplex':summary['simplex'],'vocabulary':summary['vocabulary'],'mask':summary['mask'],'synthetic':synthetic}),flush=True)
