"""Read-only CPU checkpoint audit: no optimization, no architecture changes, no official test."""
from pathlib import Path
import json,hashlib,sys,re,zipfile,math,time,collections
import numpy as np
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';L=P/'LOCAL_GPU_BALANCED_FALLBACK';O=P/'SEMANTIC_CONDITIONING_AUDIT_20261210';O.mkdir(exist_ok=True)
sys.path.insert(0,str(S))
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,ARMS,prompt,palette_phrase,encode,make_vocab,parse,tokenize,global_allowed,g_objective,cycle
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def f(x):return float(x.detach())
def rms(x):return f(x.square().mean().sqrt())
def l1(x,y):return f((x-y).abs().mean()/2)
def texts(rows,pal):return [prompt(r['verified_morphology'],palette_phrase(v),r['verified_layout']) for r,v in zip(rows,pal)]
def vocabulary(rows):
 # All palette tokens are fixed by make_vocab (0..100 plus grammar); actual palette bins do not affect vocabulary.
 return make_vocab(texts(rows,[[100,0,0]]*len(rows)))
ac=read(S/'AUXILIARY_COMPARISON_CONTRACT.json');lc=read(L/'MAIN_COMPARISON_CONTRACT.json')
for folder,contract in [(S,ac),(L,lc)]:
 assert all(sha(folder/n)==h for n,h in contract['manifest_sha256'].items())
for n in ('sf_endekgan_role_alignment.py','sf_endekgan_candidate.py'):assert sha(S/n)==ac['code_sha256'][n]==lc['code_sha256'][n]
mainv=vocabulary(read(L/'PRIMARY_TRAIN_PRIVATE.json'));auxv=vocabulary(read(S/'POOLED_TRAIN_PRIVATE.json')+read(S/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json'))
dev=read(S/'DEVELOPMENT_PRIVATE.json')
with zipfile.ZipFile(P/'KAGGLE_RGB_EXPLORATORY_PRIVATE/dataset/sf_endekgan_release.zip') as zz:
 raw=zz.read('APPROVED_RGB_EXPLORATORY_RELEASE.json');pc=json.loads(raw);pid=hashlib.sha256(raw).hexdigest()
 raw=zz.read(pc['train_manifest']);assert hashlib.sha256(raw).hexdigest()==pc['train_manifest_sha256'];pilotv=vocabulary(json.loads(raw))
 for n in ('sf_endekgan_role_alignment.py','sf_endekgan_candidate.py'):assert hashlib.sha256(zz.read('07_PILOT_TRAINING/'+n)).hexdigest()==ac['code_sha256'][n]
p_log=(P/'KAGGLE_RGB_EXPLORATORY_V1_LOGS/kernel.log').read_text(encoding='utf-8-sig')
p_hash={(a,int(i)):h for a,i,h in re.findall(r'([ABCD]) (\d+) checkpoint ([a-f0-9]{64})',p_log)}
print('vocab sizes',len(pilotv),len(mainv),len(auxv),'pilot checkpoint hashes',len(p_hash),flush=True)
# All current RGB checkpoints, plus an inventory of the noncomparable earlier model families.
inventory=[];jobs=[]
for p in sorted(P.rglob('*.pt')):
 rel=p.relative_to(P).as_posix();h=sha(p);parts=rel.split('/');family=parts[0]
 item={'path':rel,'sha256':h,'bytes':p.stat().st_size};inventory.append(item)
 if family=='KAGGLE_AUXILIARY_DOCUMENTED_OUTPUT':
  q=read(p.parent/('PHASE1_RECEIPT.json' if p.name=='PHASE1.pt' else 'CHECKPOINT_RECEIPT.json'));assert q['sha256']==h
  jobs.append((p,item,auxv,parts[-2],parts[-3],q['step'],q['identity'],'auxiliary'))
 elif family in ('KAGGLE_MAIN_COMBINED_BALANCED_OUTPUT','LOCAL_GPU_BALANCED_FALLBACK','KAGGLE_MAIN_COMBINED_ERROR'):
  q=read(p.parent/'CHECKPOINT_RECEIPT.json');assert q['sha256']==h
  jobs.append((p,item,mainv,parts[-2],parts[-3],q['step'],q['identity'],'main'))
 elif family=='KAGGLE_RGB_EXPLORATORY_V1_OUTPUT':
  a=parts[-2];step=int(p.stem.split('_')[-1]);assert p_hash[(a,step)]==h
  jobs.append((p,item,pilotv,a,'pilot',step,pid,'pilot'))
 else:
  item['scope']='legacy parent or topology/shape stage; not a matched RGB role-conditioning checkpoint'
  # Safe tensor-only metadata inventory of older checkpoints when supported; no arbitrary unpickling.
  try:
   q=torch.load(p,map_location='cpu',weights_only=True)
   item['top_level_keys']=list(q.keys())[:25] if isinstance(q,dict) else [type(q).__name__]
   del q
  except Exception as e:item['metadata_load']='weights_only unavailable: '+type(e).__name__
put(O/'CHECKPOINT_INVENTORY.json',inventory)
print('inventory',len(inventory),'compatible',len(jobs),flush=True)
assert len(jobs)==45
# Use identical, explicitly chosen development prompts; no training or holdout image required.
cats=('flora','fauna','dekoratif','geometris')
idx=[next(i for i,r in enumerate(dev) if r['category']==k and r['palette_edit_eligible']) for k in cats]
rows=[dev[i] for i in idx];target=torch.tensor([r['target_palette_percent'] for r in dev])
prompts=texts(dev,target)+texts(dev,target[:,[2,0,1]])
z0=torch.randn(1,100,generator=torch.Generator().manual_seed(42));z1=torch.randn(1,100,generator=torch.Generator().manual_seed(123))
allowed=global_allowed(list(cats)*2)
all_records=[]
# newest first, then earlier main and pilot
jobs.sort(key=lambda x:(0 if x[-1]=='auxiliary' else 1 if x[-1]=='main' else 2,0 if x[5]==1782 else 1,x[1]['path']))
for p,item,vocab,arm,regime,step,identity,family in jobs:
 q=torch.load(p,map_location='cpu',weights_only=False) # digest verified against own receipts/logs above
 assert q.get('identity',q.get('release_sha256'))==identity and q['step']==step and q['arm']==arm
 E=RoleSemanticStudent(len(vocab)+2).eval();G=Generator().eval();D=Discriminator().eval()
 E.load_state_dict(q['E']);G.load_state_dict(q['G']);D.load_state_dict(q['D'])
 for m in (E,G,D):m.requires_grad_(False)
 ids,roles=encode(prompts,vocab)
 with torch.no_grad():
  c=E(ids,roles,ARMS[arm][0]);x,y=c[:37],c[37:];center=x-x.mean(0)
  sv=torch.linalg.svdvals(center);s2=sv.square();prob=s2/s2.sum().clamp_min(1e-30)
  cos=F.cosine_similarity(x,y,dim=1)
  rel=(x-y).norm(dim=1)/x.norm(dim=1).clamp_min(1e-9)
  k=idx+[i+37 for i in idx];cp=c[k];z=z0.expand(8,-1)
  g=G(z,cp);a,b=g.chunk(2);gnoise=G(z1.expand(4,-1),cp[:4]);gzero=G(z0.expand(4,-1),torch.zeros_like(cp[:4]));gmean=G(z0.expand(4,-1),x.mean(0,keepdim=True).expand(4,-1))
  contrast=l1(a,b);noise=l1(a,gnoise)
  cross=l1(a,a.roll(1,0));condnorm=rms(cp[:4]);dcnorm=rms(cp[:4]-cp[4:])
  # Direct finite-difference condition intervention, unit direction from palette edit.
  u=cp[4:]-cp[:4];u=u/u.norm(dim=1,keepdim=True).clamp_min(1e-12)
  shifted=G(z0.expand(4,-1),cp[:4]+u*(.1*cp[:4].norm(dim=1,keepdim=True)))
  # Normed projection/feature diagnostics at the exact same images and alternate conditions.
  ds,feat=D(g,cp);ds_wrong,_=D(g,cp.roll(4,0));sim=feat@F.normalize(cp,dim=1).T
  txt_scores=F.normalize(x,dim=1)@F.normalize(x,dim=1).T
  diag_mask=~torch.eye(37,dtype=torch.bool);catmask=torch.tensor([[a['category']!=b['category'] for b in dev] for a in dev])
  # Token/role-sequence collisions, not automatically proof of collapse.
  distinct=len({(tuple(i.tolist()),tuple(j.tolist())) for i,j in zip(ids[:37],roles[:37])})
  wn=G.fc.weight;sty=[b.style.weight for m in G.blocks for b in (m.a1,m.a2)]
  h=q['history'];tail=h[-min(100,len(h)):]
  loss_mean={key:float(np.mean([r[key] for r in tail])) for key in ('G','D','adv','global_alignment','E1','E2') if key in tail[0]}
  _,wr,we=ARMS[arm]
  v={'checkpoint':item['path'],'sha256':item['sha256'],'family':family,'regime':regime,'arm':arm,'step':step,'identity':identity,'vocab_size':len(vocab),'development_unique_encoded_prompts':distinct,'development_oov_tokens':int(ids.eq(1).sum()),'condition_norm_mean':f(x.norm(dim=1).mean()),'condition_centered_rms':rms(center),'condition_effective_rank':f((-prob*prob.clamp_min(1e-30).log()).sum().exp()),'edit_embedding_cosine_mean':f(cos.mean()),'edit_embedding_relative_l2_mean':f(rel.mean()),'cross_class_embedding_cosine_mean':f(txt_scores[catmask].mean()),'pixel_edit_L1':contrast,'pixel_noise_L1':noise,'pixel_class_roll_L1':cross,'pixel_zero_condition_L1':l1(a,gzero),'pixel_mean_condition_L1':l1(a,gmean),'pixel_10pct_condition_intervention_L1':l1(a,shifted),'edit_to_noise_ratio':contrast/max(noise,1e-12),'condition_edit_rms':dcnorm,'condition_rms':condnorm,'discriminator_edit_score_abs_delta':f((ds-ds_wrong).abs().mean()),'image_text_diag_cosine_mean':f(sim.diag().mean()),'image_text_edit_swap_cosine_mean':f(sim[torch.arange(8),(torch.arange(8)+4)%8].mean()),'fc_cond_to_noise_weight_rms_ratio':rms(wn[:,100:])/max(rms(wn[:,:100]),1e-12),'adain_style_weight_rms_mean':float(np.mean([rms(w) for w in sty])),'tail_loss_means':loss_mean,'loss_weights':{'adv':1,'global_alignment':1,'E1_equivariance':we,'E2_ranking':wr},'all_model_tensors_finite':all(torch.isfinite(w).all().item() for m in (E,G,D) for w in m.state_dict().values())}
 # Gradient contribution for all 8 final auxiliary/control arms: frozen checkpoint, diagnostic batch only.
 if family=='auxiliary' and step==1782:
  cv=cp.detach().requires_grad_(True)
  fake=G(z,cv)
  gl,parts=g_objective(D,fake,cv,allowed,target[idx].float()/100,torch.ones(4,dtype=torch.bool),arm)
  grads={};vectors={}
  for key,val in parts.items():
   grad=torch.autograd.grad(val,cv,retain_graph=True)[0]
   vectors[key]=grad.flatten();grads[key]={'value':f(val),'condition_gradient_l2':f(grad.norm()),'active_weight':{'adv':1,'global_alignment':1,'E1':we,'E2':wr}[key]}
  total=torch.autograd.grad(gl,cv)[0];v['gradient_probe']={'terms':grads,'total_condition_gradient_l2':f(total.norm()),'cosine_pairs':{a+'__'+b:f(F.cosine_similarity(vectors[a],vectors[b],dim=0,eps=1e-12)) for a,b in [('adv','global_alignment'),('global_alignment','E1'),('global_alignment','E2'),('E1','E2')]},'scope':'one fixed 8-image development probe (four classes x two palettes); no optimizer, not training-batch gradients'}
 all_records.append(v);item['scope']='verified compatible checkpoint';put(O/'CHECKPOINT_AUDIT_PROGRESS.json',{'completed':len(all_records),'target':len(jobs),'records':all_records})
 print('AUDITED',len(all_records),len(jobs),family,regime,arm,step,'embedding edit',round(v['edit_embedding_relative_l2_mean'],6),'pixel edit',round(contrast,7),'noise',round(noise,7),flush=True)
 del q,E,G,D
put(O/'CHECKPOINT_INVENTORY.json',inventory)
# Structural code findings, separate from causal proof.
findings={'contrastive_mask':'global_allowed excludes all off-diagonal within-class pairs, including original-vs-palette-edited same source; thus contrastive objective cannot directly discriminate those palette pairs as negatives. Same-class alternatives are absent, not false negative evidence.','discriminator':'Hinge uses matched real/c and generated/c, no explicit mismatched real/c term. Projection score can exploit unconditional realism and class cues.','generator':'G receives c via FC concatenation and AdaIN; no direct motif topology target. AdaIN style weights start at zero.','loss_labels':'E1 is equivariance, E2 ranking. A/B weight neither, C weights ranking, D both. Logged raw losses are not weighted gradient contributions.','conditioning':'Trainable E and G jointly optimized, no frozen external semantic teacher in RoleSemanticStudent. Text vocabulary contains numeric tokens but no inherent numeric arithmetic; weak class-only descriptors and shared captions may limit identifiability.','limits':'No causal attribution from observational checkpoints alone; gradient probe is one batch, not full training dynamics. Different older topology model family inventoried only. No test pixels, no training, no optimizer calls.'}
result={'status':'COMPLETE_READ_ONLY_CPU_AUDIT','device':'CPU','optimizer_steps':0,'architecture_changed':False,'test_accessed':False,'all_pt_inventory':len(inventory),'compatible_checkpoint_audits':len(all_records),'legacy_inventory_only':len(inventory)-len(all_records),'gradient_probe_count':sum('gradient_probe'in x for x in all_records),'code_findings':findings,'records':all_records}
put(O/'SEMANTIC_CONDITIONING_AUDIT.json',result);print('AUDIT_COMPLETE',len(all_records),flush=True)
