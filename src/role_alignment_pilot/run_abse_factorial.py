"""ABSE 2x2: unchanged model blocks, fresh matched initialization, CPU preflight and Kaggle T4 pilot."""
from pathlib import Path
import argparse,collections,hashlib,io,json,math,os,random,time,zipfile
import numpy as np
import torch
from PIL import Image
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,prompt,palette_phrase,encode,make_vocab,hard_palette,palette_text,cycle,global_allowed,d_objective,g_objective
from class_aware_sampler import ClassAwareSampler
from independent_rgb_evaluator import score,tv
CELLS={'T0':(False,False),'T1':(True,False),'T2':(False,True),'T3':(True,True)}
COLORS=('merah','hijau','biru')
SEED=42;NOISE=[42,123,2025,3407];STEPS=300
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def req(v,msg):
 if not v:raise RuntimeError(msg)
def texts(rows,p):
 return [prompt(r['verified_morphology'],palette_phrase(v),r['verified_layout']) for r,v in zip(rows,p)]
def inputs(rows,p,vocab,bv):
 ids,roles=encode(texts(rows,p)+texts(rows,p[:,[2,0,1]]),vocab);bound=ids.clone()
 for i,pal in enumerate(torch.cat((p,p[:,[2,0,1]]))):
  ix=torch.where(roles[i]==2)[0];req(len(ix)==12,'palette grammar')
  for k,color in enumerate(COLORS):
   req(ids[i,ix[4*k]]==vocab[color] and ids[i,ix[4*k+2]]==vocab[str(int(pal[k]))],'grammar binding')
   bound[i,ix[4*k+2]]=bv[color+str(int(pal[k]))]
 req(torch.equal(ids.ne(0),bound.ne(0)),'padding changed')
 return ids,bound,roles
def mask(cats,p,eligible,aware):
 a=global_allowed(cats*2);n=len(cats);flag=eligible & ((p-p[:,[2,0,1]]).abs().sum(1)>=40)
 if aware:
  i=torch.arange(n)[flag];a[i,i+n]=True;a[i+n,i]=True
 req(torch.equal(a,a.T) and a.diag().all(),'mask symmetry')
 req(torch.equal(a.sum(1)-1,torch.full((2*n,),12)+ (flag.repeat(2).long() if aware else 0)),'mask cardinality')
 return a
def prepare(root,meta):
 parent=read(meta/'AUXILIARY_COMPARISON_CONTRACT.json')
 for n,h in parent['manifest_sha256'].items():req(sha(meta/n)==h,'manifest '+n)
 for n in ('sf_endekgan_candidate.py','sf_endekgan_role_alignment.py','class_aware_sampler.py','independent_rgb_evaluator.py'):req(sha(meta/n)==parent['code_sha256'][n],'code '+n)
 rows=read(meta/'POOLED_TRAIN_PRIVATE.json');dev=read(meta/'DEVELOPMENT_PRIVATE.json');aux=read(meta/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json')
 req(len(rows)==300 and len(dev)==37 and len({r['source_sha256'] for r in rows})==300 and len({r['source_sha256'] for r in dev})==37,'source counts')
 req(not ({r['source_sha256'] for r in rows}&{r['source_sha256'] for r in dev}),'development overlap')
 groups={r['source_sha256']:r['sampling_group'] for r in aux}
 req(all(r['source_sha256'] in groups for r in rows) and len({groups[r['source_sha256']] for r in rows})==300,'known group uniqueness')
 rows=[dict(r,sampling_group=groups[r['source_sha256']]) for r in rows]
 arr=[]
 for r in rows:
  p=root/r['image_path'];req(sha(p)==r['source_sha256'],'training image hash')
  with Image.open(p) as im:arr.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32))
 x=torch.tensor(np.stack(arr)).permute(0,3,1,2)/127.5-1
 p,c=hard_palette(x);eligible=(c>=.10)&(.5*(p-p[:,[2,0,1]]).abs().sum(1)>=.20)
 v=palette_text(torch.where(p.sum(1,keepdim=True)>0,p,torch.full_like(p,1/3)))
 req((v>=0).all() and (v.sum(1)==100).all(),'integer target')
 # Fixed training-only grammar inherited from previous declared auxiliary vocabulary.
 # No development vocabulary fitting; auxiliary images are NOT used for training.
 vocab=make_vocab(texts(rows+aux,torch.tensor([[100,0,0]]*len(rows+aux))))
 req(len(vocab)==279,'vocab identity')
 bv=dict(vocab)
 for color in COLORS:
  for k in range(101):
   t=color+str(k);req(t not in bv,'vocab collision');bv[t]=len(bv)+2
 req(len(bv)==582,'expanded size')
 dv=torch.tensor([r['target_palette_percent'] for r in dev]);de=np.array([r['palette_edit_eligible'] for r in dev],dtype=bool)
 req(int(de.sum())==36 and (dv.sum(1)==100).all(),'dev target')
 ids,bids,roles=inputs(rows,v,vocab,bv);di,db,dr=inputs(dev,dv,vocab,bv)
 req(all(not torch.equal(bids[i],bids[i+300]) for i in range(300) if eligible[i] and (v[i]-v[i,[2,0,1]]).abs().sum()>=40),'bound collision')
 req(all(not torch.equal(db[i],db[i+37]) for i in range(37) if de[i]),'dev collision')
 return rows,dev,x,v,eligible,ids,bids,roles,dv,de,di,db,dr,bv
def init(device):
 torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
 if device.type=='cuda':torch.cuda.manual_seed_all(SEED)
 E=RoleSemanticStudent(584).to(device);G=Generator().to(device);D=Discriminator().to(device)
 go=torch.optim.Adam(list(E.parameters())+list(G.parameters()),lr=2e-4,betas=(0.,.9));do=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(0.,.9))
 return E,G,D,go,do
def fingerprint(models):
 h=hashlib.sha256()
 for m in models:
  for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def batch(data,sampler,rng,cell,device):
 rows,dev,x,v,eligible,ids,bids,roles,*_=data
 ix=sampler.next();n=len(rows);req(len(set(ix))==8 and len({rows[i]['sampling_group'] for i in ix})==8,'source group batch')
 cats=[rows[i]['category'] for i in ix];req(all(cats.count(c)==2 for c in ('flora','fauna','dekoratif','geometris')),'class batch')
 pal=v[ix];el=eligible[ix];pair=ix+[i+n for i in ix];z=torch.randn(8,100,generator=rng);z=torch.cat((z,z)).to(device)
 real=torch.cat((x[ix],cycle(x[ix]))).to(device);bound,aware=CELLS[cell]
 return ix,z,real,(bids if bound else ids)[pair].to(device),roles[pair].to(device),mask(cats,pal,el,aware).to(device),pal.float().to(device)/100,el.to(device)
def backward(models,b,update):
 E,G,D,go,do=models;ix,z,real,ids,roles,allowed,p,eligible=b
 E.train();G.train();D.train();D.requires_grad_(True);do.zero_grad(set_to_none=True);go.zero_grad(set_to_none=True)
 with torch.no_grad():c=E(ids,roles,True);fake=G(z,c)
 dl=d_objective(D,real,fake,c,allowed);req(torch.isfinite(dl).item(),'D loss');dl.backward()
 req(all(w.grad is None or torch.isfinite(w.grad).all() for w in D.parameters()),'D grad')
 if update:do.step()
 D.requires_grad_(False);D.eval();c=E(ids,roles,True);fake=G(z,c)
 gl,parts=g_objective(D,fake,c,allowed,p,eligible,'D');req(torch.isfinite(gl).item(),'G loss');gl.backward()
 req(all(w.grad is None or torch.isfinite(w.grad).all() for m in (E,G) for w in m.parameters()),'G grad')
 grad=float(E.emb.weight.grad.norm());req(grad>0,'encoder grad')
 if update:go.step()
 return {'D':float(dl.detach()),'G':float(gl.detach()),'encoder_grad_l2':grad,**{k:float(v.detach()) for k,v in parts.items()}}
def state(models,sampler,rng,cell,step,hist,seen,identity,device):
 E,G,D,go,do=models
 return {'identity':identity,'cell':cell,'step':step,'E':E.state_dict(),'G':G.state_dict(),'D':D.state_dict(),'go':go.state_dict(),'do':do.state_dict(),'rng':rng.get_state(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None,'sampler':sampler.state_dict(),'history':hist,'seen':sorted(seen)}
def restore(q,models,sampler,rng,cell,identity,device):
 req(q['identity']==identity and q['cell']==cell and len(q['history'])==q['step'],'checkpoint identity')
 for m,k in zip(models[:3],('E','G','D')):m.load_state_dict(q[k])
 models[3].load_state_dict(q['go']);models[4].load_state_dict(q['do']);rng.set_state(q['rng']);torch.set_rng_state(q['cpu_rng']);sampler.load_state_dict(q['sampler'])
 if device.type=='cuda':torch.cuda.set_rng_state_all(q['cuda_rng'])
def save(dest,q):
 f=dest/'LATEST.pt';tmp=dest/'LATEST.tmp';torch.save(q,tmp);os.replace(tmp,f)
 put(dest/'CHECKPOINT_RECEIPT.json',{'sha256':sha(f),'step':q['step'],'identity':q['identity'],'cell':q['cell'],'coverage':len(q['seen'])})
def preflight(root,meta,out):
 data=prepare(root,meta);rows,dev,x,v,e,ids,bids,roles,dv,de,di,db,dr,bv=data;out.mkdir(exist_ok=True,parents=True)
 device=torch.device('cpu');checks=[];fingerprints=[];counts=[]
 sampler=ClassAwareSampler(rows,seed=SEED);coverage=set();eligible_pairs=0
 for step in range(300):
  b=sampler.next();coverage.update(b);cats=[rows[i]['category'] for i in b]
  old=mask(cats,v[b],e[b],False);new=mask(cats,v[b],e[b],True);eligible_pairs+=int((new&~old).sum())//2
 req(len(coverage)==300 and eligible_pairs>0,'coverage/mask')
 # Actual data forward/backward, no optimizer steps. Check exact replay from saved initial state.
 for cell in CELLS:
  ms=init(device);fp=fingerprint(ms[:3]);fingerprints.append(fp);counts.append(sum(p.numel() for m in ms[:3] for p in m.parameters()))
  sa=ClassAwareSampler(rows,seed=SEED);rg=torch.Generator().manual_seed(SEED)
  q=state(ms,sa,rg,cell,0,[],set(),'CPU_PREFLIGHT',device)
  buf=io.BytesIO();torch.save(q,buf);buf.seek(0)
  b=batch(data,sa,rg,cell,device);loss=backward(ms,b,False);g=ms[0].emb.weight.grad.clone()
  ms2=init(device);sa2=ClassAwareSampler(rows,seed=SEED);rg2=torch.Generator().manual_seed(SEED)
  restore(torch.load(buf,map_location='cpu',weights_only=False),ms2,sa2,rg2,cell,'CPU_PREFLIGHT',device)
  b2=batch(data,sa2,rg2,cell,device);loss2=backward(ms2,b2,False)
  req(b[0]==b2[0] and torch.equal(b[1],b2[1]) and loss==loss2 and torch.equal(g,ms2[0].emb.weight.grad),'resume replay')
  checks.append({'cell':cell,'loss':loss,'exact_resume_replay':True,'embedding_grad_nonzero_rows':int((g.abs().sum(1)>0).sum()),'nominal_params':counts[-1]});print('PREFLIGHT',cell,loss,flush=True)
 req(len(set(fingerprints))==len(set(counts))==1,'initial parity')
 # Verify a populated Adam state with synthetic scalar parameter, not research model training.
 t=torch.nn.Parameter(torch.tensor([1.,2.]));opt=torch.optim.Adam([t],lr=.001);t.grad=torch.tensor([.1,.2]);opt.step()
 bb=io.BytesIO();torch.save({'t':t.detach(),'opt':opt.state_dict()},bb);bb.seek(0);qq=torch.load(bb,weights_only=False);t2=torch.nn.Parameter(qq['t'].clone());op2=torch.optim.Adam([t2],lr=.001);op2.load_state_dict(qq['opt'])
 t.grad=torch.tensor([.3,.4]);t2.grad=t.grad.clone();opt.step();op2.step();req(torch.equal(t,t2),'Adam populated replay')
 receipt={'status':'PASS','device':'CPU','research_optimizer_steps':0,'synthetic_scalar_adam_replay':True,'train_sources':300,'development_sources':37,'known_train_groups':300,'train_dev_exact_hash_overlap':0,'test_accessed':False,'train_palette_eligible':int(e.sum()),'integer_mask_eligible':int((e&((v-v[:,[2,0,1]]).abs().sum(1)>=40)).sum()),'schedule_coverage':len(coverage),'total_same_source_negative_pairs_over_300_batches':eligible_pairs,'initialization_sha256':fingerprints[0],'nominal_parameters':counts[0],'checks':checks,'limitations':'Known group and hash separation only; physical-design independence not independently established. Resume replay at initial state plus synthetic populated Adam; real CUDA recovery not exercised. Single seed, development-only.'}
 put(out/'PREFLIGHT_RECEIPT.json',receipt);print(json.dumps(receipt),flush=True)
def run(root,meta,out,contract_file):
 c=read(contract_file);identity=sha(contract_file);req(c['status']=='AUTHORIZED_CONDITIONAL_PREFLIGHT_PASS' and c['steps_per_cell']==300 and c['total_updates']==1200,'contract')
 req(sha(Path(__file__))==c['runner_sha256'] and sha(meta/'AUXILIARY_COMPARISON_CONTRACT.json')==c['parent_contract_sha256'],'release')
 req(sha(contract_file.parent/'PREFLIGHT_RECEIPT.json')==c['preflight_sha256'],'preflight receipt')
 req(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'T4 required')
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 device=torch.device('cuda:0');data=prepare(root,meta);rows,dev,x,v,e,ids,bids,roles,dv,de,di,db,dr,bv=data
 out.mkdir(exist_ok=True,parents=True);started=time.monotonic();allx=[];ally=[];counts={};diag={}
 for cell,(bound,aware) in CELLS.items():
  dest=out/cell;dest.mkdir(exist_ok=True);ms=init(device);E,G,D,go,do=ms;sa=ClassAwareSampler(rows,seed=SEED);rg=torch.Generator().manual_seed(SEED);start=0;hist=[];seen=set()
  if (dest/'LATEST.pt').exists():
   receipt=read(dest/'CHECKPOINT_RECEIPT.json');req(sha(dest/'LATEST.pt')==receipt['sha256'],'checkpoint hash');q=torch.load(dest/'LATEST.pt',map_location='cpu',weights_only=False);restore(q,ms,sa,rg,cell,identity,device);start=q['step'];hist=q['history'];seen=set(q['seen']);req(0<=start<=STEPS,'step')
  for step in range(start+1,STEPS+1):
   req(time.monotonic()-started<6900,'session budget');b=batch(data,sa,rg,cell,device);seen.update(b[0]);loss=backward(ms,b,True);hist.append({'step':step,**loss})
   if step%100==0:
    save(dest,state(ms,sa,rg,cell,step,hist,seen,identity,device));shutil_dummy=None
    # retain every 100-update milestone, in addition to recoverable latest
    import shutil
    shutil.copy2(dest/'LATEST.pt',dest/f'checkpoint_{step:03d}.pt')
    print(cell,step,'coverage',len(seen),flush=True)
  req(len(seen)==300 and len(hist)==300,'completion coverage')
  E.eval();G.eval();D.eval();z=torch.stack([torch.randn(100,generator=torch.Generator().manual_seed(i)) for i in NOISE]).to(device)
  with torch.inference_mode():
   cond=E((db if bound else di).to(device),dr.to(device),True);arr=[]
   for i in range(74):
    y=G(z,cond[i:i+1].expand(4,-1));req(torch.isfinite(y).all(),'inference finite');arr.append(((y.clamp(-1,1)+1)*127.5).round().to(torch.uint8).cpu().numpy())
   ec=cond[:37];ee=cond[37:];sep=((ec-ee).norm(dim=1)/ec.norm(dim=1).clamp_min(1e-9)).cpu().numpy()
  arr=np.stack(arr);a,b=arr[:37],arr[37:];allx.append(a);ally.append(b)
  np.savez_compressed(dest/'GENERATED_PRIVATE.npz',original=a,edited=b,source_ids=np.array([r['source_sha256'] for r in dev]),noise_ids=np.array(NOISE))
  with zipfile.ZipFile(dest/'GENERATED_PNG_PRIVATE.zip','w',compression=zipfile.ZIP_DEFLATED) as zz:
   for j,r in enumerate(dev):
    for k,n in enumerate(NOISE):
     for name,val in [('original',a),('edited',b)]:
      bio=io.BytesIO();Image.fromarray(val[j,k].transpose(1,2,0)).save(bio,format='PNG');zz.writestr(f"{r['category']}/{j:02d}_{n}_{name}.png",bio.getvalue())
  p=dv.numpy()[:,None,:]/100;pp=p[..., [2,0,1]];correct=.5*(tv(a,p)+tv(b,pp));wrong=.5*(tv(a,pp)+tv(b,p))
  diag[cell]={'edit_embedding_relative_l2':float(sep[de].mean()),'palette_swap_margin':float((wrong-correct)[de].mean()),'prompt_edit_pixel_l1':float(np.abs(a.astype(np.float32)-b.astype(np.float32))[de].mean()/255),'margin_per_source':(wrong-correct).mean(1).tolist()}
  put(dest/'RUN_LOG.json',{'cell':cell,'identity':identity,'step':300,'coverage':len(seen),'history':hist,'checkpoints':{f.name:sha(f) for f in dest.glob('*.pt')},'npz_sha256':sha(dest/'GENERATED_PRIVATE.npz'),'png_sha256':sha(dest/'GENERATED_PNG_PRIVATE.zip')})
  counts[cell]=len(hist);put(out/'LEDGER.json',{'identity':identity,'completed':counts,'updates':sum(counts.values())});del ms,E,G,D,go,do
 raw=score(np.stack(allx),np.stack(ally),dv.numpy(),de);metrics={cell:raw[a] for cell,a in zip(CELLS,'ABCD')}
 m0,m3=metrics['T0'],metrics['T3'];g=c['acceptance_gates'];gates={'palette_gain':m0['palette_tv_error']-m3['palette_tv_error']>=g['palette_absolute_gain_min'],'swap_margin':diag['T3']['palette_swap_margin']>=g['swap_margin_min'] and diag['T3']['palette_swap_margin']-diag['T0']['palette_swap_margin']>=g['swap_margin_gain_min'],'embedding_separation':diag['T3']['edit_embedding_relative_l2']>=g['relative_embedding_min'],'diversity_noninferiority':m3['pixel_l1_diversity_proxy']>=g['diversity_ratio_min']*m0['pixel_l1_diversity_proxy'],'structure_guard':m3['structure_error']<=m0['structure_error']+g['structure_absolute_increase_max']}
 put(out/'COMPARISON_RECEIPT.json',{'status':'COMPLETE_ABSE_PILOT','identity':identity,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'updates':sum(counts.values()),'completed':counts,'generated_images':1184,'metrics':metrics,'diagnostics':diag,'technical_gates':gates,'all_technical_gates_pass':all(gates.values()),'semantic_visual_gate':'HOLD_INDEPENDENT_REVIEW','test_accessed':False,'limitations':'One seed, 300 updates per cell, development diagnostic; no novelty or authenticity claim. No automatic scaleup.'})
 print('ABSE_PILOT_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--meta',required=True);p.add_argument('--out',required=True);p.add_argument('--contract');p.add_argument('--preflight',action='store_true');a=p.parse_args()
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 if a.preflight:preflight(Path(a.root),Path(a.meta),Path(a.out))
 else:run(Path(a.root),Path(a.meta),Path(a.out),Path(a.contract))
