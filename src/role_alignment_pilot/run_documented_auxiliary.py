"""Matched scale-up diagnostic: primary versus pooled, A-D, seed42. No official test."""
from pathlib import Path
import argparse,json,hashlib,sys,random,time,os,math,shutil,zipfile,io
import numpy as np
import torch
from PIL import Image
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,ARMS,prompt,palette_phrase,encode,make_vocab,hard_palette,palette_text,cycle,global_allowed,d_objective,g_objective
from independent_rgb_evaluator import score
from class_aware_sampler import ClassAwareSampler
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,p)
def require(x,msg):
 if not x:raise RuntimeError(msg)
def load_rows(root,n,h):
 f=root/n;require(sha(f)==h,'manifest mismatch '+n);return json.loads(f.read_text(encoding='utf-8'))
def prepare(root,rows):
 arr=[]
 for r in rows:
  f=root/r['image_path'];require(sha(f)==r['source_sha256'],'source digest')
  with Image.open(f) as im:arr.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32))
 x=torch.tensor(np.stack(arr)).permute(0,3,1,2)/127.5-1
 p,c=hard_palette(x);e=(c>=.10)&(.5*(p-p[:,[2,0,1]]).abs().sum(1)>=.20)
 v=palette_text(torch.where(p.sum(1,keepdim=True)>0,p,torch.full_like(p,1/3)))
 return x,v,e
def texts(rows,v):
 return [prompt(r['verified_morphology'],palette_phrase(v[i]),r['verified_layout']) for i,r in enumerate(rows)]+[prompt(r['verified_morphology'],palette_phrase(v[i,[2,0,1]]),r['verified_layout']) for i,r in enumerate(rows)]
def main(root,out):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 contract=Path(__file__).with_name('AUXILIARY_COMPARISON_CONTRACT.json');r=json.loads(contract.read_text());identity=sha(contract)
 require(r['status']=='APPROVED_DOCUMENTED_SOURCE_AUXILIARY' and (contract.parent/'EXECUTION_AUTHORIZATION.json').is_file(),'HOLD: separate execution authorization and provenance conditions required')
 approval=json.loads((contract.parent/'EXECUTION_AUTHORIZATION.json').read_text());require(approval.get('contract_sha256')==identity and approval.get('documented_source_scope_approved') is True and approval.get('approved') is True,'authorization mismatch')
 require(r['status']=='APPROVED_DOCUMENTED_SOURCE_AUXILIARY' and r['seed']==42 and r['steps_per_run']==1782 and r['arms']==list('ABCD') and r['test_access'] is False,'contract')
 for n,h in r['code_sha256'].items():require(sha(Path(__file__).with_name(n))==h,'code mismatch')
 require(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'T4 required')
 device=torch.device('cuda:0');torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 primary=load_rows(contract.parent,'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json',r['manifest_sha256']['FULL_CATALOG_WEAK_CAPTION_PRIVATE.json'])
 schedule=load_rows(contract.parent,'BALANCED_COVERAGE_EPOCH_PRIVATE.json',r['manifest_sha256']['BALANCED_COVERAGE_EPOCH_PRIVATE.json'])
 pooled=load_rows(contract.parent,'POOLED_TRAIN_PRIVATE.json',r['manifest_sha256']['POOLED_TRAIN_PRIVATE.json'])
 dev=load_rows(contract.parent,'DEVELOPMENT_PRIVATE.json',r['manifest_sha256']['DEVELOPMENT_PRIVATE.json'])
 require(len(primary)==2673 and len(pooled)==300 and len(schedule)==582 and len(dev)==37,'scope mismatch')
 require(not ({a['source_sha256'] for a in primary}&{a['source_sha256'] for a in dev}),'source leakage')
 require(len({a['source_sha256'] for a in pooled})==300,'duplicate')
 x0,v0,e0=prepare(root,primary);x1,v1,e1=prepare(root,pooled)
 vocab=make_vocab(texts(pooled,v1)+texts(primary,v0))
 dv=np.array([a['target_palette_percent'] for a in dev]);de=np.array([a['palette_edit_eligible'] for a in dev],dtype=bool)
 require(de.sum()==36 and dv.shape==(37,3),'dev targets')
 idsdev,rolesdev=encode(texts(dev,dv),vocab);idsdev,rolesdev=idsdev.to(device),rolesdev.to(device)
 noise=r['noise_ids'];z=torch.stack([torch.randn(100,generator=torch.Generator().manual_seed(i)) for i in noise]).to(device)
 ledger=out/'LEDGER.json'
 state=json.loads(ledger.read_text()) if ledger.exists() else {'release_sha256':identity,'attempted_updates':0,'completed_runs':[],'gpu_seconds':0.}
 require(state['release_sha256']==identity,'ledger identity')
 atomic(ledger,state);all_metrics={};begin=time.monotonic()
 pools={}
 for tag,rr,xx,vv,ee in [('aux',primary,x0,v0,e0),('endek',pooled,x1,v1,e1)]:
  ii,rrr=encode(texts(rr,vv),vocab);pools[tag]=(rr,xx,vv.float()/100,ee,ii,rrr)
 for name in ('matched_control','auxiliary_then_endek'):
  all_metrics[name]={};generated=[]
  for arm in 'ABCD':
   torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42)
   E=RoleSemanticStudent(len(vocab)+2).to(device);G=Generator().to(device);D=Discriminator().to(device)
   go=torch.optim.Adam(list(E.parameters())+list(G.parameters()),lr=2e-4,betas=(0.,.9));do=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(0.,.9))
   rng=torch.Generator().manual_seed(42);dest=out/name/arm;dest.mkdir(parents=True,exist_ok=True)
   latest=dest/'LATEST.pt';start=0;hist=[];sampler=ClassAwareSampler(pooled,seed=42);seen=set();aux_seen=set()
   if latest.exists():
    q=json.loads((dest/'CHECKPOINT_RECEIPT.json').read_text());require(q['sha256']==sha(latest),'checkpoint hash')
    ck=torch.load(latest,map_location='cpu',weights_only=False);require(ck['identity']==identity and ck['arm']==arm and ck['dataset']==name,'checkpoint identity')
    for model,k in ((E,'E'),(G,'G'),(D,'D')):model.load_state_dict(ck[k])
    go.load_state_dict(ck['go']);do.load_state_dict(ck['do']);rng.set_state(ck['rng']);torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    start=ck['step'];hist=ck['history'];sampler.load_state_dict(ck['sampler_state']);seen=set(ck['seen']);aux_seen=set(ck['aux_seen'])
   for step in range(start+1,r['steps_per_run']+1):
    require(state['attempted_updates']<r['max_updates'] and time.monotonic()-begin<r['max_session_seconds'],'budget exhausted')
    if step==583:sampler=ClassAwareSampler(pooled,seed=43)
    is_aux=name=='auxiliary_then_endek' and step<=582
    rows,x,v,eligible,ids,roles=pools['aux' if is_aux else 'endek'];n=len(rows);cats=[a['category'] for a in rows]
    ix=schedule[step-1] if is_aux else sampler.next()
    (aux_seen if is_aux else seen).update(ix)
    require(len(set(ix))==8 and all(sum(cats[i]==k for i in ix)==2 for k in ('flora','fauna','dekoratif','geometris')),'class-balanced batch invariant')
    pair=ix+[i+n for i in ix];zz=torch.randn(8,100,generator=rng).to(device);zz=torch.cat((zz,zz))
    real=torch.cat((x[ix],cycle(x[ix]))).to(device);allowed=global_allowed([cats[i] for i in ix]*2).to(device)
    state['attempted_updates']+=1;now=time.monotonic()
    D.train();D.requires_grad_(True);do.zero_grad(set_to_none=True);go.zero_grad(set_to_none=True)
    with torch.no_grad():c=E(ids[pair].to(device),roles[pair].to(device),ARMS[arm][0]);fake=G(zz,c)
    dl=d_objective(D,real,fake,c,allowed);require(torch.isfinite(dl).item(),'D nonfinite');dl.backward()
    require(all(q.grad is None or torch.isfinite(q.grad).all().item() for q in D.parameters()),'D gradients');do.step()
    D.requires_grad_(False);D.eval();c=E(ids[pair].to(device),roles[pair].to(device),ARMS[arm][0]);fake=G(zz,c)
    gl,parts=g_objective(D,fake,c,allowed,v[ix].to(device),eligible[ix].to(device),arm);require(torch.isfinite(gl).item(),'G nonfinite');gl.backward()
    require(all(q.grad is None or torch.isfinite(q.grad).all().item() for m in (E,G) for q in m.parameters()),'G gradients');go.step()
    torch.cuda.synchronize();state['gpu_seconds']+=time.monotonic()-now
    hist.append({'step':step,'D':float(dl.detach()),'G':float(gl.detach()),**{k:float(q.detach()) for k,q in parts.items()}})
    if step%100==0 or step in (582,r['steps_per_run']):
     temp=dest/'LATEST.tmp';torch.save({'identity':identity,'arm':arm,'dataset':name,'step':step,'E':E.state_dict(),'G':G.state_dict(),'D':D.state_dict(),'go':go.state_dict(),'do':do.state_dict(),'rng':rng.get_state(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'history':hist,'sampler_state':sampler.state_dict(),'seen':sorted(seen),'aux_seen':sorted(aux_seen)},temp);os.replace(temp,latest)
     atomic(dest/'CHECKPOINT_RECEIPT.json',{'sha256':sha(latest),'step':step,'identity':identity,'seen':len(seen)})
     if step==582:
      phase=dest/'PHASE1.pt';shutil.copy2(latest,phase);atomic(dest/'PHASE1_RECEIPT.json',{'sha256':sha(phase),'step':step,'identity':identity,'aux_seen':len(aux_seen),'endek_seen':len(seen)})
     atomic(ledger,state);print(name,arm,step,'coverage',len(seen),flush=True)
   require(len(seen)==300,'not all Endek sources sampled')
   require(len(aux_seen)==(2673 if name=='auxiliary_then_endek' else 0),'auxiliary coverage mismatch')
   require(all(torch.isfinite(q).all().item() for m in (E,G,D) for q in m.state_dict().values()),'nonfinite final state')
   E.eval();G.eval();a=[]
   with torch.inference_mode():
    c=E(idsdev,rolesdev,ARMS[arm][0])
    for i in range(74):
     f=G(z,c[i:i+1].expand(4,-1));require(torch.isfinite(f).all().item(),'inference nonfinite')
     a.append(((f.clamp(-1,1)+1)*127.5).round().to(torch.uint8).cpu().numpy())
   a=np.stack(a);generated.append(a)
   np.savez_compressed(dest/'GENERATED_PRIVATE.npz',original=a[:37],edited=a[37:])
   with zipfile.ZipFile(dest/'GENERATED_PNG_PRIVATE.zip','w',compression=zipfile.ZIP_DEFLATED) as zzf:
    for j,row in enumerate(dev):
     for k,noise_id in enumerate(noise):
      for cond,offset in [('original',0),('edited',37)]:
       b=io.BytesIO();Image.fromarray(a[j+offset,k].transpose(1,2,0)).save(b,format='PNG');zzf.writestr(f"{row['category']}/{j:02d}_{noise_id}_{cond}.png",b.getvalue())
   atomic(dest/'RUN_LOG.json',{'dataset':name,'arm':arm,'step':r['steps_per_run'],'coverage':len(seen),'auxiliary_coverage':len(aux_seen),'checkpoint_sha256':sha(latest),'generated_sha256':sha(dest/'GENERATED_PRIVATE.npz'),'generated_png_zip_sha256':sha(dest/'GENERATED_PNG_PRIVATE.zip'),'phase1_checkpoint_sha256':sha(dest/'PHASE1.pt'),'history':hist})
   label=name+':'+arm
   if label not in state['completed_runs']:state['completed_runs'].append(label)
   atomic(ledger,state);del E,G,D,go,do
  arr=np.stack(generated);metrics=score(arr[:,:37],arr[:,37:],dv,de)
  all_metrics[name]=metrics;atomic(out/(name+'_METRICS.json'),metrics)
 atomic(out/'COMPARISON_RECEIPT.json',{'status':'COMPLETE_AUXILIARY_COMPARISON','release_sha256':identity,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'steps_per_run':r['steps_per_run'],'updates':state['attempted_updates'],'runs':state['completed_runs'],'metrics':all_metrics,'test_accessed':False,'semantic_evaluation':'HOLD','no_novelty_claim':True,'validation_sources':37,'eligible_sources':int(de.sum()),'generated_images':2*4*37*4*2,'vocab_size':len(vocab),'sampling':'two distinct sources per class per batch','phase1_updates':582,'phase2_updates':1200,'limitations':['Single seed development diagnostic, not final paper evidence.','Common training-only vocabulary, identical total update budget, and identical phase-2 sampler seed.','Auxiliary weak-label mixed textiles, not verified Endek-specific semantic pairs.','Weak captions for 21 development rows; no semantic evaluation.']})
 print('SCALEUP_COMPARISON_COMPLETE',flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();main(args.root,args.out)
