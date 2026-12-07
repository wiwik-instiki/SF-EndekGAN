"""V12 matched-budget morphology pilot; both arms retain V11 topology loss."""
from pathlib import Path
import argparse,json,hashlib,time,random,itertools
import numpy as np,torch
import torch.nn.functional as F
from scipy.ndimage import label
from PIL import Image,ImageDraw
def softdice(a,b):
 return (2*(a*b).sum((-1,-2,-3))+1)/((a+b).sum((-1,-2,-3))+1)
def sharpen(p):
 x=p.pow(4);y=(1-p).pow(4);return x/(x+y).clamp_min(1e-8)
def topology(p):
 # Probabilistic digital Euler characteristic, 8-connected foreground/4-connected background.
 q=F.pad(sharpen(F.avg_pool2d(p,2)),(1,1,1,1))
 a,b,c,d=q[:,:,:-1,:-1],q[:,:,:-1,1:],q[:,:,1:,:-1],q[:,:,1:,1:]
 r=[a,b,c,d];n1=sum(r[i]*torch.prod(torch.stack([1-r[j] for j in range(4) if j!=i]),0) for i in range(4))
 n3=sum((1-r[i])*torch.prod(torch.stack([r[j] for j in range(4) if j!=i]),0) for i in range(4))
 nd=a*d*(1-b)*(1-c)+b*c*(1-a)*(1-d)
 e=(n1-n3-2*nd).sum((1,2,3))/4
 # Soft geodesic support propagation from maximum foreground probability.
 s=sharpen(F.avg_pool2d(p,4));seed=F.one_hot(s.flatten(1).argmax(1),num_classes=256).reshape_as(s).to(s)
 reach=s*seed
 for _ in range(16):reach=torch.minimum(s,F.max_pool2d(reach,3,stride=1,padding=1))
 disconnect=((s-reach).relu().sum((1,2,3))/s.sum((1,2,3)).clamp_min(1e-6)).mean()
 return disconnect,F.smooth_l1_loss(e,torch.ones_like(e))
def hardstats(m):
 a=m.astype(bool);l,n=label(a,structure=np.ones((3,3)));counts=np.bincount(l.ravel())[1:]
 h,nh=label(~a);edge=set(np.r_[h[0],h[-1],h[:,0],h[:,-1]]);holes=sum(i not in edge for i in range(1,nh+1))
 return dict(components=int(n),holes=int(holes),largest_fraction=float(counts.max()/a.sum()) if n else 0.,pass_envelope=bool(n==1 and holes==0),area=float(a.mean()))
def main(root,dry):
 def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
 assert all(sha(root/k)==v for k,v in json.loads((root/'SHA256SUMS.json').read_text()).items())
 d=dict(np.load(root/'morph.npz'));v=json.loads((root/'vocab.json').read_text());qc=json.loads((root/'qc.json').read_text());dev='cpu' if dry else 'cuda'
 if dry:torch.set_num_threads(2)
 else:assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
 fit=np.flatnonzero(d['split']==0);probe=np.flatnonzero(d['split']==2);legacy=np.flatnonzero(d['split']==1)
 assert len(fit)==51 and len(probe)==8 and len(legacy)==7 and not set(d['source'][fit])&set(d['source'][probe]) and not set(d['source'][legacy])&set(d['source'][probe])
 def t(k,i):return torch.from_numpy(d[k][i]).to(dev)
 fm=t('mask',fit).float().unsqueeze(1);pt=t('mask',probe).float().unsqueeze(1);txt=t('txt',probe).long()
 names=['bunga','burung','roset','belah ketupat']
 mu_m,sd_m,bank_m,bc_m,_=fit_morph_bank(fm,d['cat'][fit],d['source'][fit]);loo=loo_morph(fm,d['cat'][fit],d['source'][fit])
 def tok(k):
  a=[v[w] for w in ['motif']+names[k].split()];return a+[0]*(12-len(a))
 tt=torch.tensor([tok(k) for k in range(4)],device=dev)
 proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][fit]==k)&(d['source'][fit]==s))]).mean(0) for s in np.unique(d['source'][fit][d['cat'][fit]==k])]).mean(0) for k in range(4)])
 def load(n='topology'):
  c=torch.load(root/'parent_topology.pt',map_location='cpu',weights_only=True);assert c['config']=='topology' and c['seed']==42 and c['steps']==200 and c['vocab']==v
  m=V8Shape(len(v)+2).to(dev);m.load_state_dict(c['state'],strict=True);return m
 def objective(model,ids,use_morph):
  t0=t('txt',ids).long();m=t('mask',ids).float().unsqueeze(1);cat=t('cat',ids).long()
  p,mu,lv=model(t0,m);pm,pl=model.prior_stats(t0)
  kl=.5*(pl-lv+(lv.exp()+(mu-pm).square())*torch.exp(-pl)-1).mean()
  rec=F.binary_cross_entropy(p,m)+(1-softdice(p,m)).mean()
  z=torch.randn(len(ids)*4,32,device=dev);raw=model.decode(t0.repeat_interleave(4,0),z)
  a=raw.reshape(len(ids),4,1,64,64)
  # Best-of-four source coverage; other latents not forced to reproduce same target.
  err=1-softdice(a,m[:,None]);best=err.min(1).values.mean()
  c=coarse(raw);logit=F.normalize(c,dim=1)@F.normalize(proto,dim=1).T/.10
  contrast=F.cross_entropy(logit,cat.repeat_interleave(4))
  group=c.reshape(len(ids),4,-1);dist=torch.stack([(group[:,i]-group[:,j]).abs().mean(1) for i,j in itertools.combinations(range(4),2)],1)
  div=F.relu(.045-dist).mean();area=F.l1_loss(c.mean(1),proto[cat].mean(1).repeat_interleave(4))
  latent=F.smooth_l1_loss(model.latent_recover(c),z)
  # Edge agreement for posterior and closest prior, both configurations identical.
  idx=err.argmin(1);pick=a[torch.arange(len(ids),device=dev),idx]
  edge=lambda x:F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)
  bd=(F.l1_loss(edge(p),edge(m))+F.l1_loss(edge(pick),edge(m)))/2
  base=rec+.10*kl+1.5*best+.5*contrast+2*div+area+.10*latent+.25*bd
  con,eu=topology(torch.cat([p,raw]))
  morph,parts=morph_objective(p,raw,m,cat,mu_m,sd_m,bank_m,bc_m)
  return base+1.0*con+.10*eu+(.5*morph if use_morph else 0),dict(base=float(base.detach()),connectivity=float(con.detach()),euler=float(eu.detach()),morphology=float(morph.detach()),**parts)
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
 O=Path(__file__).parent/'V12_DRY' if dry else Path('/kaggle/working/v12_morph');O.mkdir(exist_ok=True,parents=True)
 def evaluate(m,stage):
  m.eval();out=O/stage;out.mkdir(exist_ok=True);stats={};maps=[];preds=[]
  with torch.inference_mode():
   rec,_,_=m(txt,pt,False)
   for k,n in enumerate(names):
    a=(m.decode(tt[k:k+1].repeat(8,1),z)>=.5).float();maps.append(a)
    h=[hardstats(x[0].cpu().numpy()) for x in a];target=pt[np.flatnonzero(d['cat'][probe]==k)]
    # Mean best-of-8 coverage and mean all-sample overlap on source-disjoint probe; not classifier accuracy.
    sim=torch.stack([iou(a,t.expand_as(a)) for t in target.unsqueeze(1)])
    allsim=torch.stack([iou(a,t.expand_as(a)).mean() for t in pt.unsqueeze(1)])
    scores=[float(allsim[np.flatnonzero(d['cat'][probe]==j)].mean()) for j in range(4)]
    stats[n]=dict(envelope_pass=sum(x['pass_envelope'] for x in h),mean_components=float(np.mean([x['components'] for x in h])),mean_holes=float(np.mean([x['holes'] for x in h])),largest_fraction=float(np.mean([x['largest_fraction'] for x in h])),mean_area=float(np.mean([x['area'] for x in h])),probe_best_of8_iou=float(sim.max(1).values.mean()),probe_all_iou=float(sim.mean()),probe_category_scores=scores,nearest_probe_class=names[int(np.argmax(scores))],fit_descriptor_match=int((morph_dist(morphology(a),mu_m,sd_m,bank_m,bc_m).argmin(1)==k).sum()),within_category_iou=float(np.mean([float(iou(a[i:i+1],a[j:j+1])[0]) for i,j in itertools.combinations(range(8),2)])))
    for j in range(8):Image.fromarray(a[j,0].mul(255).byte().cpu().numpy()).save(out/f'prior_{k}_{j}.png')
   stats['summary']=dict(flower_rosette_margin=float(.5*((stats['bunga']['probe_category_scores'][0]-stats['bunga']['probe_category_scores'][2])+(stats['roset']['probe_category_scores'][2]-stats['roset']['probe_category_scores'][0]))),fit_descriptor_matches=sum(stats[n]['fit_descriptor_match'] for n in names),probe_posterior_dice=aggregate(dice(rec,pt),d['source'][probe]),probe_posterior_iou=aggregate(iou(rec,pt),d['source'][probe]),prior_envelope_pass=sum(stats[n]['envelope_pass'] for n in names),prior_probe_macro_iou=float(np.mean([stats[n]['probe_all_iou'] for n in names])),prior_probe_best_of8_macro_iou=float(np.mean([stats[n]['probe_best_of8_iou'] for n in names])),nearest_probe_class_matches=sum(stats[n]['nearest_probe_class']==n for n in names),cross_category_iou=float(np.mean([float(iou(maps[i],maps[j]).mean()) for i,j in itertools.combinations(range(4),2)])))
  return stats
 # Unit check topology statistic on hard connected square vs two separated squares.
 a=torch.zeros(2,1,64,64,device=dev);a[0,:,12:52,12:52]=1;a[1,:,8:20,8:20]=1;a[1,:,40:52,40:52]=1
 good=topology(a[:1]);bad=topology(a[1:]);assert float(good[0])<1e-6 and float(good[1])<1e-6 and float(bad[0])>.1 and float(bad[1])>.1
 start=time.perf_counter();results={'v11':evaluate(load(),'v11')}
 configs=['control','morph'];logs={}
 for config in configs:
  torch.manual_seed(42);rng=random.Random(42);m=load()
  def batch():
   ids=[]
   for k in range(4):
    a=fit[d['cat'][fit]==k];s=rng.choice(sorted(set(d['source'][a].tolist())));ids.append(rng.choice(a[d['source'][a]==s].tolist()))
   return np.array(ids)
  m.train()
  if dry:
   loss,parts=objective(m,batch(),config=='morph');loss.backward();g=sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None)**.5
   assert torch.isfinite(loss) and 0<g<float('inf');results[config]=dict(loss=float(loss.detach()),gradient_norm=g,**parts);continue
  opt=torch.optim.AdamW(m.parameters(),lr=1e-4);logs[config]=[]
  for step in range(1,201):
   opt.zero_grad(set_to_none=True);loss,parts=objective(m,batch(),config=='morph');assert torch.isfinite(loss)
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   if step%20==0:logs[config].append(dict(step=step,loss=float(loss.detach()),**parts));print(config,logs[config][-1],flush=True)
  torch.save(dict(config=config,steps=200,seed=42,vocab=v,state=m.state_dict(),parent_sha256=sha(root/'parent_topology.pt')),O/f'{config}_step200.pt')
  results[config]=evaluate(m,config)
 result=dict(status='PASS_REAL_DATA' if dry else 'COMPLETE_V12_DIAGNOSTIC',gpu='CPU smoke only' if dry else torch.cuda.get_device_name(0),elapsed=time.perf_counter()-start,morph_loo=loo,optimizer_steps=0 if dry else 400,seed=42,results=results,logs=logs,qc=qc,topology_unit=dict(connected=[float(x) for x in good],disconnected=[float(x) for x in bad]),scope='External envelope only; both arms start from same V11 topology weights and retain topology loss, source-balanced fit, 200 steps each; only addition .5 morphology loss. Eight new weak probe targets from four original training-pool sources; not official independent test. Seven legacy probes excluded from fit. Descriptor LOO is fit-only; nearest probe class is silhouette similarity proxy, not semantic or cultural accuracy. No periodic renderer.')
 (O/('SMOKE.json' if dry else 'results.json')).write_text(json.dumps(result,indent=2));print(json.dumps({n:x.get('summary',x) for n,x in results.items()},indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args();main(Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('morph.npz')).parent,a.dry)
