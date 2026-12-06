"""V10 controlled shape fine-tuning and explicit geometry-only lattice diagnostic."""
from pathlib import Path
import json,hashlib,random,time,itertools,argparse,math
import numpy as np,torch
from PIL import Image,ImageDraw
import torch.nn.functional as F
def sep(model,t,proto,z):
 a=coarse(model.decode(t.repeat_interleave(len(z),0),z.repeat(4,1))).reshape(4,len(z),-1)
 p=proto
 def si(x,y):return (x*y).sum(-1)/(x+y-x*y).sum(-1).clamp_min(1e-6)
 log=F.normalize(a.flatten(0,1),dim=-1)@F.normalize(p,dim=-1).T/.10
 contrast=F.cross_entropy(log,torch.arange(4,device=z.device).repeat_interleave(len(z)))
 overlap=torch.stack([F.relu(si(a[i],a[j])-si(p[i],p[j])-.03).mean() for i,j in itertools.combinations(range(4),2)]).mean()
 area=F.l1_loss(a.mean(-1),p.mean(-1)[:,None].expand(4,len(z)))
 return contrast+4*overlap+2*area
def extent(mask,width,height):
 y,x=torch.where(mask[0,0]>=.5)
 if not len(x):raise ValueError('empty shape')
 e=mask.new_tensor([width/128*64/float(x.max()-x.min()+1),height/128*64/float(y.max()-y.min()+1)])
 if not bool(((e>0)&(e<=1)).all()):raise ValueError('unsupported scale')
 return e
def lattice(mask,tex,basis,e,bg):
 B=basis.T;assert float(torch.linalg.det(B).abs())>=144
 # bound lattice enumeration for any allowed scale
 corners=mask.new_tensor([[-128,-128],[-128,128],[128,-128],[128,128]])
 ij=torch.linalg.solve(B,corners.T).T;lo=ij.floor().amin(0).int().tolist();hi=ij.ceil().amax(0).int().tolist()
 centers=torch.cartesian_prod(torch.arange(lo[0],hi[0]+1,device=mask.device),torch.arange(lo[1],hi[1]+1,device=mask.device)).to(mask.dtype)@B.T/64
 centers=centers[(centers.abs()<=1+e).all(1)];assert 0<len(centers)<=256
 out=bg.reshape(1,3,1,1).expand(1,3,128,128).clone();u=mask.new_zeros((1,1,128,128));over=0.
 for c in centers:
  z=e.new_zeros(());theta=torch.stack([1/e[0],z,-c[0]/e[0],z,1/e[1],-c[1]/e[1]]).reshape(1,2,3)
  grid=F.affine_grid(theta,(1,1,128,128),align_corners=False)
  a=F.grid_sample(mask,grid,align_corners=False);rgb=F.grid_sample(mask*tex,grid,align_corners=False)
  over=over+float((u*a).mean());out=out*(1-a)+rgb;u=1-(1-u)*(1-a)
 return out,u,len(centers),over
def repeat_mae(a,basis):
 vals=[]
 for dx,dy in basis:
  dx=int(dx);dy=int(dy);x=max(0,dx);X=min(128,128+dx);y=max(0,dy);Y=min(128,128+dy)
  vals.append(float((a[...,y:Y,x:X]-a[...,y-dy:Y-dy,x-dx:X-dx]).abs().mean()))
 return vals
def main(root,dry):
 def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
 assert all(sha(root/k)==v for k,v in json.loads((root/'SHA256SUMS.json').read_text()).items())
 q=json.loads((root/'qc.json').read_text());d=dict(np.load(root/'components.npz'));v=json.loads((root/'vocab.json').read_text())
 dev='cpu' if dry else 'cuda'
 if dry:torch.set_num_threads(2)
 else:assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
 torch.manual_seed(42);rng=random.Random(42)
 sh=V8Shape(len(v)+2).to(dev);sp=V8Layout(len(v)+2).to(dev);tx=V9Texture(len(v)+2).to(dev)
 for n,m in [('shape',sh),('layout',sp),('texture',tx)]:
  ck=torch.load(root/f'parent_{n}.pt',map_location='cpu',weights_only=True);assert ck['vocab']==v and ck['seed']==42 and ck['steps']==200
  m.load_state_dict(ck['state'],strict=True);assert all(torch.isfinite(a).all() for a in ck['state'].values())
 sp.eval().requires_grad_(False);tx.eval().requires_grad_(False)
 f=np.flatnonzero(d['split']==0);a=np.flatnonzero(d['split']==1);assert len(f)==58 and len(a)==16 and not set(d['source'][f])&set(d['source'][a])
 def imgs(i):return torch.from_numpy(d['txt'][i]).long().to(dev),torch.from_numpy(d['mask'][i]).float().unsqueeze(1).to(dev)
 _,fm=imgs(f)
 proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][f]==k)&(d['source'][f]==s))]).mean(0) for s in np.unique(d['source'][f][d['cat'][f]==k])]).mean(0) for k in range(4)])
 names=['bunga','burung','roset','belah ketupat']
 def tok(s):
  x=[v[w] for w in s.split()];return x+[0]*(12-len(x))
 tt=torch.tensor([tok('motif '+n) for n in names],device=dev)
 z=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
 O=Path(__file__).parent/'V10_DRY' if dry else Path('/kaggle/working/v10_periodic');O.mkdir(exist_ok=True,parents=True)
 def evaluate(stage):
  sh.eval();out=O/stage;out.mkdir(exist_ok=True);pr=[];metrics={}
  with torch.inference_mode():
   t,m=imgs(a);p,_,_=sh(t,m,False);metrics.update(dice=aggregate(dice(p,m),d['source'][a]),iou=aggregate(iou(p,m),d['source'][a]))
   for k,n in enumerate(names):
    mask=sh.decode(tt[k:k+1].repeat(8,1),z);hard=(mask>=.5).float();pr.append(hard)
    for j in range(8):Image.fromarray(hard[j,0].mul(255).byte().cpu().numpy()).save(out/f'prior_{k}_{j}.png')
   metrics['cross_category_iou']=float(np.mean([float(iou(pr[i],pr[j]).mean()) for i,j in itertools.combinations(range(4),2)]))
   metrics['within_category_iou']={n:float(np.mean([float(iou(pr[k][i:i+1],pr[k][j:j+1])[0]) for i,j in itertools.combinations(range(8),2)])) for k,n in enumerate(names)}
   metrics['foreground_by_class']={n:float(pr[k].mean()) for k,n in enumerate(names)}
   records=[]
   for g in q['render_proxies']:
    B=torch.tensor(g['basis'],dtype=torch.float32,device=dev)
    for j in range(2):
     mask=pr[3][j:j+1]
     try:e=extent(mask,*q['scale_px']['3'])
     except ValueError as ex:records.append(dict(proxy=g['id'],seed=j,status=str(ex)));continue
     alphas=[]
     for color,palette in [('red',[.85,.1,.12]),('blue',[.1,.24,.85])]:
      pal=torch.tensor([palette],device=dev);tex=tx(tt[3:4],mask,pal);bg=torch.full((3,),.045,device=dev)
      im,u,count,over=lattice(mask,tex,B,e,bg);alphas.append(u)
      # V9 two-instance comparator uses same mask, text, texture and latent; no claim of learned periodicity.
      pos=sp(torch.tensor([tok('motif belah ketupat layout baris horizontal')],device=dev))
      _,base=composite(mask,tex,pos,bg[None])
      Image.fromarray(im[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()).save(out/f"{g['id']}_{j}_{color}.png")
      records.append(dict(proxy=g['id'],seed=j,color=color,coverage=float((u>.5).float().mean()),two_instance_coverage=float((base>.5).float().mean()),overlap_proxy=over,candidate_instances=count,repeat_alpha_mae=repeat_mae(u,g['basis']),repeat_rgb_mae=repeat_mae(im,g['basis']),edge_gap=float((im[...,0]-im[...,-1]).abs().mean())))
     assert torch.equal(*alphas)
   metrics['geometry']=records;metrics['abstain_categories']=names[:3]
  return metrics
 before=evaluate('parent')
 def loss():
  ids=[]
  for k in range(4):
   x=f[d['cat'][f]==k];s=rng.choice(sorted(set(d['source'][x].tolist())));ids.append(rng.choice(x[d['source'][x]==s].tolist()))
  i=np.array(ids);t,m=imgs(i);cat=torch.from_numpy(d['cat'][i]).long().to(dev)
  return shape_objective(sh,t,m,cat,proto)+sep(sh,tt,proto,torch.randn(4,32,device=dev))
 sh.train();l=loss();assert torch.isfinite(l);l.backward()
 grad=sum(float(p.grad.square().sum()) for p in sh.parameters() if p.grad is not None)**.5;assert 0<grad<float('inf')
 if dry:
  assert len(before['geometry'])==8 and all('coverage' in x for x in before['geometry'])
  (O/'SMOKE.json').write_text(json.dumps(dict(status='PASS_REAL_DATA',optimizer_steps=0,grad=grad,metrics=before),indent=2));print('PASS',grad,[(x['proxy'],x['coverage'],x['two_instance_coverage'],x['overlap_proxy']) for x in before['geometry']]);return
 opt=torch.optim.AdamW(sh.parameters(),lr=1e-4);logs=[];start=time.monotonic()
 for step in range(1,201):
  opt.zero_grad(set_to_none=True);l=loss();assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(sh.parameters(),5,error_if_nonfinite=True);opt.step()
  if step%20==0:logs.append(dict(step=step,loss=float(l.detach())));print(logs[-1],flush=True)
 torch.save(dict(branch='shape',steps=200,seed=42,vocab=v,state=sh.state_dict(),parent_hashes={k:sha(root/f'parent_{k}.pt') for k in ('shape','layout','texture')}),O/'shape_step200.pt')
 after=evaluate('candidate')
 (O/'results.json').write_text(json.dumps(dict(status='COMPLETE_V10_DIAGNOSTIC',steps=200,seed=42,gpu=torch.cuda.get_device_name(),elapsed=time.monotonic()-start,before=before,after=after,logs=logs,scope='One seed, reused internal weak-mask audit, explicit geometry proxy only; no learned lattice or full GAN. No cultural expert evaluation.'),indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args();main(Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('components.npz')).parent,a.dry)
