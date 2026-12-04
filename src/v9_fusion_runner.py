"""V9 selective fusion diagnostic. Frozen spatial parent; fresh texture decoder; separate shape fine-tune."""
from pathlib import Path
import argparse,json,hashlib,random,time
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from PIL import Image,ImageDraw
class V9Texture(nn.Module):
 def __init__(self,v):
  super().__init__();self.text=TextCondition(v,24)
  self.cond=nn.Linear(27,16)
  self.net=nn.Sequential(nn.Conv2d(19,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,3,3,padding=1),nn.Tanh())
  nn.init.zeros_(self.net[-2].weight);nn.init.zeros_(self.net[-2].bias)
 def forward(self,t,m,pal):
  b=len(t);c=self.cond(torch.cat([self.text(t),pal],1))[:,:,None,None].expand(b,16,64,64)
  xx=torch.linspace(-1,1,64,device=m.device);y,x=torch.meshgrid(xx,xx,indexing='ij');xy=torch.stack([x,y])[None].expand(b,2,64,64)
  residual=self.net(torch.cat([m,xy,c],1));residual=residual-(residual*m).sum((2,3),keepdim=True)/m.sum((2,3),keepdim=True).clamp_min(1)
  return (pal[:,:,None,None]+.10*residual).clamp(0,1)
def v9_shape_loss(model,t,m,cat,proto):
 # Preserve V8 posterior objective and train sampled prior directly.
 loss=shape_objective(model,t,m,cat,proto)
 # best-of-four for each source: one prior sample must cover target; avoid forcing all latents to identical targets.
 tt=t.repeat_interleave(4,0);z=torch.randn(len(tt),32,device=t.device)
 q=model.decode(tt,z).reshape(len(t),4,1,64,64);target=m[:,None]
 diceerr=1-(2*(q*target).sum((2,3,4))+1)/((q+target).sum((2,3,4))+1)
 coarseq=F.avg_pool2d(q.flatten(0,1),4).reshape(len(t),4,-1)
 # Upper bound on pairwise similarity via coarse L1 margin. Still susceptible to nonsemantic variation.
 distances=torch.stack([(coarseq[:,i]-coarseq[:,j]).abs().mean(1) for i in range(4) for j in range(i+1,4)],1)
 return loss+1.5*diceerr.min(1).values.mean()+2*F.relu(.07-distances).mean()
def composite(shape,texture,placement,bg):
 b=len(shape);p=placement.reshape(-1,4);c=p[:,:2];s=p[:,2:].clamp_min(.05);zero=torch.zeros_like(s[:,0])
 theta=torch.stack([1/s[:,0],zero,-c[:,0]/s[:,0],zero,1/s[:,1],-c[:,1]/s[:,1]],1).reshape(-1,2,3)
 grid=F.affine_grid(theta,(b*2,1,128,128),align_corners=False)
 alpha=F.grid_sample(shape.repeat_interleave(2,0),grid,align_corners=False).reshape(b,2,1,128,128)
 colors=F.grid_sample((shape*texture).repeat_interleave(2,0),grid,align_corners=False).reshape(b,2,3,128,128)
 canvas=bg[:,:,None,None].expand(b,3,128,128)
 for i in range(2):canvas=canvas*(1-alpha[:,i])+colors[:,i]
 return canvas,1-(1-alpha[:,0])*(1-alpha[:,1])
def main(root,dry):
 def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
 assert all(sha(root/k)==v for k,v in json.loads((root/'SHA256SUMS.json').read_text()).items())
 d=dict(np.load(root/'components.npz'));vocab=json.loads((root/'vocab.json').read_text());v=len(vocab)+2
 dev='cpu' if dry else 'cuda'
 if dry:torch.set_num_threads(2)
 else:assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
 torch.manual_seed(42);rng=random.Random(42)
 sh=V8Shape(v).to(dev);sp=V8Layout(v).to(dev);tx=V9Texture(v).to(dev)
 for n,m,config in [('shape',sh,'expanded'),('layout',sp,'matched')]:
  c=torch.load(root/f'parent_{n}.pt',map_location='cpu',weights_only=True);assert c['config']==config and c['branch']==n and c['seed']==42 and c['steps']==200 and c['vocab']==vocab
  m.load_state_dict(c['state'],strict=True)
 sp.eval().requires_grad_(False)
 fit=np.flatnonzero(d['split']==0);audit=np.flatnonzero(d['split']==1)
 assert not set(d['source'][fit])&set(d['source'][audit])
 def t(k,i):return torch.from_numpy(d[k][i]).to(dev)
 def imgs(i):return t('txt',i).long(),t('mask',i).float().unsqueeze(1),t('rgb',i).float().permute(0,3,1,2)/255
 _,fm,_=imgs(fit)
 proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][fit]==k)&(d['source'][fit]==i))]).mean(0) for i in np.unique(d['source'][fit][d['cat'][fit]==k])]).mean(0) for k in range(4)])
 def batch():
  ids=[]
  for k in range(4):
   a=fit[d['cat'][fit]==k];s=rng.choice(sorted(set(d['source'][a].tolist())));ids.append(rng.choice(a[d['source'][a]==s].tolist()))
  return np.array(ids)
 def pal(m,r):return (r*m).sum((2,3))/m.sum((2,3)).clamp_min(1)
 def loss(n):
  i=batch();txt,m,r=imgs(i)
  if n=='shape':return v9_shape_loss(sh,txt,m,t('cat',i).long(),proto)
  p=tx(txt,m,pal(m,r));return texture_objective(p,m,r)
 names=['bunga','burung','roset','belah ketupat'];layouts=['baris horizontal','kisi diagonal']
 def tok(s):
  w=[vocab[x] for x in s.split()];return w+[0]*(12-len(w))
 O=Path(__file__).parent/'V9_DRY_PRIVATE' if dry else Path('/kaggle/working/v9_fusion')
 O.mkdir(exist_ok=True,parents=True)
 def eval_stage(label):
  sh.eval();tx.eval();result={};out=O/label;out.mkdir(exist_ok=True)
  with torch.inference_mode():
   txt,m,r=imgs(audit);p,_,_=sh(txt,m,False);rgb=tx(txt,m,pal(m,r));base=pal(m,r)[:,:,None,None].expand_as(r)
   result.update(dice=aggregate(dice(p,m),d['source'][audit]),iou=aggregate(iou(p,m),d['source'][audit]),texture_mae=aggregate(mae(rgb,m,r),d['source'][audit]),palette_mae=aggregate(mae(base,m,r),d['source'][audit]))
   zz=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
   panels=Image.new('RGB',(640,360),'white');pen=ImageDraw.Draw(panels);prior={};aa=[]
   for k,name in enumerate(names):
    tt=torch.tensor([tok('motif '+name)]*8,device=dev);soft=sh.decode(tt,zz);a=soft>=.5;aa.append(a)
    near=fm[np.flatnonzero(d['cat'][fit]==k)]
    pairs=[float(iou(soft[i:i+1],soft[j:j+1])[0]) for i in range(8) for j in range(i+1,8)]
    nearest=[float(iou(soft[j:j+1].expand_as(near),near).max()) for j in range(8)]
    prior[name]=dict(mean_pairwise_iou=float(np.mean(pairs)),mean_nearest_fit_iou=float(np.mean(nearest)),empty=int((a.sum((1,2,3))==0).sum()),foreground_fraction=float(a.float().mean()))
    for j in range(8):
     im=Image.fromarray(a[j,0].byte().cpu().numpy()*255);im.save(out/f'prior_{k}_{j}.png');panels.paste(im.convert('RGB'),(j*80,k*90+18));pen.text((j*80,k*90),f'{name[:7]} {j}',fill='black')
   panels.save(out/'PRIOR_ONLY_REVIEW.png');result['prior']=prior;result['cross_category_iou']=float(np.mean([float(iou(aa[i].float(),aa[j].float()).mean()) for i in range(4) for j in range(i+1,4)]))
   # 16 prompts x 2 seeds; use frozen matched layout, explicit palette; no source masks at inference.
   sheet=Image.new('RGB',(8*138,4*150),'white');pen=ImageDraw.Draw(sheet);n=0
   for k,name in enumerate(names):
    tt=torch.tensor([tok('motif '+name)]*2,device=dev);mask=sh.decode(tt,zz[:2]);mask=(mask>=.5).float()
    for l,layout in enumerate(layouts):
     lt=torch.tensor([tok('motif '+name+' layout '+layout)]*2,device=dev);pos=sp(lt);bg=torch.full((2,3),.045,device=dev)
     masks=[]
     for color,pal0 in [('merah',[.85,.1,.12]),('biru',[.1,.24,.85])]:
      palette=torch.tensor([pal0]*2,device=dev)
      # Deployment fallback stays flat until texture gate passes. Texture candidate evaluated separately.
      texture=palette[:,:,None,None].expand(2,3,64,64);im,alpha=composite(mask,texture,pos,bg);masks.append(alpha)
      for j in range(2):
       img=Image.fromarray(im[j].permute(1,2,0).mul(255).round().byte().cpu().numpy());img.save(out/f'fusion_{k}_{l}_{color}_{j}.png')
       x=n%8*138;y=n//8*150;sheet.paste(img,(x,y+18));pen.text((x,y),f'{name[:5]} {l} {color[0]} {j}',fill='black');n+=1
     assert torch.equal(*masks)
   assert n==32;sheet.save(out/'FUSION_REVIEW.png')
  return result
 if dry:
  q={}
  for n,m in [('shape',sh),('texture',tx)]:
   m.train();l=loss(n);l.backward();g=sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None)**.5
   assert torch.isfinite(l) and 0<g<float('inf');q[n]=dict(loss=float(l.detach()),gradient_norm=g,params=sum(p.numel() for p in m.parameters()))
  q['frozen_layout']=True;q['optimizer_steps']=0;q['parent_fusion']=eval_stage('parent')
  (O/'SMOKE.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2));return
 start=time.monotonic();before=eval_stage('parent');logs=[]
 for n,m in [('shape',sh),('texture',tx)]:
  opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=1e-4 if n=='shape' else 3e-4);m.train()
  for step in range(1,201):
   opt.zero_grad(set_to_none=True);l=loss(n);assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   if step%20==0:logs.append(dict(branch=n,step=step,loss=float(l.detach())));print(logs[-1],flush=True)
  torch.save(dict(branch=n,steps=200,seed=42,state=m.state_dict(),vocab=vocab,parent_shape_sha256=sha(root/'parent_shape.pt'),parent_layout_sha256=sha(root/'parent_layout.pt')),O/f'{n}_step200.pt')
 after=eval_stage('candidate')
 (O/'training.json').write_text(json.dumps(logs,indent=2));(O/'results.json').write_text(json.dumps(dict(status='COMPLETE_V9_DIAGNOSTIC',before=before,after=after,steps=400,seed=42,device=torch.cuda.get_device_name(),elapsed_seconds=time.monotonic()-start,qc=json.loads((root/'qc.json').read_text()),scope='Exploratory parent-vs-candidate; no full GAN, no expert or official heldout. Explicit flat palette fusion; shape fine-tuning bundled with new weak targets. Texture no real crop at generation, real target palette supplied only for audit reconstruction.'),indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args();main(Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('components.npz')).parent,a.dry)
