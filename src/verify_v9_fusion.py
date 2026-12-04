"""V9 independent integrity, prior and fusion image audit. CPU only."""
from pathlib import Path
import sys,json,hashlib,math
import numpy as np,torch
from PIL import Image
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'07_PILOT_TRAINING/KAGGLE_KERNEL_V9_FUSION'))
import v9_fusion_bundle as b
P=R/'08_FULL_EXPERIMENT/V9_FUSION/v9_fusion';D=R/'07_PILOT_TRAINING/KAGGLE_V9_COMPONENTS_PRIVATE'
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
assert all(sha(D/k)==v for k,v in json.loads((D/'SHA256SUMS.json').read_text()).items())
d=dict(np.load(D/'components.npz'));v=json.loads((D/'vocab.json').read_text());n=len(v)+2
rep=json.loads((P/'results.json').read_text());assert rep['status']=='COMPLETE_V9_DIAGNOSTIC' and rep['steps']==400 and rep['seed']==42
logs=json.loads((P/'training.json').read_text());assert len(logs)==20 and all(math.isfinite(l['loss']) for l in logs)
torch.set_num_threads(2)
models={};cks={}
for name,cls in [('shape',b.V8Shape),('texture',b.V9Texture)]:
 f=P/f'{name}_step200.pt';c=torch.load(f,map_location='cpu',weights_only=True)
 assert c['branch']==name and c['steps']==200 and c['seed']==42 and c['vocab']==v
 for k in ('shape','layout'):assert c[f'parent_{k}_sha256']==sha(D/f'parent_{k}.pt')
 m=cls(n);m.load_state_dict(c['state'],strict=True);assert all(torch.isfinite(t).all() for t in c['state'].values());m.eval();models[name]=m
 assert [l['step'] for l in logs if l['branch']==name]==list(range(20,201,20))
 cks[name]=dict(bytes=f.stat().st_size,sha256=sha(f),strict_load=True)
sp=b.V8Layout(n);sp.load_state_dict(torch.load(D/'parent_layout.pt',map_location='cpu',weights_only=True)['state'],strict=True);sp.eval()
parent=b.V8Shape(n);parent.load_state_dict(torch.load(D/'parent_shape.pt',map_location='cpu',weights_only=True)['state'],strict=True);parent.eval()
fit=np.flatnonzero(d['split']==0);audit=np.flatnonzero(d['split']==1)
assert len(fit)==58 and len(set(d['source'][fit]))==18 and len(audit)==16 and len(set(d['source'][audit]))==4 and not set(d['source'][fit])&set(d['source'][audit])
def t(k,i):return torch.from_numpy(d[k][i])
txt=t('txt',audit).long();m=t('mask',audit).float().unsqueeze(1);rgb=t('rgb',audit).float().permute(0,3,1,2)/255
pal=(rgb*m).sum((2,3))/m.sum((2,3)).clamp_min(1)
names=['bunga','burung','roset','belah ketupat'];layouts=['baris horizontal','kisi diagonal']
def tok(s):
 a=[v[w] for w in s.split()];return a+[0]*(12-len(a))
zz=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)])
def readimg(f,shape,mode):
 a=np.asarray(Image.open(f).convert(mode));assert a.shape==shape;return a
out={}
with torch.inference_mode():
 tx=models['texture'](txt,m,pal);base=pal[:,:,None,None].expand_as(rgb)
 tm=b.aggregate(b.mae(tx,m,rgb),d['source'][audit]);bm=b.aggregate(b.mae(base,m,rgb),d['source'][audit])
 for stage,model,ref in [('parent',parent,rep['before']),('candidate',models['shape'],rep['after'])]:
  pred,_,_=model(txt,m,False);di=b.aggregate(b.dice(pred,m),d['source'][audit]);io=b.aggregate(b.iou(pred,m),d['source'][audit])
  assert abs(di-ref['dice'])<.005 and abs(io-ref['iou'])<.005
  pm=[];fm=[];empty=0;area=[];stats={};allm=[]
  for k,name in enumerate(names):
   tt=torch.tensor([tok('motif '+name)]*8);a=model.decode(tt,zz)>=.5;allm.append(a)
   saved=[]
   for j in range(8):
    im=readimg(P/stage/f'prior_{k}_{j}.png',(64,64),'L');assert set(np.unique(im))<={0,255}
    ss=torch.from_numpy((im>0).copy());pm.append(float((ss==a[j,0]).float().mean()));saved.append(ss)
   for l,layout in enumerate(layouts):
    pos=sp(torch.tensor([tok('motif '+name+' layout '+layout)]*2));mask=a[:2].float();bg=torch.full((2,3),.045)
    for color,pal0 in [('merah',[.85,.1,.12]),('biru',[.1,.24,.85])]:
     texture=torch.tensor([pal0]*2)[:,:,None,None].expand(2,3,64,64)
     im,alpha=b.composite(mask,texture,pos,bg)
     for j in range(2):
      ar=readimg(P/stage/f'fusion_{k}_{l}_{color}_{j}.png',(128,128,3),'RGB')
      expected=im[j].permute(1,2,0).mul(255).round().byte().numpy()
      fm.append(float(np.mean(np.abs(ar.astype(float)-expected.astype(float))<=1)))
      frac=float((alpha[j]>.5).float().mean());area.append(frac);empty+=int(frac==0)
   stats[name]=ref['prior'][name]
  assert len(pm)==32 and len(fm)==32
  out[stage]=dict(dice=di,iou=io,prior_count=32,fusion_count=32,prior_min_pixel_agreement=min(pm),fusion_min_channel_agreement_within_1=min(fm),empty_composite_count=empty,mean_composite_foreground=float(np.mean(area)),prior=stats,cross_category_iou=ref['cross_category_iou'])
  assert min(pm)>.99 and min(fm)>.99
 assert abs(tm-rep['after']['texture_mae'])<.005 and abs(bm-rep['after']['palette_mae'])<.005
out['checkpoints']=cks;out['texture']=dict(mae=tm,palette_mae=bm);out['scope']='Repeated internal audit, weak masks; prior-only and flat-palette composite diagnostics, no official held-out or cultural evaluation.'
(P/'V9_INTEGRITY_AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
