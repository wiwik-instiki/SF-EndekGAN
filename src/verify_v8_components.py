"""V8 post-training integrity and independent prior-only probe audit. CPU inference only."""
from pathlib import Path
import sys,json,hashlib,math
import numpy as np,torch
from PIL import Image
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'07_PILOT_TRAINING/KAGGLE_KERNEL_V8_COMPONENTS'))
import v8_components_bundle as b
P=R/'08_FULL_EXPERIMENT/V8_COMPONENTS/v8_components'
D=R/'07_PILOT_TRAINING/KAGGLE_V8_COMPONENTS_PRIVATE'
torch.set_num_threads(2)
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
assert all(sha(D/k)==v for k,v in json.loads((D/'SHA256SUMS.json').read_text()).items())
d=dict(np.load(D/'components.npz'));vocab=json.loads((D/'vocab.json').read_text())
v7=dict(np.load(R/'07_PILOT_TRAINING/KAGGLE_V7_COMPONENTS_PRIVATE/components.npz'))
assert all(np.array_equal(d[k][:len(v)],v) for k,v in v7.items())
out={}
for config in ('matched','expanded'):
 p=P/config;report=json.loads((p/'results.json').read_text());logs=json.loads((p/'training.json').read_text())
 assert report['status']=='COMPLETE_COMPONENT_DIAGNOSTIC' and report['config']==config and report['steps_per_branch']==200 and report['seed']==42
 assert len(logs)==30 and all(math.isfinite(l['loss']) for l in logs)
 models={};ck={}
 for n,cls in [('shape',b.V8Shape),('layout',b.V8Layout),('texture',b.V8Texture)]:
  f=p/f'{n}_step200.pt';c=torch.load(f,map_location='cpu',weights_only=True)
  assert c['branch']==n and c['steps']==200 and c['seed']==42 and c['config']==config and c['vocab']==vocab
  m=cls(len(vocab)+2);m.load_state_dict(c['state'],strict=True);assert all(torch.isfinite(x).all() for x in c['state'].values());m.eval();models[n]=m
  assert [l['step'] for l in logs if l['branch']==n]==list(range(20,201,20))
  ck[n]=dict(bytes=f.stat().st_size,sha256=sha(f),strict_load_verified=True)
 fit=np.flatnonzero(d['split']==0);audit=np.flatnonzero(d['split']==1)
 pf=np.flatnonzero(d['pair_split']==0);pa=np.flatnonzero(d['pair_split']==1)
 if config=='matched':fit=fit[d['new_shape'][fit]==0];pf=pf[d['new_pair'][pf]==0]
 assert len(fit)==report['fit_targets'] and len(pf)==report['fit_pairs'] and len(set(d['source'][fit]))==report['fit_sources']
 assert len(audit)==16 and len(set(d['source'][audit]))==4 and len(pa)==18
 assert not set(d['source'][fit])&set(d['source'][audit])
 def t(k,i):return torch.from_numpy(d[k][i])
 def imgs(i):return t('txt',i).long(),t('mask',i).float().unsqueeze(1),t('rgb',i).float().permute(0,3,1,2)/255
 with torch.inference_mode():
  txt,m,r=imgs(audit);pred,_,_=models['shape'](txt,m,False)
  tx,_=models['texture'](txt,m,r);pp=models['layout'](t('pair_txt',pa).long());target=t('pair_target',pa).float()
  metrics=dict(dice=b.aggregate(b.dice(pred,m),d['source'][audit]),iou=b.aggregate(b.iou(pred,m),d['source'][audit]),mae=b.aggregate(b.mae(tx,m,r),d['source'][audit]),rmse=b.aggregate(((pp[:,:,:2]-target[:,:,:2]).square().mean((1,2))).sqrt()*64,d['pair_source'][pa]))
  g=report['metrics'];ref=dict(dice=g['shape']['audit_source_macro_dice'],iou=g['shape']['audit_source_macro_iou'],mae=g['texture']['audit_source_macro_masked_mae'],rmse=g['layout']['audit_source_macro_center_rmse_px'])
  delta={k:abs(metrics[k]-ref[k]) for k in metrics}
  zz=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)])
  matches=[];actual_masks=[]
  for k,name in enumerate(['bunga','burung','roset','belah ketupat']):
   ids=[vocab[w] for w in ['motif']+name.split()];tt=torch.tensor([ids+[0]*(12-len(ids))]*8)
   actual=models['shape'].decode(tt,zz)>=.5
   for j in range(8):
    im=np.asarray(Image.open(p/f'prior_{k}_{j}.png').convert('L'));assert im.shape==(64,64) and set(np.unique(im))<={0,255}
    saved=torch.from_numpy((im>0).copy()).reshape(1,1,64,64)
    matches.append(float((actual[j:j+1]==saved).float().mean()));actual_masks.append(saved)
  assert len(matches)==32 and min(matches)>.99
  assert max(delta.values())<.005
 out[config]=dict(checkpoints=ck,log_rows=30,prior_samples=32,minimum_cpu_gpu_prior_pixel_agreement=min(matches),cpu_metrics=metrics,cpu_gpu_absolute_differences=delta,metrics=report['metrics'])
(P/'V8_INTEGRITY_AUDIT.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:{n:v[n] for n in ('log_rows','prior_samples','minimum_cpu_gpu_prior_pixel_agreement','cpu_metrics','cpu_gpu_absolute_differences')} for k,v in out.items()},indent=2))
