"""Supplementary frozen inference: latent gain stress test, no model modification."""
from pathlib import Path
import json,hashlib,sys,itertools
import numpy as np
import torch
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';Z=P/'ABSE_FACTORIAL_PILOT_20261210';T=P/'KAGGLE_ABSE_FACTORIAL_OUTPUT/abse_factorial';O=P/'ABSE_ATTRIBUTE_SENSITIVITY_20261210'
sys.path[:0]=[str(Z),str(S)]
from run_abse_factorial import inputs,texts
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,make_vocab
from independent_rgb_evaluator import tv,structure
torch.set_num_threads(4)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
audit=read(O/'ATTRIBUTE_SENSITIVITY_AUDIT.json');dev=read(S/'DEVELOPMENT_PRIVATE.json');train=read(S/'POOLED_TRAIN_PRIVATE.json')+read(S/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json')
vocab=make_vocab(texts(train,torch.tensor([[100,0,0]]*len(train))));bv=dict(vocab)
for k in ('merah','hijau','biru'):
 for n in range(101):bv[k+str(n)]=len(bv)+2
cats=('flora','fauna','dekoratif','geometris')
idx=[i for k in cats for i in [j for j,x in enumerate(dev) if x['category']==k and x['palette_edit_eligible']][:2]]
assert len(idx)==8
rows=[dev[i] for i in idx];p=torch.tensor([x['target_palette_percent'] for x in rows]);ids,bi,role=inputs(rows,p,vocab,bv)
noise=torch.stack([torch.randn(100,generator=torch.Generator().manual_seed(n)) for n in (42,123,2025,3407)])
target=p.numpy()[:,None,:]/100;edit=target[..., [2,0,1]]
def diversity(a):
 u=a.astype(np.float64)/255
 return float(np.mean([np.abs(u[:,i]-u[:,j]).mean() for i,j in itertools.combinations(range(4),2)]))
rec=[]
for cell in ('T0','T1','T2','T3'):
 f=T/cell/'checkpoint_300.pt';assert sha(f)==read(T/cell/'RUN_LOG.json')['checkpoints'][f.name]
 q=torch.load(f,map_location='cpu',weights_only=False);E=RoleSemanticStudent(584).eval();G=Generator().eval();E.load_state_dict(q['E']);G.load_state_dict(q['G'])
 with torch.inference_mode():
  c=E(bi if cell in ('T1','T3') else ids,role,True)
  for scale in (1.,2.,4.):
   y=[]
   for j in range(0,16,2):
    out=G(noise.repeat(2,1)*scale,c[j:j+2].repeat_interleave(4,0))
    y.append(((out+1)*127.5).round().clamp(0,255).byte().numpy().reshape(2,4,3,128,128))
   a,b=np.concatenate(y).reshape(2,8,4,3,128,128);correct=.5*(tv(a,target)+tv(b,edit));wrong=.5*(tv(a,edit)+tv(b,target))
   v={'cell':cell,'latent_scale':scale,'palette_error':float(correct.mean()),'swap_margin':float((wrong-correct).mean()),'diversity':.5*(diversity(a)+diversity(b)),'structure_error':float(structure(a,b).mean())};rec.append(v)
   print('LATENT_PROBE',v,flush=True)
   if cell=='T3':
    im=Image.new('RGB',(600,620),'white');dr=ImageDraw.Draw(im);dr.text((10,10),f'T3 | latent scale {scale} | same prompt across noise',fill='black')
    for j,n in enumerate((42,123,2025,3407)):dr.text((70+j*132,33),str(n),fill='black')
    for i,k in enumerate(cats):
     dr.text((5,54+i*140+55),k,fill='black')
     for j in range(4):im.paste(Image.fromarray(a[2*i,j].transpose(1,2,0)),(65+j*132,54+i*140))
    im.save(O/f'T3_LATENT_SCALE_{int(scale)}.jpg',quality=94)
 del E,G,q
result={'status':'COMPLETE_EXPLORATORY_LATENT_GAIN_PROBE','records':rec,'generated_images':768,'source_count':8,'source_selection':'First two eligible development sources per class; fixed prior noise seeds. Not whole development set.','limitations':'Posthoc inference stress test, scale 2 and 4 are out-of-training-distribution latent inputs. No evidence of learned improvement or acceptable morphology from diversity alone. No test access or optimizer steps.'}
(O/'LATENT_GAIN_PROBE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
