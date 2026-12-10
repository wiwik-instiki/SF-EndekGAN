"""Frozen CPU audit of ABSE attributes, noise, and loss gradients; no optimizer."""
from pathlib import Path
import json,hashlib,sys,itertools,collections,math
import numpy as np
import torch
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';Z=P/'ABSE_FACTORIAL_PILOT_20261210';T=P/'KAGGLE_ABSE_FACTORIAL_OUTPUT/abse_factorial';O=P/'ABSE_ATTRIBUTE_SENSITIVITY_20261210';O.mkdir(exist_ok=True)
sys.path[:0]=[str(Z),str(S)]
from run_abse_factorial import prepare,inputs,mask,ClassAwareSampler,CELLS
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,make_vocab,tokenize,prompt,palette_phrase,g_objective,cycle,hard_palette
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def val(x):return float(x.detach())
def rms(x):return val(x.square().mean().sqrt())
def rank(x):
 s=torch.linalg.svdvals(x-x.mean(0));p=s.square()/s.square().sum().clamp_min(1e-30);return val((-p*p.clamp_min(1e-30).log()).sum().exp())
ct=read(Z/'ABSE_CONTRACT.json');identity=sha(Z/'ABSE_CONTRACT.json');assert identity==read(T/'COMPARISON_RECEIPT.json')['identity'] and sha(Z/'run_abse_factorial.py')==ct['runner_sha256']
data=prepare(R,S);rows,dev,x,v,e,ids,bids,roles,dv,de,di,db,dr,bv=data
vocab={k:i for k,i in bv.items() if i<281};assert len(vocab)==279
cats=('flora','fauna','dekoratif','geometris')
# Choose observed training morphology phrases with exactly equal token count, fixed rule before inference.
m=[]
for n in (4,5,3,6,7,8):
 opts=[collections.Counter(r['verified_morphology'] for r in rows if r['category']==k and len(tokenize(r['verified_morphology']))==n) for k in cats]
 if all(opts):
  m=[sorted(q,key=lambda k:(-q[k],k))[0] for q in opts]
  if len(set(m))==4:break
assert len(m)==4 and len(set(m))==4 and len(set(map(lambda s:len(tokenize(s)),m)))==1
layouts=['kisi diagonal rapat','pita horizontal rapat','baris vertikal berselang']
assert all(any(r['verified_layout']==l for r in rows) for l in layouts)
# Select most frequent eligible integer palette for which all cyclic token values have >=3 training exposures.
vlist=[tuple(map(int,p)) for p in v.tolist()];counts=[collections.Counter(p[i] for p in vlist+[tuple((p[2],p[0],p[1])) for p in vlist]) for i in range(3)]
def cycles(p):return [p,(p[2],p[0],p[1]),(p[1],p[2],p[0])]
pool=collections.Counter(p for p,ok in zip(vlist,e.tolist()) if ok and sum(abs(a-b) for a,b in zip(p,cycles(p)[1]))>=40 and min(counts[i][q[i]] for q in cycles(p) for i in range(3))>=3)
assert pool
palette=sorted(pool,key=lambda p:(-pool[p],p))[0];palettes=cycles(palette)
grid=[dict(verified_morphology=mm,verified_layout=ll) for mm,ll,pp in itertools.product(m,layouts,palettes)]
gp=torch.tensor([pp for mm,ll,pp in itertools.product(m,layouts,palettes)])
gi,gb,gr=inputs(grid,gp,vocab,bv);gi,gb,gr=gi[:36],gb[:36],gr[:36]
assert not gi.eq(1).any() and not gb.eq(1).any()
noise_ids=[42,123,2025,3407];noise=torch.stack([torch.randn(100,generator=torch.Generator().manual_seed(i)) for i in noise_ids])
# Axis contrasts pair all levels while holding every other factor fixed.
def pairs(a,axis,fn):
 b=a.movedim(axis,0);return float(np.mean([fn(b[i],b[j]) for i,j in itertools.combinations(range(len(b)),2)]))
def l1(a,b):return val((a-b).abs().mean()/2)
def ed(a,b):return val(((a-b).norm(dim=-1)/((a.norm(dim=-1)+b.norm(dim=-1))/2).clamp_min(1e-9)).mean())
def edges(a):
 dx=torch.linalg.vector_norm(torch.diff(a,dim=-1),dim=-3)/math.sqrt(12)
 dy=torch.linalg.vector_norm(torch.diff(a,dim=-2),dim=-3)/math.sqrt(12)
 return torch.cat((dx.flatten(-2),dy.flatten(-2)),dim=-1)
def dist(a,b):return val((a-b).abs().mean())
def palette_dist(a,b):return val(.5*(a-b).abs().sum(-1).mean())
# Fixed actual training minibatch, same class-aware sampler and shared z, all models.
sa=ClassAwareSampler(rows,seed=42);bi=sa.next();bids_ix=bi+[j+300 for j in bi];bcats=[rows[j]['category'] for j in bi];bp=v[bi];be=e[bi];zz=torch.randn(8,100,generator=torch.Generator().manual_seed(42));zz=torch.cat((zz,zz))
design={'morphology_phrases':dict(zip(cats,m)),'morphology_token_count':len(tokenize(m[0])),'layout_phrases':layouts,'layout_token_count':3,'palette_triplets':palettes,'minimum_training_token_support':min(counts[i][q[i]] for q in palettes for i in range(3)),'noise_ids':noise_ids,'grid_shape':[4,3,3,4],'grad_batch_categories':bcats,'grad_batch_eligible':int(be.sum()),'scope':'Synthetic cross-product of observed training phrases and observed palette plus cyclic variants. Fixed all other attributes for each contrast; combinations need not occur in real textiles. No development/test pixel use in grid. Gradient probe on one fixed training minibatch. Labels provisional.'}
put(O/'CONTROLLED_INTERVENTION_DESIGN.json',design)
records=[]
for cell,(bound,aware) in CELLS.items():
 log=read(T/cell/'RUN_LOG.json')
 for step in (100,200,300):
  f=T/cell/f'checkpoint_{step:03d}.pt';h=sha(f);assert h==log['checkpoints'][f.name]
  q=torch.load(f,map_location='cpu',weights_only=False);assert q['identity']==identity and q['step']==step and q['cell']==cell
  E=RoleSemanticStudent(584).eval();G=Generator().eval();D=Discriminator().eval()
  for name,model in [('E',E),('G',G),('D',D)]:
   model.load_state_dict(q[name]);model.requires_grad_(False);assert all(torch.isfinite(w).all() for w in model.state_dict().values())
  with torch.no_grad():
   c=E(gb if bound else gi,gr,True);C=c.reshape(4,3,3,128)
   batches=[]
   for i in range(0,36,2):
    batches.append(G(noise.repeat(min(2,36-i),1),c[i:i+2].repeat_interleave(4,dim=0)))
   y=torch.cat(batches).reshape(4,3,3,4,3,128,128);assert torch.isfinite(y).all()
   edg=edges(y);pal,cov=hard_palette(y.reshape(-1,3,128,128));pal=pal.reshape(4,3,3,4,3)
   attrs=('morphology','layout','palette','noise')
   sensitivity={name:{'pixel_l1':pairs(y,axis,l1),'edge_map_l1':pairs(edg,axis,dist),'output_palette_tv':pairs(pal,axis,palette_dist)} for axis,name in enumerate(attrs)}
   for axis,name in enumerate(attrs[:3]):sensitivity[name]['embedding_relative_l2']=pairs(C,axis,ed)
   # Exact channel permutation alignment isolates non-equivariant change beyond recoloring.
   eq=[]
   for j in range(3):eq.append(l1(y[:,:, (j+1)%3],y[:,:,j,:,[2,0,1],:,:]))
   # Avoid conflating color response with morphology: edge distances are channel-permutation invariant.
   fc=G.fc.weight;fc_z=noise@fc[:,:100].T;fc_c=c@fc[:,100:].T
   centered_c=fc_c-fc_c.mean(0);centered_z=fc_z-fc_z.mean(0)
   fc_stats={'condition_centered_rms':rms(centered_c),'noise_centered_rms':rms(centered_z),'condition_to_noise_centered_rms':rms(centered_c)/max(rms(centered_z),1e-12),'condition_norm_mean':val(c.norm(dim=1).mean()),'embedding_effective_rank':rank(c),'fc_condition_weight_rms':rms(fc[:,100:]),'fc_noise_weight_rms':rms(fc[:,:100])}
   if step==300:
    # Actual fixed grid: same layout, first noise, rows morphology, columns palette.
    im=Image.new('RGB',(520,620),'white');drw=ImageDraw.Draw(im);drw.text((8,8),cell+' | fixed layout / noise 42',fill='black')
    for j,p in enumerate(palettes):drw.text((88+j*144,32),str(p),fill='black')
    for i,k in enumerate(cats):
     drw.text((5,54+i*140+55),k,fill='black')
     for j in range(3):
      a=((y[i,0,j,0]+1)*127.5).round().clamp(0,255).byte().permute(1,2,0).numpy();im.paste(Image.fromarray(a),(80+j*144,54+i*140))
    im.save(O/f'{cell}_FIXED_LAYOUT_NOISE.jpg',quality=95)
  # Role-specific local gradient probe. Freeze weights, capture embedding activations only.
  activ=[]
  def hook(m,inp,out):
   a=out.detach().requires_grad_(True);activ.append(a);return a
  handle=E.emb.register_forward_hook(hook)
  c=E((bids if bound else ids)[bids_ix],roles[bids_ix],True);handle.remove();z=zz.clone().requires_grad_(True);fake=G(z,c)
  allowed=mask(bcats,bp,be,aware);loss,parts=g_objective(D,fake,c,allowed,bp.float()/100,be,'D')
  allterms={**parts,'total':loss};grad={}
  for key,t in allterms.items():
   ga,gc,gz=torch.autograd.grad(t,(activ[0],c,z),retain_graph=True)
   assert all(torch.isfinite(a).all() for a in (ga,gc,gz))
   role_stats={}
   for j,name in enumerate(attrs[:3],1):
    gm=ga[roles[bids_ix]==j];role_stats[name]={'per_coordinate_rms':rms(gm),'l2':val(gm.norm()),'tokens':gm.shape[0]}
   grad[key]={'loss':val(t),'condition_gradient_l2':val(gc.norm()),'noise_gradient_l2':val(gz.norm()),'role_gradients':role_stats}
  rec={'cell':cell,'step':step,'checkpoint_sha256':h,'sensitivity':sensitivity,'cyclic_rgb_equivariance_pixel_l1':float(np.mean(eq)),'fc':fc_stats,'gradient_probe':grad,'gradient_scope':'Frozen G/D/E evaluation mode, one fixed paired training batch; role gradient w.r.t. token activation (per-coordinate RMS), not optimizer contributions or causal proof.'}
  records.append(rec);put(O/'AUDIT_PROGRESS.json',{'completed':len(records),'records':records})
  print('AUDITED',cell,step,json.dumps({k:round(v['pixel_l1'],7) for k,v in sensitivity.items()}),flush=True)
  del E,G,D,q,y,edg,c,fake,activ,ga,gc,gz,loss,parts,allterms
assert len(records)==12
out={'status':'COMPLETE_FROZEN_CPU_AUDIT','contract_sha256':identity,'checkpoints':12,'generated_grid_images':12*144,'optimizer_steps':0,'architecture_changed':False,'test_accessed':False,'design':design,'records':records,'limitations':['One seed and synthetic cross-product of observed training phrases; not independent semantic evaluation. Pixel and RGB edge map differences are sensitivity proxies, not morphology correctness. Layout and morphology phrases have equal token length within each factor.','Gradient RMS measured in one batch and eval mode; relative gradients do not establish causal imbalance. FC contributions are preactivation centered variation, not direct output attribution.','No optimization or checkpoint modification; input palettes are limited to three cyclic variants, generalization not established.']}
put(O/'ATTRIBUTE_SENSITIVITY_AUDIT.json',out);print('COMPLETE',len(records),flush=True)
