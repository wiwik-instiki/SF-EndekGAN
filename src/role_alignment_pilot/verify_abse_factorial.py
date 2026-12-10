from pathlib import Path
import hashlib,json,sys,zipfile,io,math
import numpy as np
from PIL import Image,ImageDraw,ImageOps
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';O=P/'KAGGLE_ABSE_FACTORIAL_OUTPUT';T=O/'abse_factorial';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';Z=P/'ABSE_FACTORIAL_PILOT_20261210'
sys.path.insert(0,str(S));from independent_rgb_evaluator import score,tv
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def put(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
c=read(Z/'ABSE_CONTRACT.json');r=read(T/'COMPARISON_RECEIPT.json');l=read(T/'LEDGER.json');dl=read(O/'DOWNLOAD_VERIFICATION.json');identity=sha(Z/'ABSE_CONTRACT.json')
assert identity==r['identity']==l['identity'] and l['updates']==r['updates']==1200 and l['completed']==dict.fromkeys(('T0','T1','T2','T3'),300)
assert dl['remote_files']==34 and dl['binary_hashes_verified']==24
for n,h in dl['files'].items():assert sha(O/n)==h['sha256'] and (O/n).stat().st_size==h['bytes']
parent=read(S/'AUXILIARY_COMPARISON_CONTRACT.json')
assert sha(S/'DEVELOPMENT_PRIVATE.json')==parent['manifest_sha256']['DEVELOPMENT_PRIVATE.json'] and sha(S/'independent_rgb_evaluator.py')==parent['code_sha256']['independent_rgb_evaluator.py']
dev=read(S/'DEVELOPMENT_PRIVATE.json');p=np.array([x['target_palette_percent'] for x in dev]);e=np.array([x['palette_edit_eligible'] for x in dev],dtype=bool);assert len(dev)==37 and e.sum()==36
cells=('T0','T1','T2','T3');xx=[];yy=[];diag={};count=0;delta=0;idx=[next(i for i,x in enumerate(dev) if x['category']==k) for k in ('flora','fauna','dekoratif','geometris')];panels={}
for t in cells:
 f=T/t;q=read(f/'RUN_LOG.json');cr=read(f/'CHECKPOINT_RECEIPT.json');assert q['identity']==cr['identity']==identity and q['cell']==cr['cell']==t and q['step']==cr['step']==300 and q['coverage']==cr['coverage']==300
 assert [h['step'] for h in q['history']]==list(range(1,301)) and all(math.isfinite(v) for h in q['history'] for v in h.values())
 assert set(q['checkpoints'])=={'LATEST.pt','checkpoint_100.pt','checkpoint_200.pt','checkpoint_300.pt'} and all(sha(f/n)==h for n,h in q['checkpoints'].items()) and q['checkpoints']['LATEST.pt']==cr['sha256']==q['checkpoints']['checkpoint_300.pt']
 assert sha(f/'GENERATED_PRIVATE.npz')==q['npz_sha256'] and sha(f/'GENERATED_PNG_PRIVATE.zip')==q['png_sha256']
 with np.load(f/'GENERATED_PRIVATE.npz',allow_pickle=False) as z,zipfile.ZipFile(f/'GENERATED_PNG_PRIVATE.zip') as zz:
  a,b=z['original'],z['edited'];assert a.shape==b.shape==(37,4,3,128,128) and a.dtype==b.dtype==np.uint8
  assert z['source_ids'].tolist()==[v['source_sha256'] for v in dev] and z['noise_ids'].tolist()==c['noise_ids']
  assert len(zz.namelist())==len(set(zz.namelist()))==296 and zz.testzip() is None
  for j,row in enumerate(dev):
   for k,n in enumerate(c['noise_ids']):
    for cond,arr in [('original',a),('edited',b)]:
     name=f"{row['category']}/{j:02d}_{n}_{cond}.png";raw=zz.read(name)
     with Image.open(io.BytesIO(raw)) as im:assert np.array_equal(np.asarray(im),arr[j,k].transpose(1,2,0))
     dest=O/'GENERATED_PNG'/t/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw);count+=1
 xx.append(a);yy.append(b);panels[t]=(a[idx,0],b[idx,0])
 pal=p[:,None,:]/100;pp=pal[..., [2,0,1]];correct=.5*(tv(a,pal)+tv(b,pp));wrong=.5*(tv(a,pp)+tv(b,pal));margin=wrong-correct
 diag[t]={'palette_swap_margin':float(margin[e].mean()),'prompt_edit_pixel_l1':float(np.abs(a.astype(np.float32)-b.astype(np.float32))[e].mean()/255),'margin_per_source':margin.mean(1).tolist(),'edit_embedding_relative_l2':r['diagnostics'][t]['edit_embedding_relative_l2']}
 for k in ('palette_swap_margin','prompt_edit_pixel_l1','margin_per_source'):assert np.max(np.abs(np.asarray(diag[t][k])-np.asarray(r['diagnostics'][t][k])))<=(1e-7 if k=='prompt_edit_pixel_l1' else 1e-9), (t,k,diag[t][k],r['diagnostics'][t][k])
raw=score(np.stack(xx),np.stack(yy),p,e);metrics={t:raw[a] for t,a in zip(cells,'ABCD')}
for t in cells:
 for k,v in metrics[t].items():
  d=float(np.max(np.abs(np.asarray(v)-np.asarray(r['metrics'][t][k]))));assert d<=1e-9;delta=max(delta,d)
assert count==1184 and len(list((O/'GENERATED_PNG').rglob('*.png')))==1184
# Verify actual embeddings from frozen final checkpoint using exact vocabulary reconstruction, CPU only.
import torch
from sf_endekgan_role_alignment import RoleSemanticStudent
sys.path.insert(0,str(Z));from run_abse_factorial import texts,inputs
torch.set_num_threads(4)
from sf_endekgan_role_alignment import make_vocab
tr=read(S/'POOLED_TRAIN_PRIVATE.json')+read(S/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json')
vocab=make_vocab(texts(tr,torch.tensor([[100,0,0]]*len(tr))));bv=dict(vocab)
for color in ('merah','hijau','biru'):
 for k in range(101):bv[color+str(k)]=len(bv)+2
ids,bids,roles=inputs(dev,torch.tensor(p),vocab,bv)
for t in cells:
 ck=torch.load(T/t/'LATEST.pt',map_location='cpu',weights_only=False);assert ck['identity']==identity and ck['step']==300 and ck['cell']==t
 assert all(torch.isfinite(w).all() for name in ('E','G','D') for w in ck[name].values())
 enc=RoleSemanticStudent(584).eval();enc.load_state_dict(ck['E'])
 with torch.no_grad():
  co=enc(bids if t in ('T1','T3') else ids,roles,True);rel=((co[:37]-co[37:]).norm(dim=1)/co[:37].norm(dim=1).clamp_min(1e-9)).numpy()
 v=float(rel[e].mean());diag[t]['cpu_embedding_relative_l2']=v
 assert abs(v-diag[t]['edit_embedding_relative_l2'])<1e-5
 del ck,enc
m0,m3=metrics['T0'],metrics['T3'];g=c['acceptance_gates'];actual={'palette_gain':m0['palette_tv_error']-m3['palette_tv_error'],'swap_margin':diag['T3']['palette_swap_margin'],'swap_margin_gain':diag['T3']['palette_swap_margin']-diag['T0']['palette_swap_margin'],'embedding_separation':diag['T3']['edit_embedding_relative_l2'],'diversity_retention':m3['pixel_l1_diversity_proxy']/m0['pixel_l1_diversity_proxy'],'structure_increase':m3['structure_error']-m0['structure_error']}
gates={'palette_gain':actual['palette_gain']>=g['palette_absolute_gain_min'],'swap_margin':actual['swap_margin']>=g['swap_margin_min'] and actual['swap_margin_gain']>=g['swap_margin_gain_min'],'embedding_separation':actual['embedding_separation']>=g['relative_embedding_min'],'diversity_noninferiority':actual['diversity_retention']>=g['diversity_ratio_min'],'structure_guard':actual['structure_increase']<=g['structure_absolute_increase_max']}
assert gates==r['technical_gates']
effects={}
for key in ('palette_tv_error','structure_error','pixel_l1_diversity_proxy','palette_swap_margin','edit_embedding_relative_l2','prompt_edit_pixel_l1'):
 v=[(metrics[t] if key in metrics[t] else diag[t])[key] for t in cells];a,b,c2,d=v
 effects[key]={'cells':dict(zip(cells,v)),'ABSE_main':((b-a)+(d-c2))/2,'mask_main':((c2-a)+(d-b))/2,'interaction_difference_of_differences':d-c2-b+a,'mask_effect_without_ABSE':c2-a,'mask_effect_with_ABSE':d-b}
# Prior output comparison with same reference and noise, descriptive only.
prior={}
for name,f in [('Prior 300',P/'KAGGLE_MAIN_COMBINED_BALANCED_OUTPUT/main_comparison/pooled/D/GENERATED_PRIVATE.npz'),('Prior auxiliary',P/'KAGGLE_AUXILIARY_DOCUMENTED_OUTPUT/auxiliary_comparison/auxiliary_then_endek/D/GENERATED_PRIVATE.npz')]:
 with np.load(f,allow_pickle=False) as z:prior[name]=(z['original'][idx,0],z['edited'][idx,0])
for cond in (0,1):
 im=Image.new('RGB',(1210,708),'white');dr=ImageDraw.Draw(im);dr.text((12,8),'ABSE fixed development panel | first source per class | noise 42 | '+('original' if cond==0 else 'edited'),fill='black')
 names=['Endek reference',*prior,*cells]
 for j,n in enumerate(names):dr.text((80+j*160,32),n,fill='black')
 for i,j in enumerate(idx):
  y=54+i*158;dr.text((5,y+63),dev[j]['category'],fill='black')
  f=R/dev[j]['image_path'];assert sha(f)==dev[j]['source_sha256']
  with Image.open(f) as src:im.paste(ImageOps.contain(src.convert('RGB'),(144,144)),(80,y))
  for k,n in enumerate(names[1:]):
   a=(prior if n in prior else panels)[n][cond][i];im.paste(Image.fromarray(a.transpose(1,2,0)).resize((144,144)),(240+k*160,y))
 im.save(O/('REFERENCE_ABSE_'+('ORIGINAL' if cond==0 else 'EDITED')+'.jpg'),quality=95)
out={'status':'COMPLETE_CPU_VERIFIED','contract_sha256':identity,'runs':4,'updates':1200,'device':r['device'],'remote_files':34,'remote_bytes':sum(h['bytes'] for h in dl['files'].values()),'checkpoint_files_verified':16,'npz_verified':4,'png_archives_verified':4,'png_pixel_verified':count,'max_metric_abs_diff':delta,'all_final_checkpoint_tensors_finite':True,'metrics':metrics,'diagnostics':diag,'factorial_effects':effects,'gate_values':actual,'gates':gates,'semantic_visual_gate':'HOLD_INDEPENDENT_REVIEW','optimizer_steps':0,'test_accessed':False,'limitations':'Single training seed. Main effects and interaction are descriptive contrasts, not significance tests. Pixel diversity and edit-edge consistency are proxies, not motif authenticity. Prior budgets and vocabularies differ. No full-scale authorization.'}
put(O/'ABSE_VERIFIED_AUDIT.json',out);print(json.dumps({'effects':effects,'gates':gates,'actual':actual,'maxdiff':delta,'png':count},indent=2),flush=True)
