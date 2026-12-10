from pathlib import Path
import json,sys,collections,hashlib
import torch
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'KAGGLE_AUXILIARY_DOCUMENTED_20261209/release';O=P/'SEMANTIC_CONDITIONING_AUDIT_20261210'
sys.path.insert(0,str(S))
from sf_endekgan_role_alignment import RoleSemanticStudent,ARMS,encode,make_vocab,prompt,palette_phrase
torch.set_num_threads(4)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dev=read(S/'DEVELOPMENT_PRIVATE.json');allrows=read(S/'POOLED_TRAIN_PRIVATE.json')+read(S/'FULL_CATALOG_WEAK_CAPTION_PRIVATE.json')
def text(r,v):return prompt(r['verified_morphology'],palette_phrase(v),r['verified_layout'])
vocab=make_vocab([text(r,[100,0,0]) for r in allrows])
p=[r['target_palette_percent'] for r in dev];ids,roles=encode([text(r,v) for r,v in zip(dev,p)]+[text(r,[v[2],v[0],v[1]]) for r,v in zip(dev,p)],vocab)
same=[collections.Counter(zip(ids[i].tolist(),roles[i].tolist()))==collections.Counter(zip(ids[i+37].tolist(),roles[i+37].tolist())) for i in range(37)]
changed=[not torch.equal(ids[i],ids[i+37]) for i in range(37)]
assert all(same)
a=read(O/'SEMANTIC_CONDITIONING_AUDIT.json');records=[]
for row in a['records']:
 if row['family']!='auxiliary':continue
 path=P/row['checkpoint'];assert sha(path)==row['sha256']
 ck=torch.load(path,map_location='cpu',weights_only=False);e=RoleSemanticStudent(len(vocab)+2).eval();e.load_state_dict(ck['E'])
 with torch.no_grad():
  full=e(ids,roles,ARMS[row['arm']][0]);delta=(full[:37]-full[37:]).norm(dim=1)/full[:37].norm(dim=1).clamp_min(1e-9)
  pos=e.pos.detach().clone();pos_rms=float(pos.square().mean().sqrt());emb_rms=float(e.emb(ids[ids!=0]).square().mean().sqrt())
  # Counterfactual inference on a disposable in-memory copy; original checkpoint never changed.
  e.pos.zero_();cf=e(ids,roles,ARMS[row['arm']][0]);d=(cf[:37]-cf[37:]).norm(dim=1)/cf[:37].norm(dim=1).clamp_min(1e-9)
 records.append({'arm':row['arm'],'regime':row['regime'],'step':row['step'],'pos_rms':pos_rms,'token_embedding_rms':emb_rms,'pos_to_embedding_rms_ratio':pos_rms/emb_rms,'actual_relative_delta_mean':float(delta.mean()),'zero_pos_relative_delta_mean':float(d.mean()),'zero_pos_relative_delta_max':float(d.max())})
result={'status':'PERMUTATION_BINDING_DIAGNOSTIC','same_role_token_multisets':sum(same),'total_pairs':37,'different_order_pairs':sum(changed),'records':records,'proof':'Without positions, transformer is permutation equivariant within nonpadding tokens; role pooling and global mean are invariant to within-role permutation. Cyclic RGB target edit only rearranges numeric tokens while role and token multiset remain unchanged. Thus without positional information encoder cannot distinguish these prompts. Learned position can in principle break symmetry; checkpoint magnitude and disposable zero-position inference quantify current dependence. This identifies a structural bottleneck for color binding, not all causes of motif generation failure.','optimizer_steps':0,'checkpoint_files_modified':False}
(O/'PALETTE_BINDING_DIAGNOSTIC.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'same_multisets':sum(same),'different_order':sum(changed),'D':[v for v in records if v['arm']=='D']},indent=2),flush=True)
