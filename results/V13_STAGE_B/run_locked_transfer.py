"""One-shot source-disjoint historical probe diagnostic. No optimizer or test adaptation."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
root=Path(__file__).resolve().parent
prior=root.parent/'V13_A2_A3_MATCHED'
sys.path.insert(0,str(prior))
from v13_a2_a3_matched import Warp,grid,hardstats,sha
assert not (root/'RESULT.json').exists(), 'locked one-shot result already exists'
p=root/'LOCKED_PROTOCOL.json'; protocol=json.loads(p.read_text());digest=sha(p)
data=root.parent/'KAGGLE_V12_MORPH_PRIVATE'
assert all(sha(data/k)==v for k,v in json.loads((data/'SHA256SUMS.json').read_text()).items())
audit=json.loads((prior/'CHECKPOINT_AUDIT.json').read_text())
assert audit['status']=='PASS_REPRODUCTION'
torch.set_num_threads(2)
with np.load(data/'morph.npz') as d:
    fit=np.flatnonzero(d['split']==0);probe=np.flatnonzero(d['split']!=0)
    c=d['cat'];s=d['source'];sp=d['split'];txt=d['txt']
    assert len(fit)==51 and len(probe)==15 and len(set(s[fit]))==20 and len(set(s[probe]))==8 and not set(s[fit])&set(s[probe])
    assert all(len(np.unique(txt[(sp==k)&(c==j)],axis=0))==1 for k in (0,1,2) for j in range(4))
    masks=d['mask'][fit].astype(bool)
    ck=[]
    for b,ids in enumerate(np.array_split(np.arange(51),7)):
        f=prior/'v13_a2_a3_matched'/'a2'/f'group_{b:02d}.pt'
        assert sha(f)==audit['arms']['a2']['hashes'][f.name]
        w=torch.load(f,map_location='cpu',weights_only=True)
        assert w['group']==b and w['steps']==200 and w['seed']==42 and len(w['coeff'])==len(ids)
        ck.append(w['coeff'].double().numpy())
    ck=np.concatenate(ck);cf=[];pm=[];med=[]
    def iou(a,b):
        return np.sum(a&b,axis=(-2,-1))/np.maximum(1,np.sum(a|b,axis=(-2,-1)))
    for k in range(4):
        ids=np.flatnonzero(c[fit]==k);src=s[fit][ids];ss=np.unique(src)
        weights=np.array([1/(len(ss)*sum(src==j)) for j in src])
        assert np.isclose(weights.sum(),1)
        cf.append(np.tensordot(weights,ck[ids],axes=1))
        pm.append(np.tensordot(weights,masks[ids],axes=1)>=.5)
        scores=[np.dot(weights,iou(masks[i],masks[ids])) for i in ids]
        med.append(masks[ids[int(np.argmax(scores))]])
    with torch.no_grad():
        m=Warp(4).double();m.coeff.copy_(torch.tensor(np.array(cf)))
        g=grid(4,64,'cpu',torch.float64)
        pred=(m.logits(g)[0]>=0).reshape(4,64,64).numpy()
        disk=(g.square().sum(-1)<=.55**2).reshape(4,64,64).numpy()
        predictions={'disk':disk,'pixel_mean':np.array(pm),'pixel_medoid':np.array(med),'a2':pred}
        # Freeze predictions before loading held-out masks.
        predhash=hashlib.sha256(b''.join(x.tobytes() for x in predictions.values())).hexdigest()
        phase=[]
        for res in (64,128):
            for ox,oy in ((-.25,-.25),(-.25,.25),(.25,-.25),(.25,.25)):
                gg=grid(4,res,'cpu',torch.float64)+torch.tensor([ox,oy],dtype=torch.float64)*2/res
                z=m.logits(gg)[0].reshape(4,res,res).numpy()>=0
                for cat,mask in enumerate(z):
                    phase.append(dict(cat=cat,res=res,offset=[ox,oy],**hardstats(mask)))
        gg=grid(4,64,'cpu',torch.float32)
        mf=m.float();q,l=mf.transform(gg);back,il=mf.transform(q,True)
        inv=float((gg-back).abs().max());ld=float((l+il).abs().max())
    # This is the only scoring pass on the historical probes.
    target=d['mask'][probe].astype(bool)
    def source_macro(scores,sel):
        return float(np.mean([scores[sel&(s[probe]==j)].mean() for j in np.unique(s[probe][sel])]))
    result={}
    for name,predicted in predictions.items():
        scores=iou(predicted[c[probe]],target)
        result[name]=dict(source_macro_iou=source_macro(scores,np.ones(len(probe),bool)),mean_iou=float(scores.mean()),class_iou={str(k):source_macro(scores,c[probe]==k) for k in range(4)},by_split={str(k):source_macro(scores,sp[probe]==k) for k in (1,2)},class_topology64=[hardstats(v) for v in predicted])
    a=result['a2'];g=protocol['gates']
    base=max(result[n]['source_macro_iou'] for n in ('disk','pixel_mean','pixel_medoid'))
    gates=dict(iou=a['source_macro_iou']>=g['source_macro_iou_min'],min_class=min(a['class_iou'].values())>=g['min_category_iou_min'],gain=a['source_macro_iou']-base>=g['delta_vs_strongest_baseline_min'],phase=all(x['pass'] and not x['border_touch'] for x in phase),numeric=max(inv,ld)<=g['roundtrip_and_logdet_max'])
    out=dict(status='COMPLETE',scope=protocol['scope'],protocol_sha256=digest,prediction_sha256=predhash,fit_sources=20,probe_sources=8,probe_targets=15,source_overlap=0,optimizer_steps=0,results=result,delta_vs_strongest_baseline=a['source_macro_iou']-base,a2_phase_pass=sum(x['pass'] and not x['border_touch'] for x in phase),a2_phase_total=len(phase),a2_max_fp32_inverse=inv,a2_max_fp32_logdet_cycle=ld,gates=gates,decision='PILOT_PASS_FRESH_VALIDATION_REQUIRED' if all(gates.values()) else 'STOP_CLASS_COEFFICIENT_TRANSFER',full_gan='HOLD',limitations=['historical probes previously used by V11/V12; no untouched evaluation','weak outer envelopes only','one prompt per class; no text-specific conditioning','four deterministic class predictions; phase checks count unique class predictions, not repeated target masks','coefficient average not unique geometrically; failure does not disprove every possible conditional decoder'])
    (root/'RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2),flush=True)
