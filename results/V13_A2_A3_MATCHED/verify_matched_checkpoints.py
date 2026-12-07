"""CPU read-only checkpoint verification; no optimization, no held-out data."""
from pathlib import Path
import json,zipfile,hashlib,copy
import numpy as np
import torch
from v13_a2_a3_matched import Warp,grid,jacobian,hardstats,evaluate,sha
root=Path(__file__).parent
archive=root/'V13_A2_A3_EXPORT.zip'
assert sha(archive)=='aaa990118b0c81211e943b9accbd134cb8420cf16dc3a00226e89a2f183b2d0a'
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and len(z.namelist())==21
    assert all(not Path(x).is_absolute() and '..' not in Path(x).parts and x.startswith('v13_a2_a3_matched/') for x in z.namelist())
    z.extractall(root)
base=root/'v13_a2_a3_matched'
data=root.parent/'KAGGLE_V12_MORPH_PRIVATE'
assert all(sha(data/k)==v for k,v in json.loads((data/'SHA256SUMS.json').read_text()).items())
with np.load(data/'morph.npz') as d:
    fit=np.flatnonzero(d['split']==0);assert len(fit)==51 and not set(d['source'][fit])&set(d['source'][d['split']!=0])
    masks=d['mask'][fit];cat=d['cat'][fit];src=d['source'][fit]
assert len(set(src))==20
torch.set_num_threads(2)
report={'scope':'fit-only CPU checkpoint reproduction; no training or held-out data','archive_sha256':sha(archive),'arms':{}}
with torch.no_grad():
    for arm in ('a2','a3'):
        folder=base/arm;orig=json.loads((folder/'STAGE_A2.json').read_text());dense=json.loads((folder/'DENSE.json').read_text())
        assert orig['optimizer_steps']==1400 and len(orig['rows'])==51
        assert len(orig['logs'])==28 and all(np.isfinite(x['loss']) and np.isfinite(x['gradient_norm']) and x['gradient_norm']>0 for x in orig['logs'])
        rows=[];fail=[];hashes={};numm=[]
        for bi,batch in enumerate(np.array_split(np.arange(51),7)):
            f=folder/f'group_{bi:02d}.pt';hashes[f.name]=sha(f);ck=torch.load(f,map_location='cpu',weights_only=True)
            n=len(batch);m=Warp(n);assert ck['coeff'].shape==m.coeff.shape and torch.isfinite(ck['coeff']).all() and ck['seed']==42 and ck['steps']==200 and ck['group']==bi
            m.coeff.copy_(ck['coeff']);target=torch.tensor(masks[batch],dtype=torch.float32).reshape(n,-1)
            a=evaluate(m,target,'cpu');m=m.double();b=evaluate(m,target.double(),'cpu')
            for j,i in enumerate(batch):
                o=orig['rows'][i]['fp64'];assert abs(b[j]['iou']-o['iou'])<1e-6 and all(b[j][k]==o[k] for k in ('digital64','digital128'))
                numm.append((a[j]['inverse_max'],b[j]['inverse_max'],b[j]['iou']))
            q=grid(n,128,'cpu',torch.float64);inside=q[0].square().sum(-1)<=.55**2
            _,J,_=jacobian(m,q);sv=torch.linalg.svdvals(J);k=sv[...,0]/sv[...,1]
            t=torch.arange(4096,dtype=torch.float64)*2*torch.pi/4096
            c=.55*torch.stack((t.cos(),t.sin()),-1)[None].expand(n,-1,-1)
            xy,jc,_=jacobian(m,c);sc=torch.linalg.svdvals(jc);kc=sc[...,0]/sc[...,1]
            counts=np.zeros(n,int)
            for r in (64,128):
                for ox,oy in ((-.25,-.25),(-.25,.25),(.25,-.25),(.25,.25)):
                    g=grid(n,r,'cpu',torch.float64)+torch.tensor([ox,oy])*2/r
                    logits,_=m.logits(g)
                    for j,h in enumerate((logits>=0).reshape(n,r,r).numpy()):
                        st=hardstats(h);ok=st['pass'] and not st['border_touch'];counts[j]+=int(ok)
                        if not ok:fail.append(dict(target_index=int(batch[j]),category=int(cat[batch[j]]),resolution=r,offset=[ox,oy],**st))
            for j,i in enumerate(batch):
                row=dict(target_index=int(i),category=int(cat[i]),phase_pass=int(counts[j]),inside_max=float(k[j,inside].max()),outside_max=float(k[j,~inside].max()),contour_max=float(kc[j].max()),contour_p99=float(torch.quantile(kc[j],.99)),contour_median=float(kc[j].median()),contour_frac_over3=float((kc[j]>3).double().mean()),contour_min_singular=float(sc[j,:,1].min()),contour_max_singular=float(sc[j,:,0].max()))
                ref=dense['rows'][i]
                assert row['phase_pass']==ref['phase_pass']
                for key in ('inside_max','outside_max','contour_max','contour_p99','contour_min_singular','contour_max_singular'):
                    assert np.isclose(row[key],ref[key],rtol=1e-7,atol=1e-9),(arm,i,key,row[key],ref[key])
                rows.append(row)
        report['arms'][arm]=dict(checkpoints=7,hashes=hashes,fp64_iou_and_topology_matches=51,dense_matches=51,phase_pass=sum(r['phase_pass'] for r in rows),failures=fail,cpu_fp32_inverse=max(x[0] for x in numm),cpu_fp64_inverse=max(x[1] for x in numm),contour_median_of_medians=float(np.median([r['contour_median'] for r in rows])),contour_median_fraction_over3=float(np.median([r['contour_frac_over3'] for r in rows])),rows=rows)
        print(arm, 'verified 7 checkpoints', 'failures',fail,flush=True)
a,b=[report['arms'][x]['rows'] for x in ('a2','a3')]
report['paired_contour']=dict(max_improved=sum(y['contour_max']<x['contour_max'] for x,y in zip(a,b)),p99_improved=sum(y['contour_p99']<x['contour_p99'] for x,y in zip(a,b)),median_improved=sum(y['contour_median']<x['contour_median'] for x,y in zip(a,b)),total=51)
report['status']='PASS_REPRODUCTION'
(root/'CHECKPOINT_AUDIT.json').write_text(json.dumps(report,indent=2))
print(json.dumps({**report,'arms':{k:{i:j for i,j in v.items() if i not in ('rows','hashes')} for k,v in report['arms'].items()}},indent=2))
