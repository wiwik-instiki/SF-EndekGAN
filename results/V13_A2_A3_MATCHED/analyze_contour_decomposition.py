"""Post-hoc contour decomposition on frozen fit-only checkpoints, no optimizer."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from v13_a2_a3_matched import Warp,grid,jacobian,hardstats,sha
root=Path(__file__).parent
audit=json.loads((root/'CHECKPOINT_AUDIT.json').read_text())
assert audit['status']=='PASS_REPRODUCTION'
assert sha(root/'V13_A2_A3_EXPORT.zip')==audit['archive_sha256']
base=root/'v13_a2_a3_matched'
torch.set_num_threads(2)
N=4096; R=.55
ang=torch.arange(N,dtype=torch.float64)*2*torch.pi/N
normal=torch.stack((ang.cos(),ang.sin()),-1)
tangent=torch.stack((-ang.sin(),ang.cos()),-1)
# Nonlocal clearance proxy: exclude points within 1/16 of total deformed perimeter along either arc.
# This is not a certified minimum feature width or medial-axis diameter.
def clearance(x):
    seg=np.linalg.norm(np.roll(x,-1,axis=0)-x,axis=1)
    arc=np.r_[0,np.cumsum(seg[:-1])];L=seg.sum()
    ds=cdist(x[::4],x[::4]);da=np.abs(arc[::4,None]-arc[None,::4])
    ds[np.minimum(da,L-da)<L/16]=np.inf
    return float(ds.min()),L
def stats(x):
    x=np.asarray(x);return dict(min=float(x.min()),p01=float(np.quantile(x,.01)),median=float(np.median(x)),p99=float(np.quantile(x,.99)),max=float(x.max()))
def defects(mask):
    fg,num=label(mask,np.ones((3,3)));bg,nb=label(~mask)
    outside=set(np.r_[bg[0],bg[-1],bg[:,0],bg[:,-1]])
    areas=np.bincount(fg.ravel());main=1+np.argmax(areas[1:]) if num else 0
    out=[]
    for j in range(1,num+1):
        if j!=main:out.append(('component',np.argwhere(fg==j)))
    for j in range(1,nb+1):
        if j not in outside:out.append(('hole',np.argwhere(bg==j)))
    return out
def local_probe(m,x,st,h,sh,kap,r,ox,oy):
    result=[]
    for res in (64,128,256,512):
        # Same fractional-pixel offsets at each resolution, not same absolute shifts.
        g=grid(1,res,'cpu',torch.float64)+torch.tensor([ox,oy],dtype=torch.float64)*2/res
        parts=[]
        for q in g.split(8192,dim=1):parts.append(m.logits(q)[0])
        logits=torch.cat(parts,1).reshape(res,res).numpy();mask=logits>=0
        entry=dict(res=res,offset=[ox,oy],**hardstats(mask),defects=[])
        for kind,pix in defects(mask):
            pos=(pix[:,::-1]+.5)*2/res-1+np.array([ox,oy])*2/res
            center=pos.mean(0);dist=np.linalg.norm(x-center,axis=1);i=int(dist.argmin())
            entry['defects'].append(dict(kind=kind,pixels=len(pix),centroid_xy=center.tolist(),nearest_contour_distance_px=float(dist[i]*res/2),nearest_angle_deg=i*360/N,tangent_stretch=float(st[i]),normal_projected_stretch=float(h[i]),shear=float(sh[i]),condition=float(kap[i])))
        result.append(entry)
    return result
rows={};cases={}
with torch.no_grad():
    for arm in ('a2','a3'):
        rows[arm]=[];cases[arm]=[]
        for bi,batch in enumerate(np.array_split(np.arange(51),7)):
            f=base/arm/f'group_{bi:02d}.pt'
            assert sha(f)==audit['arms'][arm]['hashes'][f.name]
            ck=torch.load(f,map_location='cpu',weights_only=True);m=Warp(len(batch)).double();m.coeff.copy_(ck['coeff'])
            x,J,ld=jacobian(m,(R*normal)[None].expand(len(batch),-1,-1))
            jt=(J@tangent[None,:,:,None]).squeeze(-1);jn=(J@normal[None,:,:,None]).squeeze(-1)
            st=jt.norm(dim=-1);ut=jt/st[...,None]
            sh=(ut*jn).sum(-1);h=ld.exp()/st;sn=jn.norm(dim=-1)
            assert torch.allclose(sn.square(),h.square()+sh.square(),rtol=1e-10,atol=1e-10)
            k=torch.linalg.svdvals(J);kap=k[...,0]/k[...,1]
            # Identity: in orthonormal moving frames J has triangular entries st, h, sh (sign convention irrelevant to singular values).
            q=(st.square()+h.square()+sh.square())/(st*h)
            assert torch.allclose(q,kap+1/kap,rtol=1e-9,atol=1e-9)
            for j,i in enumerate(batch):
                xx=x[j].numpy();tt=st[j].numpy();hh=h[j].numpy();ss=sh[j].numpy();kk=kap[j].numpy()
                gap,L=clearance(xx)
                # Additive nonnegative distortion excess q-2 = (st-h)^2/(st*h) + sh^2/(st*h).
                anis=(tt-hh)**2/(tt*hh);shear=ss**2/(tt*hh)
                row=dict(target_index=int(i),tangent=stats(tt),normal_projected=stats(hh),normal_vector=stats(sn[j].numpy()),abs_shear=stats(abs(ss)),condition=stats(kk),anisotropy_mean=float(anis.mean()),shear_mean=float(shear.mean()),shear_fraction=float(shear.sum()/max(1e-15,(anis+shear).sum())),clearance_proxy_px64=gap*32,perimeter=L)
                rows[arm].append(row)
                if i in (9,13):
                    ox,oy=((-0.25,0.25) if i==9 else (0.25,-0.25))
                    single=Warp(1).double();single.coeff.copy_(ck['coeff'][j:j+1])
                    cases[arm].append(dict(target_index=int(i),phase_checks=local_probe(single,xx,tt,hh,ss,kk,64,ox,oy)))
        print(arm,'complete',len(rows[arm]),flush=True)
def aggregate(rr):
    return {k:float(np.median([r[k] if stat is None else r[k][stat] for r in rr])) for k,stat in []}
def summarize(rr):
    out={}
    for k in ('tangent','normal_projected','normal_vector','abs_shear','condition'):
        for s in ('min','p01','median','p99','max'):out[k+'_'+s+'_median_across_targets']=float(np.median([r[k][s] for r in rr]))
    for k in ('anisotropy_mean','shear_mean','shear_fraction','clearance_proxy_px64','perimeter'):
        out[k+'_median_across_targets']=float(np.median([r[k] for r in rr]))
    return out
summary={k:summarize(v) for k,v in rows.items()}
paired={}
for k in ('anisotropy_mean','shear_mean','clearance_proxy_px64'):
    paired[k+'_a3_greater']=sum(b[k]>a[k] for a,b in zip(rows['a2'],rows['a3']))
result=dict(status='COMPLETE',scope='post-hoc fit-only frozen checkpoint analysis, no causal or global certificate',contour_samples=N,clearance_definition='1024 contour samples, exclude geodesic arc separation < perimeter/16; proxy only',optimizer_steps=0,summary=summary,paired=paired,cases=cases,rows=rows)
(root/'CONTOUR_DECOMPOSITION.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
