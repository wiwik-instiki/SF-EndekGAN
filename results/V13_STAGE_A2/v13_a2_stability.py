"""Stage A: fit-only oracle shape feasibility, NOT text-to-image validation.
All optimizer steps require Kaggle CUDA. One neutral disk, smooth affine
couplings with analytic inverse; independent parameters per fit target.
No held-out probe accessed in training or evaluation. No target images exported.
"""
from pathlib import Path
import argparse, hashlib, json, time, copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import label, distance_transform_edt

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

class Warp(nn.Module):
    def __init__(self,n,blocks=8,width=17,a=.35,b=.45):
        super().__init__()
        self.n,self.blocks,self.a,self.b=n,blocks,a,b
        self.coeff=nn.Parameter(torch.zeros(n,blocks,2,width+1))
        self.register_buffer('centers',torch.linspace(-2,2,width))
    def st(self,x,k):
        phi=torch.exp(-((x[...,None]-self.centers)/.32)**2)
        phi=torch.cat((phi,torch.ones_like(x[...,None])),dim=-1)
        q=torch.einsum('bni,bki->bnk',phi,self.coeff[:,k])
        return self.a*torch.tanh(q[...,0]),self.b*torch.tanh(q[...,1])
    def transform(self,xy,inverse=False):
        ld=torch.zeros_like(xy[...,0])
        for k in (range(self.blocks-1,-1,-1) if inverse else range(self.blocks)):
            i=k%2;j=1-i
            u,v=xy[...,i],xy[...,j]
            s,t=self.st(u,k)
            v=(v-t)*torch.exp(-s) if inverse else v*torch.exp(s)+t
            ld=ld-s if inverse else ld+s
            xy=torch.stack((u,v) if i==0 else (v,u),dim=-1)
        return xy,ld
    def logits(self,grid):
        z,ld=self.transform(grid,inverse=True)
        return 18*(.55**2-z.square().sum(-1)),ld

def grid(n,res,dev,dtype=torch.float32):
    x=(torch.arange(res,device=dev,dtype=dtype)+.5)*2/res-1
    y,x=torch.meshgrid(x,x,indexing='ij')
    return torch.stack((x,y),-1).reshape(1,-1,2).expand(n,-1,-1)

def hardstats(mask):
    a=np.asarray(mask,bool)
    _,n=label(a,np.ones((3,3)))
    h,nh=label(~a)
    outside=set(np.r_[h[0],h[-1],h[:,0],h[:,-1]])
    holes=sum(i not in outside for i in range(1,nh+1))
    return {'components':int(n),'holes':int(holes),'pass':bool(n==1 and holes==0),
            'border_touch':bool(a[0].any() or a[-1].any() or a[:,0].any() or a[:,-1].any())}

def loss_fn(logits,target,sdf,ld):
    p=logits.sigmoid()
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(1)
    dice=1-(2*(p*target).sum(1)+1)/((p+target).sum(1)+1)
    # Signed-distance boundary loss, normalized by image width.
    # Add target-dependent constant to report nonnegative boundary disagreement.
    boundary=((p-target)*sdf).mean(1)
    # Avoid excessive local area distortion; not a minimum-width guarantee.
    reg=ld.square().mean(1)
    return (bce+dice+.25*boundary+.005*reg).mean()

@torch.no_grad()
def evaluate(model,target,dev):
    n=len(target);g=grid(n,64,dev,dtype=model.coeff.dtype)
    p,ld=model.logits(g);m=p>=0;tar=target.bool()
    inter=(m&tar).sum(1);union=(m|tar).sum(1)
    iou=(inter/union.clamp_min(1)).cpu().tolist()
    x,logj=model.transform(g);back,invj=model.transform(x,True)
    theta=torch.linspace(0,2*torch.pi,257,device=dev,dtype=model.coeff.dtype)[:-1]
    c=.55*torch.stack((theta.cos(),theta.sin()),-1)[None].expand(n,-1,-1)
    contour,_=model.transform(c)
    hi,_=model.logits(grid(n,128,dev,dtype=model.coeff.dtype))
    masks=m.reshape(n,64,64).cpu().numpy()
    high=(hi>=0).reshape(n,128,128).cpu().numpy()
    rows=[]
    for i in range(n):
        rows.append(dict(iou=iou[i],digital64=hardstats(masks[i]),digital128=hardstats(high[i]),
            inverse_max=float((back[i]-g[i]).abs().max()),
            logdet_cycle_max=float((logj[i]+invj[i]).abs().max()),
            det_min=float(logj[i].exp().min()),det_max=float(logj[i].exp().max()),
            contour_max_abs=float(contour[i].abs().max())))
    return rows


"""A2: same affine couplings, fixed stability regularizers. Fit-only, GPU only."""
from pathlib import Path
import json,hashlib,copy,time,argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

def jacobian(model,xy):
    # Exact product of triangular Jacobians, including derivatives of RBFs.
    n,m,_=xy.shape
    J=torch.eye(2,dtype=xy.dtype,device=xy.device).expand(n,m,2,2)
    ld=torch.zeros_like(xy[...,0])
    for k in range(model.blocks):
        i=k%2;j=1-i
        u,v=xy[...,i],xy[...,j]
        dx=u[...,None]-model.centers
        ph=torch.exp(-(dx/.32)**2)
        basis=torch.cat((ph,torch.ones_like(ph[...,:1])),dim=-1)
        deriv=torch.cat((-2*dx/.32**2*ph,torch.zeros_like(ph[...,:1])),dim=-1)
        q=torch.einsum('bni,bki->bnk',basis,model.coeff[:,k])
        dq=torch.einsum('bni,bki->bnk',deriv,model.coeff[:,k])
        tan=q.tanh()
        s,t=model.a*tan[...,0],model.b*tan[...,1]
        ds=model.a*(1-tan[...,0].square())*dq[...,0]
        dt=model.b*(1-tan[...,1].square())*dq[...,1]
        e=s.exp();cross=v*e*ds+dt
        one=torch.ones_like(e);zero=torch.zeros_like(e)
        vals=(one,zero,cross,e) if i==0 else (e,cross,zero,one)
        A=torch.stack(vals,-1).reshape(n,m,2,2)
        J=A@J;ld=ld+s
        vp=v*e+t
        xy=torch.stack((u,vp) if i==0 else (vp,u),-1)
    return xy,J,ld

def soft_euler(logits,res):
    p=(4*logits).sigmoid().reshape(-1,1,res,res)
    q=F.pad(p,(1,1,1,1))
    a,b,c,d=q[:,:,:-1,:-1],q[:,:,:-1,1:],q[:,:,1:,:-1],q[:,:,1:,1:]
    v=[a,b,c,d]
    n1=sum(v[i]*torch.prod(torch.stack([1-v[j] for j in range(4) if j!=i]),0) for i in range(4))
    n3=sum((1-v[i])*torch.prod(torch.stack([v[j] for j in range(4) if j!=i]),0) for i in range(4))
    nd=a*d*(1-b)*(1-c)+b*c*(1-a)*(1-d)
    e=(n1-n3-2*nd).sum((1,2,3))/4
    return F.smooth_l1_loss(e,torch.ones_like(e))

def stability(model,logits64):
    n=model.n;dev=model.coeff.device;dtype=model.coeff.dtype
    theta=torch.arange(256,device=dev,dtype=dtype)*(2*torch.pi/256)
    c=.55*torch.stack((theta.cos(),theta.sin()),-1)[None].expand(n,-1,-1)
    pts=torch.cat((grid(n,16,dev,dtype),c),1)
    xy,J,ld=jacobian(model,pts)
    # ||J||_F^2 / det J = kappa + 1/kappa in 2D.
    cond=J.square().sum((-1,-2))*torch.exp(-ld)
    # Penalize kappa > 3 via equivalent threshold 3+1/3.
    dist=F.relu(cond-(3+1/3)).square().mean()
    # Sampled contour margin: 0.94 normalized field of view.
    fov=F.relu(xy[:,-256:].abs()-.94).square().amax((1,2)).mean()
    p=logits64.sigmoid().reshape(n,64,64)
    border=torch.cat((p[:,:2].flatten(1),p[:,-2:].flatten(1),p[:,:, :2].flatten(1),p[:,:,-2:].flatten(1)),1).mean()
    hi,_=model.logits(grid(n,128,dev,dtype))
    topo=(soft_euler(logits64,64)+soft_euler(hi,128))/2
    # Smoothness proxy; exact digital topology is audited, not inferred from Euler.
    return 20*fov+2*border+.01*dist+.015*topo,dict(fov=fov,border=border,dist=dist,topo=topo)

def main(root,out,smoke=False):
    assert all(sha(root/k)==v for k,v in json.loads((root/'SHA256SUMS.json').read_text()).items())
    with np.load(root/'morph.npz') as d:
        fit=np.flatnonzero(d['split']==0);assert len(fit)==51
        assert not set(d['source'][fit])&set(d['source'][d['split']!=0])
        masks=d['mask'][fit].astype(np.float32);cat=d['cat'][fit];src=d['source'][fit]
    assert len(set(src))==20 and all(hardstats(m)['pass'] and not hardstats(m)['border_touch'] for m in masks)
    dev='cpu' if smoke else 'cuda'
    if smoke:torch.set_num_threads(2)
    else:assert torch.cuda.is_available() and Path('/kaggle/input').is_dir()
    ids=np.array([np.flatnonzero(cat==k)[0] for k in range(4)]) if smoke else np.arange(len(fit))
    torch.manual_seed(42);rows=[];logs=[];steps=0;start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    for bi,batch in enumerate(np.array_split(ids,(len(ids)+7)//8)):
        n=len(batch);a=masks[batch]
        target=torch.tensor(a,device=dev).reshape(n,-1)
        sdf=torch.tensor(np.stack([distance_transform_edt(~m.astype(bool))-distance_transform_edt(m.astype(bool)) for m in a]),dtype=torch.float32,device=dev).reshape(n,-1)/64
        model=Warp(n).to(dev);g=grid(n,64,dev)
        opt=None if smoke else torch.optim.AdamW(model.parameters(),lr=.018,weight_decay=0.)
        # Nonidentity Jacobian test using separate deterministic weights, no optimizer.
        if bi==0:
            test=copy.deepcopy(model).double();test.coeff.data.normal_(0,.2)
            q=grid(n,8,dev,torch.float64).requires_grad_()
            xy,J,ld=jacobian(test,q);xx,logj=test.transform(q)
            ga=torch.autograd.grad(xx[...,0].sum(),q,retain_graph=True)[0]
            gb=torch.autograd.grad(xx[...,1].sum(),q)[0]
            jacerr=float((J-torch.stack((ga,gb),-2)).abs().max())
            assert jacerr<1e-9 and float((xy-xx).abs().max())<1e-9 and float((ld-logj).abs().max())<1e-9
        for step in range(1,2 if smoke else 201):
            if opt:opt.zero_grad(set_to_none=True)
            logits,ld=model.logits(g);extra,parts=stability(model,logits)
            base=loss_fn(logits,target,sdf,ld);loss=base+extra;loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(model.coeff.grad).all()
            gn=float(model.coeff.grad.norm());assert gn>0
            if opt:opt.step();steps+=1
            if smoke or step%50==0:
                logs.append(dict(group=bi,step=step,loss=float(loss.detach()),base=float(base.detach()),gradient_norm=gn,**{k:float(v.detach()) for k,v in parts.items()}))
        final=evaluate(model,target,dev);fp64=evaluate(copy.deepcopy(model).double(),target.double(),dev)
        with torch.no_grad():
            _,J,ld=jacobian(model,grid(n,32,dev));sv=torch.linalg.svdvals(J)
            cond=(sv[...,0]/sv[...,1].clamp_min(1e-12)).amax(1)
        for j,i in enumerate(batch):
            rows.append(dict(category=int(cat[i]),final=final[j],fp64=fp64[j],sampled_max_condition=float(cond[j])))
        if not smoke:
            torch.save(dict(coeff=model.coeff.detach().cpu(),group=bi,seed=42,steps=200),out/f'group_{bi:02d}.pt')
        (out/'PROGRESS.json').write_text(json.dumps(dict(steps=steps,targets=len(rows),logs=logs,rows=rows),indent=2))
        print('A2 batch',len(rows),'/',len(ids),'optimizer_steps',steps,flush=True)
    def agg(key):
        z=[r[key] for r in rows]
        return dict(mean_iou=float(np.mean([r['iou'] for r in z])),
            source_macro_iou=float(np.mean([np.mean([z[j]['iou'] for j,i in enumerate(ids) if src[i]==s]) for s in np.unique(src[ids])])),
            class_macro_iou={str(k):float(np.mean([np.mean([z[j]['iou'] for j,i in enumerate(ids) if cat[i]==k and src[i]==s]) for s in np.unique(src[ids][cat[ids]==k])])) for k in range(4)},
            topology64=sum(r['digital64']['pass'] for r in z),topology128=sum(r['digital128']['pass'] for r in z),
            border64=sum(r['digital64']['border_touch'] for r in z),max_inverse=max(r['inverse_max'] for r in z),max_logdet_cycle=max(r['logdet_cycle_max'] for r in z),
            det_min=min(r['det_min'] for r in z),det_max=max(r['det_max'] for r in z))
    result=dict(status='SMOKE_PASS' if smoke else 'STAGE_A2_COMPLETE',seed=42,gpu='CPU smoke only' if smoke else torch.cuda.get_device_name(0),
        optimizer_steps=steps,targets=len(rows),fit_only=True,scope='oracle reconstruction, not conditional generation',jacobian_test_max_abs=jacerr,
        final=agg('final'),fp64=agg('fp64'),fp32_numeric_failures=sum(r['final']['inverse_max']>=1e-4 or r['final']['logdet_cycle_max']>=1e-4 for r in rows),
        max_sampled_condition=max(r['sampled_max_condition'] for r in rows),logs=logs,rows=rows,elapsed=time.perf_counter()-start)
    (out/('SMOKE.json' if smoke else 'STAGE_A2.json')).write_text(json.dumps(result,indent=2))
    print('A2_FINAL',json.dumps({k:v for k,v in result.items() if k not in ('logs','rows')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    main(Path(a.dataset),Path(a.output),a.smoke)
