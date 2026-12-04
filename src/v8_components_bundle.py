"""SF-EndekGAN Chapter III architecture candidate. Shape test only; not a trained model."""
import torch
from torch import nn
import torch.nn.functional as F
class SemanticStudent(nn.Module):
    def __init__(self,vocab_size,max_len=64):
        super().__init__();self.emb=nn.Embedding(vocab_size,128,padding_idx=0)
        self.pos=nn.Parameter(torch.zeros(1,max_len,128))
        self.encoder=nn.TransformerEncoderLayer(128,4,256,dropout=.1,batch_first=True,norm_first=True)
        self.attn=nn.Linear(128,1);self.fuse=nn.Linear(256,128);self.distill=nn.Linear(128,384)
    def forward(self,ids):
        mask=ids.ne(0);assert mask.any(1).all()
        h=self.encoder(self.emb(ids)+self.pos[:,:ids.size(1)],src_key_padding_mask=~mask)
        mean=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        w=self.attn(h).squeeze(-1).masked_fill(~mask,float('-inf')).softmax(1)
        local=(h*w[...,None]).sum(1);c=self.fuse(torch.cat([mean,local],1))
        return c,F.normalize(self.distill(c),dim=1)

"""Separate V7 component diagnostics on private weak targets, not full GAN."""
from pathlib import Path
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image,ImageDraw

class TextCondition(nn.Module):
    def __init__(self,vocab,n=24):
        super().__init__();self.student=SemanticStudent(vocab,max_len=12);self.proj=nn.Linear(128,n)
        # No teacher-distillation target in this narrow diagnostic.
        self.student.distill.requires_grad_(False)
    def forward(self,t):return self.proj(self.student(t)[0])
class ShapeBranch(nn.Module):
    def __init__(self,v):
        super().__init__();self.text=TextCondition(v)
        self.enc=nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(16,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(4096,64))
        self.fc=nn.Linear(56,64*8*8)
        self.dec=nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1))
    def decode(self,t,z):return self.dec(self.fc(torch.cat([self.text(t),z],1)).reshape(-1,64,8,8)).sigmoid()
    def forward(self,t,m,sample=True):
        mu,lv=self.enc(m).chunk(2,1);lv=lv.clamp(-6,2)
        z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        return self.decode(t,z),mu,lv
class LayoutBranch(nn.Module):
    def __init__(self,v):
        super().__init__();self.text=TextCondition(v);self.arr=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,8))
    def forward(self,t):
        a=self.arr(self.text(t)).reshape(-1,2,4)
        return torch.cat([a[:,:,:2].sigmoid()*1.6-.8,.08+.84*a[:,:,2:].sigmoid()],2)
class TextureBranch(nn.Module):
    def __init__(self,v):
        super().__init__();self.text=TextCondition(v)
        self.enc=nn.Sequential(nn.Conv2d(4,16,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(16,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,32,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(2048,16))
        self.fc=nn.Linear(40,16*8*8)
        self.dec=nn.Sequential(nn.ConvTranspose2d(16,16,4,2,1),nn.SiLU(),nn.ConvTranspose2d(16,8,4,2,1),nn.SiLU(),nn.ConvTranspose2d(8,3,4,2,1),nn.Tanh())
    def forward(self,t,m,rgb):
        pal=(rgb*m).sum((2,3))/m.sum((2,3)).clamp_min(1)
        z=self.enc(torch.cat([rgb*m,m],1))
        out=(pal[:,:,None,None]+.20*self.dec(self.fc(torch.cat([self.text(t),z],1)).reshape(-1,16,8,8))).clamp(0,1)
        return out,pal[:,:,None,None].expand_as(rgb)
def dice(p,m):
    a=p>=.5;b=m>=.5
    return (2*(a&b).sum((1,2,3))+1e-6)/((a.sum((1,2,3))+b.sum((1,2,3))).clamp_min(1))
def iou(p,m):
    a=p>=.5;b=m>=.5
    return (a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1)
def mae(p,m,r):return ((p-r).abs()*m).sum((1,2,3))/(3*m.sum((1,2,3)).clamp_min(1))
def sloss(p,m,mu,lv):return F.binary_cross_entropy(p,m)+(1-(2*(p*m).sum((1,2,3))+1)/((p+m).sum((1,2,3))+1)).mean()+.01*.5*(mu.square()+lv.exp()-1-lv).mean()
def aggregate(values,src):
    a=values.detach().cpu().numpy();return float(np.mean([a[src==i].mean() for i in np.unique(src)]))

"""V8 experimental components: conditional Gaussian prior, prototype contrast and relative geometry."""
import torch
from torch import nn
import torch.nn.functional as F
V7Shape=ShapeBranch;V7Layout=LayoutBranch;V7Texture=TextureBranch
class V8Shape(V7Shape):
    def __init__(self,v):
        super().__init__(v);self.prior=nn.Linear(24,64)
        self.latent_recover=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,32))
    def prior_stats(self,t):
        mu,lv=self.prior(self.text(t)).chunk(2,1)
        return mu,lv.clamp(-4,1)
    def _decode(self,t,z):
        return self.dec(self.fc(torch.cat([self.text(t),z],1)).reshape(-1,64,8,8)).sigmoid()
    def decode(self,t,z):
        mu,lv=self.prior_stats(t)
        return self._decode(t,mu+torch.exp(.5*lv)*z)
    def forward(self,t,m,sample=True):
        mu,lv=self.enc(m).chunk(2,1);lv=lv.clamp(-6,2)
        z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        return self._decode(t,z),mu,lv
def coarse(m):return F.avg_pool2d(m,4).flatten(1)
def shape_objective(model,t,m,cat,proto):
    p,mu,lv=model(t,m);pm,pl=model.prior_stats(t)
    kl=.5*(pl-lv+(lv.exp()+(mu-pm).square())*torch.exp(-pl)-1).mean()
    rec=F.binary_cross_entropy(p,m)+(1-(2*(p*m).sum((1,2,3))+1)/((p+m).sum((1,2,3))+1)).mean()
    z=torch.randn(len(t),32,device=t.device);a=model.decode(t,z);b=model.decode(t,-z)
    pa=coarse(a);pb=coarse(b)
    # Fixed, source-balanced real shape prototypes, only fit sources.
    # Four distinct category prototypes; not an independent semantic classifier.
    logits=F.normalize(pa,dim=1)@F.normalize(proto,dim=1).T/.10
    contrast=F.cross_entropy(logits,cat)
    latent=F.smooth_l1_loss(model.latent_recover(pa),z)
    diversity=F.relu(.06-(pa-pb).abs().mean(1)).mean()
    area=F.l1_loss(pa.mean(1),proto[cat].mean(1))
    # Keep prior maps near binary without prescribing shape templates.
    sharp=(a*(1-a)).mean()
    return rec+.10*kl+.5*contrast+latent+4*diversity+area+.1*sharp
class V8Layout(V7Layout):
    def forward(self,t):
        a=self.arr(self.text(t))
        # Positive horizontal displacement and signed vertical displacement.
        delta=torch.stack([.06+1.44*a[:,2].sigmoid(),1.50*a[:,3].tanh()],1)
        mid=a[:,:2].tanh()*(.9-delta.abs()/2)
        centers=torch.stack([mid-delta/2,mid+delta/2],1)
        ext=.08+.84*a[:,4:].reshape(-1,2,2).sigmoid()
        return torch.cat([centers,ext],2)
def layout_objective(p,target,l):
    pd=p[:,1,:2]-p[:,0,:2];td=target[:,1,:2]-target[:,0,:2]
    ratio=pd[:,1].abs()/(pd[:,0].abs()+pd[:,1].abs()+1e-6)
    # Soft orientation constraints, not fixed layout by construction.
    ang= torch.where(l==0,F.relu(ratio-.2113),F.relu(.366-ratio)+F.relu(ratio-.634))
    return F.smooth_l1_loss(p,target)+F.smooth_l1_loss(pd,td)+.20*ang.mean()
class V8Texture(V7Texture):
    def __init__(self,v):
        super().__init__(v)
        # Initialize residual output at zero (constant palette reference).
        nn.init.zeros_(self.dec[-2].weight);nn.init.zeros_(self.dec[-2].bias)
def texture_objective(p,m,r):
    loss=mae(p,m,r).mean()
    for s in (2,4,8):
        w=F.avg_pool2d(m,s)
        a=F.avg_pool2d(p*m,s);b=F.avg_pool2d(r*m,s)
        loss=loss+.25*(a-b).abs().sum()/(3*w.sum().clamp_min(1))
    # Mask both sides of a finite difference; do not supervise artificial edges.
    wx=m[:,:,:,1:]*m[:,:,:,:-1];wy=m[:,:,1:,:]*m[:,:,:-1,:]
    dx=((p[:,:,:,1:]-p[:,:,:,:-1])-(r[:,:,:,1:]-r[:,:,:,:-1])).abs()*wx
    dy=((p[:,:,1:,:]-p[:,:,:-1,:])-(r[:,:,1:,:]-r[:,:,:-1,:])).abs()*wy
    return loss+.25*(dx.sum()+dy.sum())/(3*(wx.sum()+wy.sum()).clamp_min(1))

def main(root,dry,config):
    checks=json.loads((root/'SHA256SUMS.json').read_text())
    assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in checks.items())
    d=dict(np.load(root/'components.npz'));qc=json.loads((root/'qc.json').read_text())
    vocab=json.loads((root/'vocab.json').read_text());v=len(vocab)+2
    assert not set(d['source'][d['split']==0])&set(d['source'][d['split']==1])
    assert not set(d['pair_source'][d['pair_split']==0])&set(d['pair_source'][d['pair_split']==1])
    dev='cpu' if dry else 'cuda'
    if dry:torch.set_num_threads(2)
    else:assert Path('/kaggle/input').is_dir() and torch.cuda.is_available()
    torch.manual_seed(42);rng=random.Random(42)
    def t(k,idx):return torch.from_numpy(d[k][idx]).to(dev)
    def imgs(idx):return t('txt',idx).long(),t('mask',idx).float().unsqueeze(1),t('rgb',idx).float().permute(0,3,1,2)/255
    fit=np.flatnonzero(d['split']==0);audit=np.flatnonzero(d['split']==1);pf=np.flatnonzero(d['pair_split']==0);pa=np.flatnonzero(d['pair_split']==1)
    if config=='matched':
        fit=fit[d['new_shape'][fit]==0];pf=pf[d['new_pair'][pf]==0]
    assert len(fit)==(35 if config=='matched' else qc['fit_targets'])
    branches={'shape':V8Shape(v).to(dev),'layout':V8Layout(v).to(dev),'texture':V8Texture(v).to(dev)}
    _,fm,_=imgs(fit)
    proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][fit]==k)&(d['source'][fit]==i))]).mean(0) for i in np.unique(d['source'][fit][d['cat'][fit]==k])]).mean(0) for k in range(4)])
    # Source-balanced selection within each class, and within each layout stratum.
    def batch(pair=False):
        pool=pf if pair else fit;cat=d['pair_cat'] if pair else d['cat'];src=d['pair_source'] if pair else d['source']
        strata=[pool[(cat[pool]==k)&(d['pair_layout'][pool]==l)] for k in range(4) for l in range(2)] if pair else [pool[cat[pool]==k] for k in range(4)]
        out=[]
        for x in strata:
            if len(x):
                i=rng.choice(sorted(set(src[x].tolist())));out.append(rng.choice(x[src[x]==i].tolist()))
        return np.array(out)
    def loss(name,model):
        idx=batch(name=='layout')
        if name=='layout':return layout_objective(model(t('pair_txt',idx).long()),t('pair_target',idx).float(),t('pair_layout',idx).long())
        txt,m,r=imgs(idx)
        if name=='shape':
            return shape_objective(model,txt,m,t("cat",idx).long(),proto)
        p,_=model(txt,m,r);return texture_objective(p,m,r)
    if dry:
        out={}
        for n,m in branches.items():
            l=loss(n,m);l.backward();g=sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None)**.5
            assert torch.isfinite(l) and 0<g<float('inf')
            out[n]=dict(loss=float(l.detach()),grad_norm=g,params=sum(p.numel() for p in m.parameters()))
        print(json.dumps(dict(status='PASS',optimizer_steps=0,branches=out),indent=2));Path(__file__).with_name('V8_'+config+'_SMOKE.json').write_text(json.dumps(out,indent=2));return
    O=Path('/kaggle/working/v8_components')/config;O.mkdir(exist_ok=False,parents=True)
    log=[];start=time.monotonic()
    for n,m in branches.items():
        opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=3e-4)
        m.train()
        for step in range(1,201):
            opt.zero_grad(set_to_none=True);l=loss(n,m);assert torch.isfinite(l);l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
            if step%20==0:
                row=dict(branch=n,step=step,loss=float(l.detach()));log.append(row);print(row,flush=True)
        torch.save(dict(branch=n,steps=200,seed=42,config=config,state=m.state_dict(),vocab=vocab),O/f'{n}_step200.pt');m.eval()
    results={}
    with torch.inference_mode():
        txt,m,r=imgs(audit);pred,_,_=branches['shape'](txt,m,False)
        # Class-average silhouette baseline, each fit source weighted equally.
        _,fm,_=imgs(fit)
        means=[]
        for k in d['cat'][audit]:
            masks=[fm[np.flatnonzero((d['cat'][fit]==k)&(d['source'][fit]==i))].mean(0) for i in np.unique(d['source'][fit][d['cat'][fit]==k])]
            means.append(torch.stack(masks).mean(0))
        bm=torch.stack(means)
        results['shape']=dict(audit_source_macro_dice=aggregate(dice(pred,m),d['source'][audit]),baseline_dice=aggregate(dice(bm,m),d['source'][audit]),audit_source_macro_iou=aggregate(iou(pred,m),d['source'][audit]),baseline_iou=aggregate(iou(bm,m),d['source'][audit]),per_class={str(k):float(dice(pred,m)[d['cat'][audit]==k].mean()) for k in range(4)})
        # Prior-sampled masks and nearest-fit IoU: diagnostic, not novelty.
        z=torch.randn(len(audit),32,device=dev);prior=branches['shape'].decode(txt,z)
        near=[]
        for j,k in enumerate(d['cat'][audit]):
            f=fm[np.flatnonzero(d['cat'][fit]==k)];near.append(float(iou(prior[j:j+1].expand_as(f),f).max()))
        results['shape'].update(prior_mean_foreground=float((prior>=.5).float().mean()),prior_mean_nearest_fit_iou=float(np.mean(near)))
        tx,base=branches['texture'](txt,m,r)
        results['texture']=dict(audit_source_macro_masked_mae=aggregate(mae(tx,m,r),d['source'][audit]),palette_baseline_mae=aggregate(mae(base,m,r),d['source'][audit]))
        p=branches['layout'](t('pair_txt',pa).long());target=t('pair_target',pa).float()
        b=[]
        for k,l in zip(d['pair_cat'][pa],d['pair_layout'][pa]):
            sel=pf[(d['pair_cat'][pf]==k)&(d['pair_layout'][pf]==l)]
            assert len(sel);b.append(t('pair_target',sel).float().mean(0))
        basep=torch.stack(b)
        def posrm(x):return ((x[:,:,:2]-target[:,:,:2]).square().mean((1,2))).sqrt()*64
        def orient(x):
            q=x[:,1,:2]-x[:,0,:2];ang=torch.rad2deg(torch.atan2(q[:,1].abs(),q[:,0].abs()))
            return torch.where(ang<=15,0,torch.where((ang>=30)&(ang<=60),1,2))
        labs=t('pair_layout',pa)
        results['layout']=dict(audit_source_macro_center_rmse_px=aggregate(posrm(p),d['pair_source'][pa]),mean_position_baseline_rmse_px=aggregate(posrm(basep),d['pair_source'][pa]),local_orientation_accuracy=float((orient(p)==labs).float().mean()),baseline_orientation_accuracy=float((orient(basep)==labs).float().mean()),audit_pairs=len(pa),audit_sources=len(set(d['pair_source'][pa])))
        # Private panel uses actual held audit masks/crops, never publish without review.
        sheet=Image.new('RGB',(5*80,len(audit)*76),'white');dr=ImageDraw.Draw(sheet)
        for j in range(len(audit)):
            for i,x in enumerate([m,pred,prior,r*m,tx*m]):
                y=x[j];y=y.expand(3,-1,-1) if y.shape[0]==1 else y
                sheet.paste(Image.fromarray(y.permute(1,2,0).mul(255).byte().cpu().numpy()),(i*80,j*76+12))
            dr.text((0,j*76),str(j),fill='black')
        sheet.save(O/'PRIVATE_COMPONENT_REVIEW.png')
        names=['bunga','burung','roset','belah ketupat'];pr={};panel=Image.new('RGB',(640,360),'white');pen=ImageDraw.Draw(panel);all_masks=[]
        zz=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
        for k,name in enumerate(names):
            ids=[vocab[w] for w in ['motif']+name.split()];tt=torch.tensor([ids+[0]*(12-len(ids))]*8,device=dev)
            soft=branches['shape'].decode(tt,zz);aa=soft>=.5;all_masks.append(aa)
            near=fm[np.flatnonzero(d['cat'][fit]==k)]
            sims=[float(iou(soft[j:j+1].expand_as(near),near).max()) for j in range(8)]
            pair=[float(iou(soft[i:i+1],soft[j:j+1])[0]) for i in range(8) for j in range(i+1,8)]
            pr[name]=dict(samples=8,foreground_fraction=float(aa.float().mean()),empty_masks=int((aa.sum((1,2,3))==0).sum()),mean_pairwise_iou=float(np.mean(pair)),mean_nearest_fit_iou=float(np.mean(sims)),max_nearest_fit_iou=max(sims))
            for j in range(8):
                im=Image.fromarray(aa[j,0].byte().cpu().numpy()*255);im.save(O/f'prior_{k}_{j}.png');panel.paste(im.convert('RGB'),(j*80,k*90+18));pen.text((j*80,k*90),f'{name[:7]} {j}',fill='black')
        cross=[float(iou(all_masks[i].float(),all_masks[j].float()).mean()) for i in range(4) for j in range(i+1,4)]
        results['prior']=dict(per_category=pr,mean_cross_category_same_latent_iou=float(np.mean(cross)))
        panel.save(O/'PRIOR_ONLY_REVIEW.png')
    (O/'training.json').write_text(json.dumps(log,indent=2))
    (O/'results.json').write_text(json.dumps(dict(status='COMPLETE_COMPONENT_DIAGNOSTIC',steps_per_branch=200,seed=42,config=config,fit_sources=len(set(d['source'][fit])),fit_targets=len(fit),fit_pairs=len(pf),device=torch.cuda.get_device_name(),elapsed_seconds=time.monotonic()-start,qc=qc,metrics=results,scope='Exploratory component diagnostic; frozen internal V7 audit. No expert/official test. Shape/texture reconstruction uses target inputs. Prior-only is separate; not full GAN.'),indent=2))
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args()
    root=Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('components.npz')).parent
    for config in ('matched','expanded'):main(root,a.dry,config)
