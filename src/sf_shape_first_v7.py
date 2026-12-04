"""V7 shape-first component prototype; not trained. Source masks are weak proposals."""
import torch
from torch import nn
import torch.nn.functional as F

class ShapeFirst(nn.Module):
    def __init__(self):
        super().__init__()
        self.kind=nn.Embedding(4,24)
        self.encoder=nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(16,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(4096,64))
        self.fc=nn.Linear(32+24,64*8*8)
        self.decoder=nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1))
        self.layout_kind=nn.Embedding(2,8)
        self.arranger=nn.Sequential(nn.Linear(24+8+16,64),nn.SiLU(),nn.Linear(64,8))
        self.texture_fc=nn.Linear(24+16,16*8*8)
        self.texture_decoder=nn.Sequential(nn.ConvTranspose2d(16,16,4,2,1),nn.SiLU(),nn.ConvTranspose2d(16,8,4,2,1),nn.SiLU(),nn.ConvTranspose2d(8,3,4,2,1),nn.Tanh())
    def posterior(self,m,eps):
        mu,lv=self.encoder(m).chunk(2,dim=1);lv=lv.clamp(-6,2)
        return mu+eps*torch.exp(.5*lv),mu,lv
    def shape(self,kind,z):
        return self.decoder(self.fc(torch.cat([self.kind(kind),z],1)).reshape(-1,64,8,8)).sigmoid()
    def spatial(self,kind,layout,z):
        # Two-instance local composition, not an entire verified textile repeat lattice.
        a=self.arranger(torch.cat([self.kind(kind),self.layout_kind(layout),z],1)).reshape(-1,2,4)
        center=a[:,:,:2].sigmoid()*1.6-.8
        extent=.12+.60*a[:,:,2:].sigmoid()
        return torch.cat([center,extent],2)
    def texture(self,kind,z,palette):
        return (palette[:,:,None,None]+.20*self.texture_decoder(self.texture_fc(torch.cat([self.kind(kind),z],1)).reshape(-1,16,8,8))).clamp(0,1)
    def compose(self,shape,texture,placement,bg):
        # Spatial affine inverse: normalized source coordinates = (output-center)/extent.
        b=shape.shape[0];p=placement.reshape(-1,4);c=p[:,:2];s=p[:,2:];zero=torch.zeros_like(s[:,0])
        theta=torch.stack([1/s[:,0],zero,-c[:,0]/s[:,0],zero,1/s[:,1],-c[:,1]/s[:,1]],1).reshape(-1,2,3)
        grid=F.affine_grid(theta,(b*2,1,128,128),align_corners=False)
        alpha=F.grid_sample(shape.repeat_interleave(2,0),grid,align_corners=False).reshape(b,2,1,128,128)
        colors=F.grid_sample((shape*texture).repeat_interleave(2,0),grid,align_corners=False).reshape(b,2,3,128,128)
        canvas=bg[:,:,None,None].expand(b,3,128,128)
        for i in range(2):canvas=canvas*(1-alpha[:,i])+colors[:,i]
        union=1-(1-alpha[:,0])*(1-alpha[:,1])
        return canvas,union,alpha

def shape_loss(pred,target,mu,lv):
    dice=1-(2*(pred*target).sum((1,2,3))+1)/((pred+target).sum((1,2,3))+1)
    return F.binary_cross_entropy(pred,target)+dice.mean()+.01*.5*(mu.square()+lv.exp()-1-lv).mean()

if __name__=='__main__':
    from pathlib import Path
    import numpy as np,json,itertools
    from PIL import Image,ImageDraw
    P=Path(__file__).resolve().parent;O=P/'V7_SHAPE_QC_PRIVATE'
    a=np.load(O/'shape_candidates.npz');r=json.loads((O/'shape_candidates.json').read_text())
    torch.manual_seed(42);torch.set_num_threads(2)
    ids=[0,8,9,11]
    mask=torch.from_numpy(a['masks'][ids]).float().unsqueeze(1)
    rgb=torch.from_numpy(a['rgb'][ids]).float().permute(0,3,1,2)/255
    kinds=torch.tensor([r[i]['subtype'] for i in ids])
    M=ShapeFirst()
    z,mu,lv=M.posterior(mask,torch.randn(4,32));pred=M.shape(kinds,z)
    ls=shape_loss(pred,mask,mu,lv)
    pal=(rgb*mask).sum((2,3))/mask.sum((2,3)).clamp_min(1)
    t=M.texture(kinds,torch.randn(4,16),pal)
    lt=((t-rgb).abs()*mask).sum()/(3*mask.sum())
    # Actual same-source local horizontal and diagonal pairs, not global layout labels.
    pairs=[]
    for i,j in itertools.combinations(range(len(r)),2):
        x,y=r[i],r[j]
        if x['source']!=y['source']:continue
        ab=np.array([x['box'],y['box']],dtype=np.float32).reshape(2,2,2)
        c=ab.mean(1);d=c[1]-c[0];ang=np.degrees(np.arctan2(abs(d[1]),abs(d[0])))
        if np.linalg.norm(d)<12 or not (ang<=15 or 30<=ang<=60):continue
        order=np.argsort(c[:,0]);ab=ab[order];c=c[order]
        target=np.concatenate([c/64-1,(ab[:,1]-ab[:,0])/128],axis=1)
        pairs.append((x['subtype'],int(ang>15),target,x['source']))
    assert pairs
    pk=torch.tensor([x[0] for x in pairs]);pl=torch.tensor([x[1] for x in pairs]);targets=torch.tensor(np.stack([x[2] for x in pairs]))
    # Zero latent for paired-position reconstruction test; no inference skill implied.
    pp=M.spatial(pk,pl,torch.zeros(len(pairs),16));lp=F.smooth_l1_loss(pp,targets)
    bg=torch.full((4,3),.045);placement=M.spatial(kinds,torch.zeros(4,dtype=torch.long),torch.zeros(4,16))
    image,union,_=M.compose(pred,t,placement,bg)
    # Exact structural invariance under palette and texture intervention.
    t2=M.texture(kinds,torch.randn(4,16),1-pal);image2,union2,_=M.compose(pred,t2,placement,bg)
    assert torch.equal(union,union2) and not torch.equal(image,image2)
    # Layout intervention modifies composite positions, not local shape.
    alt=M.spatial(kinds,torch.ones(4,dtype=torch.long),torch.zeros(4,16))
    image3,union3,_=M.compose(pred,t,alt,bg)
    assert not torch.equal(union,union3)
    loss=ls+lt+lp+.1*image.mean()
    assert torch.isfinite(loss);loss.backward()
    def grad(mods):return sum(float(p.grad.square().sum()) for m in mods for p in m.parameters() if p.grad is not None)**.5
    gs=grad([M.encoder,M.fc,M.decoder]);gp=grad([M.layout_kind,M.arranger]);gt=grad([M.texture_fc,M.texture_decoder])
    assert all(0<x<float('inf') for x in (gs,gp,gt))
    # Isolate deterministic renderer with actual weak masks to verify placement mechanism.
    # This is NOT generation from text, NOT learned output, and uses real mask at inference for this test only.
    pos=torch.tensor([[[-.45,-.3,.30,.30],[.45,-.3,.30,.30]]]*4)
    diag=torch.tensor([[[-.45,-.45,.30,.30],[.45,.45,.30,.30]]]*4)
    fg=torch.tensor([[.85,.10,.12]]*4)[:,:,None,None].expand(-1,-1,64,64)
    h,hm,_=M.compose(mask,fg,pos,bg);v,vm,_=M.compose(mask,fg,diag,bg)
    blue=torch.tensor([[.10,.24,.85]]*4)[:,:,None,None].expand(-1,-1,64,64)
    bi,bm,_=M.compose(mask,blue,pos,bg);assert torch.equal(hm,bm) and not torch.equal(hm,vm)
    sheet=Image.new('RGB',(4*150,4*148),'white');draw=ImageDraw.Draw(sheet)
    for i in range(4):
        for j,(name,x) in enumerate([('source weak mask',mask.expand(-1,3,-1,-1)),('horizontal',h),('diagonal',v),('recolor',bi)]):
            ar=x[i].detach().permute(1,2,0).mul(255).byte().numpy()
            im=Image.fromarray(ar).resize((128,128));sheet.paste(im,(j*150,i*148+18));draw.text((j*150,i*148),name,fill='black')
    sheet.save(O/'V7_RENDERER_DIAGNOSTIC_PRIVATE.png')
    q=dict(status='PASS_REAL_DATA_COMPONENT_SMOKE',shape_loss=float(ls.detach()),texture_loss=float(lt.detach()),placement_loss=float(lp.detach()),gradient_norms=dict(shape=gs,placement=gp,texture=gt),parameter_count=sum(p.numel() for p in M.parameters()),pair_count=len(pairs),pair_sources=len(set(x[3] for x in pairs)),horizontal_pairs=sum(x[1]==0 for x in pairs),diagonal_pairs=sum(x[1]==1 for x in pairs),pair_class_counts={str(k):sum(x[0]==k for x in pairs) for k in range(4)},palette_structure_exact_invariance=True,layout_intervention_changes_composite=True,optimizer_steps=0,scope='Untrained components; renderer panel uses actual weak masks and explicit positions only. Not text-to-image, not learned arrangement, no semantic validation.')
    (O/'V7_COMPONENT_SMOKE.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
