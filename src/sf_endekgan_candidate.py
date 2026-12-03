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
class AdaIN(nn.Module):
    def __init__(self,ch):
        super().__init__();self.style=nn.Linear(128,2*ch);nn.init.zeros_(self.style.weight);nn.init.zeros_(self.style.bias)
    def forward(self,x,c):
        a,b=self.style(c).chunk(2,1)
        return F.instance_norm(x)*(1+a[:,:,None,None])+b[:,:,None,None]
class ResidualUp(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.c1=nn.Conv2d(cin,cout,3,padding=1);self.c2=nn.Conv2d(cout,cout,3,padding=1)
        self.a1=AdaIN(cout);self.a2=AdaIN(cout);self.skip=nn.Conv2d(cin,cout,1)
    def forward(self,x,c):
        x=F.interpolate(x,scale_factor=2,mode='nearest')
        y=F.leaky_relu(self.a1(self.c1(x),c),.2)
        y=self.a2(self.c2(y),c)
        return F.leaky_relu((y+self.skip(x))*2**-.5,.2)
class Generator(nn.Module):
    def __init__(self):
        super().__init__();self.fc=nn.Linear(100+128,256*4*4)
        self.blocks=nn.ModuleList(ResidualUp(a,b) for a,b in zip([256,256,128,64,32],[256,128,64,32,32]))
        self.rgb=nn.Conv2d(32,3,3,padding=1)
    def forward(self,z,c):
        x=self.fc(torch.cat([z,c],1)).reshape(-1,256,4,4)
        for b in self.blocks:x=b(x,c)
        return self.rgb(x).tanh()
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__();chs=[3,32,64,128,256,256]
        self.blocks=nn.Sequential(*[m for a,b in zip(chs,chs[1:]) for m in [nn.utils.spectral_norm(nn.Conv2d(a,b,4,2,1)),nn.LeakyReLU(.2)]])
        self.out=nn.utils.spectral_norm(nn.Linear(256,1));self.cond=nn.Linear(128,256,bias=False);self.image_proj=nn.Linear(256,128)
    def forward(self,x,c):
        h=self.blocks(x).mean((2,3));score=self.out(h).squeeze(1)+(h*self.cond(c)).sum(1)/(256**.5)
        return score,F.normalize(self.image_proj(h),dim=1)
def contrastive(image_features,text_features,allowed,temp=.07):
    # allowed must include each positive diagonal; mask same-source or semantically equivalent negatives
    s=image_features@F.normalize(text_features,dim=1).T/temp
    if not allowed.diag().all() or not (allowed.sum(0)>1).all() or not (allowed.sum(1)>1).all():raise ValueError('Insufficient valid negatives')
    s=s.masked_fill(~allowed,float('-inf'));labels=torch.arange(len(s),device=s.device)
    return .5*(F.cross_entropy(s,labels)+F.cross_entropy(s.T,labels))
if __name__=='__main__':
    import json
    from pathlib import Path
    torch.set_num_threads(4);torch.manual_seed(42)
    # synthetic token IDs are for shape checks only; not an actual tokenizer or generated motif
    E=SemanticStudent(4096).eval();G=Generator().eval();D=Discriminator().eval()
    ids=torch.tensor([[1,2,3,0],[4,5,6,7]])
    with torch.inference_mode():
        c,t=E(ids);x=G(torch.randn(2,100),c);score,v=D(x,c);loss=contrastive(v,c,torch.ones(2,2,dtype=torch.bool))
    assert x.shape==(2,3,128,128) and c.shape==(2,128) and t.shape==(2,384) and score.shape==(2,) and torch.isfinite(loss)
    result=dict(status='SHAPE_SMOKE_PASS',device='cpu',image_shape=list(x.shape),student_shape=list(c.shape),teacher_projection_shape=list(t.shape),trainable_parameters={name:sum(p.numel() for p in model.parameters()) for name,model in [('student',E),('generator',G),('discriminator',D)]},dummy_vocab_size=4096,optimizer_steps=0,trained_checkpoint=False,semantic_validated=False)
    Path(__file__).with_name('SF_ARCHITECTURE_SMOKE.json').write_text(json.dumps(result,indent=2))
    print(result)
