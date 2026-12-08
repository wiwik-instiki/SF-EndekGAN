"""SF-EndekGAN candidate RGB mechanisms; no training entry point. Structured-text pilot only."""
import re
import torch
from torch import nn
import torch.nn.functional as F
from sf_endekgan_candidate import Generator, Discriminator, contrastive

ARMS={"A":(False,0.,0.),"B":(True,0.,0.),"C":(True,1.,0.),"D":(True,1.,1.)}
ROLE_NAMES=("morfologi","palet","layout")
def tokenize(s):
    return re.findall(r"[^\W_]+",s.casefold(),flags=re.UNICODE)
def prompt(m,p,l):
    return f"morfologi: {m}; palet: {p}; layout: {l}"
def parse(s):
    a=s.split(";")
    if len(a)!=3:raise ValueError("structured pilot requires exactly three roles")
    values=[]
    for item,key in zip(a,ROLE_NAMES):
        k,sep,v=item.partition(":")
        if not sep or k.strip().casefold()!=key or not tokenize(v):raise ValueError("missing/invalid role")
        values.append(v.strip())
    return values
def make_vocab(texts):
    tokens={w for s in texts for v in parse(s) for w in tokenize(v)}
    # Fixed public grammar, not learned from validation/test.
    tokens.update(("merah","hijau","biru","dominan","persen"))
    tokens.update(str(i) for i in range(101))
    return {w:i+2 for i,w in enumerate(sorted(tokens))}
def encode(texts,vocab,max_len=64):
    ids=[];roles=[]
    for s in texts:
        t=[];r=[]
        for k,v in enumerate(parse(s),1):
            vs=tokenize(v);t.extend(vocab.get(w,1) for w in vs);r.extend([k]*len(vs))
        if len(t)>max_len:raise ValueError("prompt too long; never silently truncate")
        ids.append(t+[0]*(max_len-len(t)));roles.append(r+[0]*(max_len-len(r)))
    return torch.tensor(ids,dtype=torch.long),torch.tensor(roles,dtype=torch.long)

class RoleSemanticStudent(nn.Module):
    def __init__(self,vocab_size,max_len=64):
        super().__init__()
        self.emb=nn.Embedding(vocab_size,128,padding_idx=0)
        self.pos=nn.Parameter(torch.zeros(1,max_len,128))
        self.encoder=nn.TransformerEncoderLayer(128,4,256,dropout=0.,batch_first=True,norm_first=True)
        self.queries=nn.Linear(128,3)
        self.fuse=nn.Linear(512,128)
    def forward(self,ids,roles,role_aware):
        mask=ids.ne(0)
        if not torch.equal(mask,roles.ne(0)):raise ValueError("role/padding mismatch")
        if not all((roles==k).any(1).all() for k in (1,2,3)):raise ValueError("empty role")
        h=self.encoder(self.emb(ids)+self.pos[:,:ids.shape[1]],src_key_padding_mask=~mask)
        mean=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        score=self.queries(h).transpose(1,2)
        role_mask=(roles[:,None,:]==torch.arange(1,4,device=roles.device)[None,:,None]) if role_aware else mask[:,None,:].expand(-1,3,-1)
        attn=score.masked_fill(~role_mask,float("-inf")).softmax(-1)
        pooled=attn@h
        return self.fuse(torch.cat((mean,pooled.flatten(1)),dim=1))

def cycle(x):return x[:,[2,0,1]]
def hard_palette(x):
    # x is normalized RGB in [-1,1]; margins match uint8 audit.
    top,idx=x.topk(2,dim=1)
    keep=(x.amax(1)-x.amin(1)>=32/127.5)&(top[:,0]-top[:,1]>=8/127.5)
    count=torch.stack([((idx[:,0]==k)&keep).sum((1,2)) for k in range(3)],1).float()
    n=count.sum(1,keepdim=True)
    return count/n.clamp_min(1),keep.float().mean((1,2))
def palette_text(p):
    # Largest-remainder integer percentages; cyclic permutation applied to integer bins afterwards.
    x=p.detach().cpu()*100
    lo=x.floor().long()
    for i in range(len(lo)):
        rem=100-int(lo[i].sum())
        if rem<0 or rem>3:raise ValueError("invalid palette")
        lo[i,torch.argsort(x[i]-lo[i],descending=True)[:rem]]+=1
    return lo
def palette_phrase(v):
    return " ".join(f"{k} dominan {int(n)} persen" for k,n in zip(("merah","hijau","biru"),v))
def soft_palette(x,temperature=.10):
    # Small epsilon ensures finite grayscale features, not evidence of edit success.
    w=(x.amax(1)-x.amin(1)).clamp_min(0)
    q=(F.softmax(x/temperature,dim=1)*w[:,None]).sum((2,3))
    return q/q.sum(1,keepdim=True).clamp_min(1e-8)
def masked_mean(x,eligible):
    if eligible.dtype!=torch.bool or eligible.shape!=x.shape:raise ValueError("bad eligibility mask")
    return (x*eligible).sum()/eligible.sum().clamp_min(1)
def edit_losses(x,y,p,eligible,margin=.20):
    pp=p[:,[2,0,1]]
    eq=masked_mean((y-cycle(x)).abs().mean((1,2,3)),eligible)
    qx,qy=soft_palette(x),soft_palette(y)
    def rank(q,correct,wrong):
        return F.relu(margin-F.cosine_similarity(q,correct,dim=1)+F.cosine_similarity(q,wrong,dim=1))
    ranking=masked_mean(.5*(rank(qx,p,pp)+rank(qy,pp,p)),eligible)
    return eq,ranking
def edge_maps(x):
    return [(torch.linalg.vector_norm(torch.diff(x,dim=k),dim=1)/(12**.5)) for k in (2,3)]
@torch.no_grad()
def edit_metrics(x,y,p,eligible):
    px,cx=hard_palette(x);py,cy=hard_palette(y);pp=p[:,[2,0,1]]
    # Treat inadequate chroma coverage as maximum error, rather than passing gray outputs.
    tx=.5*(px-p).abs().sum(1);ty=.5*(py-pp).abs().sum(1)
    tx=torch.where(cx>=.10,tx,torch.ones_like(tx));ty=torch.where(cy>=.10,ty,torch.ones_like(ty))
    structural=.5*sum((a-b).abs().mean((1,2)) for a,b in zip(edge_maps(x),edge_maps(y)))
    return {"palette_tv_error":float(masked_mean(.5*(tx+ty),eligible)),
            "structure_error":float(masked_mean(structural,eligible)),
            "generated_low_chroma_pairs":int(((cx<.10)|(cy<.10))[eligible].sum()),
            "eligible_pairs":int(eligible.sum())}
def global_allowed(categories):
    # Same class (including transformed same source) excluded conservatively except diagonal positives.
    return torch.tensor([[i==j or a!=b for j,b in enumerate(categories)] for i,a in enumerate(categories)],dtype=torch.bool)
def d_objective(D,real,fake,c,allowed):
    rs,rv=D(real,c.detach());fs,_=D(fake.detach(),c.detach())
    return F.relu(1-rs).mean()+F.relu(1+fs).mean()+contrastive(rv,c.detach(),allowed)
def g_objective(D,fake,c,allowed,p,eligible,arm):
    _,wr,we=ARMS[arm]
    score,v=D(fake,c)
    x,y=fake.chunk(2,0)
    eq,rank=edit_losses(x,y,p,eligible)
    adv=-score.mean();align=contrastive(v,c,allowed)
    return adv+align+wr*rank+we*eq,{"adv":adv,"global_alignment":align,"E1":eq,"E2":rank}
