"""Text-only SF-EndekGAN readiness smoke, real train candidates, zero optimizer steps."""
from pathlib import Path
import csv,json,re,hashlib
from collections import Counter
import numpy as np
from PIL import Image
import torch
from sf_endekgan_candidate import SemanticStudent,Generator,Discriminator,contrastive
P=Path(__file__).resolve().parent; R=P.parent
Q=R/'03_DATASET'/'CONDITIONAL_READINESS'
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=[r for r in csvrows(Q/'TRAIN_ANNOTATION_QUEUE.csv') if r['priority']=='PILOT_48']
assert len(rows)==48 and len({r['source_sha256'] for r in rows})==48
assert Counter(r['category'] for r in rows)==dict.fromkeys(('flora','fauna','dekoratif','geometris'),12)
manifest={r['source_sha256']:r for r in json.loads((P/'TECHNICAL_PILOT_MANIFEST.json').read_text())}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for r in rows:
    m=manifest[r['source_sha256']]
    assert m['split']=='train' and sha(r['image_path'])==m['image_sha256']
    assert r['draft_caption'].strip()
def tokenize(s):return re.findall(r'[^\W_]+',s.casefold(),flags=re.UNICODE)
tokens=[tokenize(r['draft_caption']) for r in rows]
vocab={w:i+2 for i,w in enumerate(sorted(set(w for t in tokens for w in t)))}
assert all(0<len(t)<=64 for t in tokens)
def encode(texts):
    ts=[tokenize(t) for t in texts]
    assert all(0<len(t)<=64 for t in ts)
    return torch.tensor([[vocab.get(w,1) for w in t]+[0]*(64-len(t)) for t in ts])
# Test eight candidates, two per category; no external labels as model input.
sel=[r for k in ('flora','fauna','dekoratif','geometris') for r in rows if r['category']==k]
sel=[sel[12*k+j] for k in range(4) for j in range(2)]
ids=encode([r['draft_caption'] for r in sel])
x=torch.tensor(np.stack([np.asarray(Image.open(r['image_path']).convert('RGB').resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32) for r in sel])).permute(0,3,1,2)/127.5-1
# Same-category examples excluded as potential false negatives; positive diagonal retained.
allowed=torch.tensor([[i==j or a['category']!=b['category'] for j,b in enumerate(sel)] for i,a in enumerate(sel)])
torch.manual_seed(42);torch.set_num_threads(2)
E=SemanticStudent(len(vocab)+2);G=Generator();D=Discriminator()
z=torch.randn(len(sel),100)
# Discriminator routing: text and generated images detached.
c,_=E(ids);fake=G(z,c)
real_score,real_emb=D(x,c.detach());fake_score,_=D(fake.detach(),c.detach())
d_loss=torch.relu(1-real_score).mean()+torch.relu(1+fake_score).mean()+contrastive(real_emb,c.detach(),allowed)
d_loss.backward()
assert all(p.grad is None for p in E.parameters()) and all(p.grad is None for p in G.parameters())
dg=sum(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0) for p in D.parameters())
assert dg>0 and all(p.grad is None or torch.isfinite(p.grad).all() for p in D.parameters())
# Generator routing: freeze discriminator parameters, keep gradients through its input.
D.zero_grad(set_to_none=True);D.requires_grad_(False)
c,_=E(ids);fake=G(z,c);score,emb=D(fake,c)
g_loss=-score.mean()+contrastive(emb,c,allowed)
g_loss.backward()
assert all(p.grad is None for p in D.parameters())
counts={name:sum(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0) for p in model.parameters()) for name,model in [('E',E),('G',G)]}
assert all(v>0 for v in counts.values()) and all(p.grad is None or torch.isfinite(p.grad).all() for model in (E,G) for p in model.parameters())
with torch.no_grad():
    E.eval();G.eval()
    c,_=E(ids);out=G(z,c);assert out.shape==(8,3,128,128) and torch.isfinite(out).all()
    # Different real draft text, fixed latent: sensitivity only, not semantics.
    z0=z[:1].expand(8,-1);o=G(z0,c)
    response=float((o[0]-o[2]).abs().mean())
r=dict(status='TECHNICAL_SMOKE_PASS_DATA_GATE_HOLD',scope='unapproved draft captions, train-only real image input, random initialized models; no optimizer, no evaluation of generation quality',sources_verified=48,by_category=dict(Counter(r['category'] for r in rows)),unique_normalized_draft_captions=len(set(tuple(t) for t in tokens)),vocabulary_size=len(vocab)+2,max_tokens=max(map(len,tokens)),median_tokens=float(np.median(list(map(len,tokens)))),batch_size=8,image_shape=list(out.shape),valid_negatives_per_anchor=int(allowed.sum(1).min()-1),gradient_tensors=dict(D=dg,**counts),finite_losses=dict(D=float(d_loss.detach()),G=float(g_loss.detach())),fixed_noise_pixel_response=response,parameter_counts={name:sum(p.numel() for p in model.parameters()) for name,model in [('E',E),('G',G),('D',D)]},text_only_input=True,external_class_input=False,optimizer_steps=0,approved_data=0,distillation_implemented=False,morphology_branch_integrated=False,gan_training='HOLD',limitations=['Random-init technical graph test only, no semantic or efficiency claim','Cross-category negatives are a conservative proxy, not verified semantic equivalence','Draft vocabulary is not final approved training vocabulary','No model weights saved or user-visible synthetic images published'])
(Q/'T2I_TECHNICAL_PREFLIGHT.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
print(json.dumps(r,indent=2),flush=True)
