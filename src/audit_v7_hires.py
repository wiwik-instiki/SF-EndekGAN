"""High-resolution weak shape proposals. Train-only; no optimization."""
from pathlib import Path
import json,hashlib,cv2,numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent;O=P/'V7_HIRES_QC_PRIVATE';O.mkdir(exist_ok=True)
rows=json.loads((P/'TECHNICAL_PILOT_MANIFEST.json').read_text(encoding='utf-8'))
draft=json.loads((P/'V6_REPEAT_QC_PRIVATE/VISUAL_DRAFT_BOXES_60_REVISED.json').read_text())
assert len(rows)==295 and all(r['split']=='train' for r in rows)
cv2.setNumThreads(1)
def subtype(r):
    s=r['visual_draft_label']
    if r['category']==0 and 'floral' in s:return 0
    if r['category']==1 and s in ('bird silhouette','bird-like figure','bird-like silhouette','paired bird region'):return 1
    if r['category']==2 and s in ('radial rosette-like','radial ornament','radial ornamental form'):return 2
    if r['category']==3 and 'diamond' in s:return 3
    return -1
def shape(im,box):
    x,y,X,Y=[2*v for v in box];pad=max(8,round(.25*max(X-x,Y-y)))
    a,b,c,e=max(0,x-pad),max(0,y-pad),min(256,X+pad),min(256,Y+pad)
    crop=im[b:e,a:c].copy()
    # Border-color separation, preserving disconnected components. GrabCut with soft seeds.
    lab=cv2.cvtColor(crop,cv2.COLOR_RGB2LAB).astype('float32')
    inside=np.zeros(crop.shape[:2],bool);inside[y-b:Y-b,x-a:X-a]=True
    if inside.all() or (~inside).sum()<20:return None
    bg=lab[~inside];med=np.median(bg,axis=0)
    dist=np.linalg.norm(lab-med,axis=2)
    threshold=max(12,float(np.percentile(dist[~inside],80)))
    gc=np.full(inside.shape,cv2.GC_BGD,np.uint8);gc[inside]=cv2.GC_PR_BGD
    gc[inside&(dist>=threshold)]=cv2.GC_PR_FGD
    if not (gc==cv2.GC_PR_FGD).any():return None
    try:
        cv2.setRNGSeed(42);cv2.grabCut(crop,gc,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_MASK)
    except cv2.error:return None
    m=((gc==1)|(gc==3)).astype(np.uint8)[y-b:Y-b,x-a:X-a]
    frac=m.mean()
    if not .08<=frac<=.88:return None
    n,l,st,_=cv2.connectedComponentsWithStats(m,8)
    if n<2:return None
    # discard tiny isolated speckles only; preserve true multi-part forms
    for j in range(1,n):
        if st[j,4]<max(5,.008*m.sum()):m[l==j]=0
    if m.sum()==0:return None
    border=np.concatenate([m[0],m[-1],m[:,0],m[:,-1]]).mean()
    if border>.55:return None
    src=im[y:Y,x:X];h,w=m.shape;scale=56/max(h,w);nh,nw=max(1,round(h*scale)),max(1,round(w*scale));yy,xx=(64-nh)//2,(64-nw)//2
    mask=np.zeros((64,64),np.uint8);rgb=np.zeros((64,64,3),np.uint8)
    mask[yy:yy+nh,xx:xx+nw]=cv2.resize(m,(nw,nh),interpolation=cv2.INTER_NEAREST)
    rgb[yy:yy+nh,xx:xx+nw]=cv2.resize(src,(nw,nh),interpolation=cv2.INTER_AREA)
    return mask,rgb,float(frac),float(border)
rec=[];ms=[];rg=[]
for r in draft:
    k=subtype(r)
    if k<0:continue
    i=r['index'];f=Path(rows[i]['image_path'])
    assert hashlib.sha256(f.read_bytes()).hexdigest()==rows[i]['image_sha256']
    im=np.asarray(Image.open(f).convert('RGB'));assert im.shape==(256,256,3)
    for j,box in enumerate(r['boxes']):
        z=shape(im,box)
        if z is None:continue
        m,rgb,frac,border=z;rec.append(dict(source=i,subtype=k,box=box,box_index=j,foreground_fraction=frac,border_fraction=border));ms.append(m);rg.append(rgb)
for k in range(4):
    ids=[i for i,r in enumerate(rec) if r['subtype']==k]
    sheet=Image.new('RGB',(6*138,max(1,(len(ids)+5)//6)*88),'white');dr=ImageDraw.Draw(sheet)
    for j,i in enumerate(ids):
        x=j%6*138;y=j//6*88;sheet.paste(Image.fromarray(rg[i]),(x,y+18));sheet.paste(Image.fromarray(ms[i]*255).convert('RGB'),(x+66,y+18));dr.text((x,y),f"{i}: {rec[i]['source']}/{rec[i]['box_index']}",fill='black')
    sheet.save(O/f'hires_cat{k}.png')
np.savez_compressed(O/'candidates.npz',masks=np.asarray(ms),rgb=np.asarray(rg))
(O/'candidates.json').write_text(json.dumps(rec,indent=2))
q=dict(candidates=len(rec),sources=len(set(r['source'] for r in rec)),per_class={str(k):dict(candidates=sum(r['subtype']==k for r in rec),sources=len(set(r['source'] for r in rec if r['subtype']==k))) for k in range(4)},source_resolution=256,scope='Weak foreground proposals. No ground truth, no optimizer.')
(O/'qc.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
