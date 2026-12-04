"""V7 train-only shape-candidate extraction; no semantic masks or expert labels."""
from pathlib import Path
import json,hashlib,cv2,numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent;O=P/'V7_SHAPE_QC_PRIVATE';O.mkdir(exist_ok=True)
D=np.load(P/'KAGGLE_TECHNICAL_V3_PRIVATE/train_arrays.npz')
rows=json.loads((P/'V6_REPEAT_QC_PRIVATE/VISUAL_DRAFT_BOXES_60_REVISED.json').read_text())
# Restrict labels to actual visual-draft appearance. Exclude broad fauna/ornamental proxies.
def subtype(r):
    s=r['visual_draft_label']
    if r['category']==0 and ('floral' in s):return 0
    if r['category']==1 and s in ('bird silhouette','bird-like figure','bird-like silhouette','paired bird region'):return 1
    if r['category']==2 and s in ('radial rosette-like','radial ornament','radial ornamental form'):return 2
    if r['category']==3 and 'diamond' in s:return 3
    return -1
def extract(im,box):
    x,y,X,Y=box
    # GrabCut in context; box is approximate, not pixel ground truth.
    pad=max(4,int(.20*max(X-x,Y-y)))
    a,b,c,e=max(0,x-pad),max(0,y-pad),min(128,X+pad),min(128,Y+pad)
    crop=im[b:e,a:c].copy();rect=(x-a,y-b,X-x,Y-y)
    if min(rect[2:])<12 or crop.shape[0]<14 or crop.shape[1]<14:return None
    # Require context on all sides to avoid foreground/background ambiguity.
    if min(x-a,y-b,c-X,e-Y)<2:return None
    gc=np.zeros(crop.shape[:2],np.uint8)
    try:
        cv2.setRNGSeed(42)
        cv2.grabCut(crop,gc,rect,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_RECT)
    except cv2.error:return None
    m=((gc==1)|(gc==3)).astype(np.uint8)[y-b:Y-b,x-a:X-a]
    frac=float(m.mean())
    if not .12<=frac<=.85:return None
    n,l,st,_=cv2.connectedComponentsWithStats(m,8)
    if n<2:return None
    area=st[1:,4];largest=float(area.max()/max(1,m.sum()))
    border=float(np.concatenate([m[0],m[-1],m[:,0],m[:,-1]]).mean())
    if largest<.65 or border>.45:return None
    # retain all components in proposed silhouette; do not invent or fill missing geometry
    src=im[y:Y,x:X]
    canvas=np.zeros((64,64),np.uint8);rgb=np.zeros((64,64,3),np.uint8)
    h,w=m.shape;scale=56/max(h,w);nh,nw=max(1,round(h*scale)),max(1,round(w*scale));yy,xx=(64-nh)//2,(64-nw)//2
    canvas[yy:yy+nh,xx:xx+nw]=cv2.resize(m,(nw,nh),interpolation=cv2.INTER_NEAREST)
    rgb[yy:yy+nh,xx:xx+nw]=cv2.resize(src,(nw,nh),interpolation=cv2.INTER_AREA)
    return canvas,rgb,dict(fraction=frac,largest_component=largest,border_fraction=border)
cv2.setNumThreads(1)
records=[];masks=[];rgbs=[]
for r in rows:
    k=subtype(r)
    if k<0:continue
    i=r['index']
    for j,box in enumerate(r['boxes']):
        z=extract(D['images'][i],box)
        if z is None:continue
        m,rgb,q=z
        records.append(dict(source=i,box_index=j,subtype=k,visual_label=r['visual_draft_label'],box=box,**q))
        masks.append(m);rgbs.append(rgb)
for k in range(4):
    ids=[i for i,r in enumerate(records) if r['subtype']==k]
    sheet=Image.new('RGB',(6*138,max(1,(len(ids)+5)//6)*90),'white');draw=ImageDraw.Draw(sheet)
    for j,i in enumerate(ids):
        x=j%6*138;y=j//6*90
        sheet.paste(Image.fromarray(rgbs[i]),(x,y+20));sheet.paste(Image.fromarray(masks[i]*255).convert('RGB'),(x+67,y+20))
        draw.text((x,y),f"{i}: {records[i]['source']}/{records[i]['box_index']}",fill='black')
    sheet.save(O/f'shape_candidates_cat{k}.png')
np.savez_compressed(O/'shape_candidates.npz',masks=np.asarray(masks,dtype=np.uint8),rgb=np.asarray(rgbs,dtype=np.uint8))
(O/'shape_candidates.json').write_text(json.dumps(records,indent=2))
q=dict(total_candidates=len(records),unique_sources=len(set(r['source'] for r in records)),per_class={str(k):dict(candidates=sum(r['subtype']==k for r in records),sources=len(set(r['source'] for r in records if r['subtype']==k))) for k in range(4)},scope='Automatic weak silhouette proposals from train-only AI visual boxes; technical filters are not semantic accuracy. No optimizer.')
(O/'qc.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
