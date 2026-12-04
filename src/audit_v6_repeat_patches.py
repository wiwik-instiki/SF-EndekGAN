"""Multi-scale repeat-patch proposals, conservative local visual correspondence, train only."""
from pathlib import Path
import cv2,json,numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent; d=np.load(P/'KAGGLE_TECHNICAL_V3_PRIVATE/train_arrays.npz')
O=P/'V6_REPEAT_QC_PRIVATE';O.mkdir(exist_ok=True)
def candidates(im):
    # grayscale local contrast, plus edge density to reject nearly blank crops.
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    g=g-cv2.GaussianBlur(g,(0,0),2.0)
    edge=np.sqrt(cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)**2+cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)**2)
    pairs=[]
    for n in (24,32,40,48):
        for y in range(4,129-n-4,16):
            for x in range(4,129-n-4,16):
                a=g[y:y+n,x:x+n]
                if a.std()<.018 or edge[y:y+n,x:x+n].mean()<.06:continue
                r=cv2.matchTemplate(g,a,cv2.TM_CCOEFF_NORMED)
                Y,X=np.indices(r.shape);r[(abs(X-x)<n*.85)&(abs(Y-y)<n*.85)]=-1
                _,score,_,(xx,yy)=cv2.minMaxLoc(r)
                if score<.80 or xx<2 or yy<2 or xx+n>126 or yy+n>126:continue
                # Require both patch interiors to have nontrivial spatial structure.
                b=g[yy:yy+n,xx:xx+n]
                if b.std()<.018:continue
                pa=im[y:y+n,x:x+n].astype(np.float32)/255
                pb=im[yy:yy+n,xx:xx+n].astype(np.float32)/255
                # Verify color contrast pattern independently (allow modest intensity shift).
                pa-=pa.mean((0,1));pb-=pb.mean((0,1))
                rgb=float((pa*pb).sum()/(np.linalg.norm(pa)*np.linalg.norm(pb)+1e-8))
                if rgb<.72:continue
                pairs.append(dict(x=x,y=y,x2=xx,y2=yy,size=n,ncc=float(score),rgb_corr=rgb,dx=xx-x,dy=yy-y))
    # keep strongest nonredundant pairs per source, not independent source counts
    pairs.sort(key=lambda z:(-(z['ncc']+z['rgb_corr']),-z['size'],z['y'],z['x']))
    kept=[]
    for a in pairs:
        if any(abs(a['x']-b['x'])<12 and abs(a['y']-b['y'])<12 for b in kept):continue
        kept.append(a)
        if len(kept)==6:break
    return kept
rows=[]
for i,im in enumerate(d['images']):
    ps=candidates(im)
    rows.append(dict(index=i,category=int(d['category'][i]),pairs=ps))
q=dict(total=len(rows),with_pairs=sum(bool(r['pairs']) for r in rows),with_3_pairs=sum(len(r['pairs'])>=3 for r in rows),total_pairs=sum(len(r['pairs']) for r in rows),category_coverage={str(k):sum(r['category']==k and bool(r['pairs']) for r in rows) for k in range(4)},median_ncc=float(np.median([a['ncc'] for r in rows for a in r['pairs']])) if any(r['pairs'] for r in rows) else None,scope='Patch correspondence only; repeat patches may be background or fragments; no motif identity or layout ground truth.')
(O/'pairs.json').write_text(json.dumps(rows,indent=2));(O/'qc.json').write_text(json.dumps(q,indent=2))
for k in range(4):
    rr=[r for r in rows if r['category']==k and r['pairs']]
    rr.sort(key=lambda r:-r['pairs'][0]['ncc'])
    if not rr:continue
    ids=np.linspace(0,len(rr)-1,min(len(rr),12),dtype=int)
    sheet=Image.new('RGB',(4*264,3*151),'white');draw=ImageDraw.Draw(sheet)
    for j,ii in enumerate(ids):
        r=rr[ii];a=r['pairs'][0];im=Image.fromarray(d['images'][r['index']]);ov=im.copy();pen=ImageDraw.Draw(ov)
        for x,y,c in [(a['x'],a['y'],'yellow'),(a['x2'],a['y2'],'cyan')]:pen.rectangle((x,y,x+a['size']-1,y+a['size']-1),outline=c,width=2)
        x=j%4*264;y=j//4*151;sheet.paste(im,(x,y+19));sheet.paste(ov,(x+130,y+19));draw.text((x,y),f"i{r['index']} ncc {a['ncc']:.2f} size {a['size']}",fill='black')
    sheet.save(O/f'category{k}_review.png')
print(json.dumps(q,indent=2),flush=True)
