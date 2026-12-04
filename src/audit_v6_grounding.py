"""Train-only weak component and arrangement proposal audit. No semantic labels."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent
d=np.load(P/'KAGGLE_TECHNICAL_V3_PRIVATE/train_arrays.npz')
out=P/'V6_GROUNDING_QC_PRIVATE';out.mkdir(exist_ok=True)
def proposals(m,im):
    boxes=[]
    for k in range(4):
        binary=(m==k).astype('uint8')
        n,l,st,c=cv2.connectedComponentsWithStats(binary,8)
        for j in range(1,n):
            x,y,w,h,a=map(int,st[j]);cx,cy=c[j]
            if x<2 or y<2 or x+w>126 or y+h>126 or not 40<=a<=1800 or min(w,h)<6 or max(w,h)>64:continue
            fill=a/(w*h)
            if fill<.18 or max(w/h,h/w)>3:continue
            p=(l==j).astype('uint8')
            ring=(cv2.dilate(p,np.ones((5,5),np.uint8))>0)&(p==0)
            contrast=float(np.linalg.norm(im[p>0].mean(0)-im[ring].mean(0))/441.7) if ring.any() else 0
            if contrast<.10:continue
            patch=cv2.resize(p[y:y+h,x:x+w].astype('float32'),(16,16),interpolation=cv2.INTER_AREA)
            boxes.append(dict(x=x,y=y,w=w,h=h,area=a,slot=k,cx=float(cx),cy=float(cy),contrast=contrast,fill=fill,shape=patch))
    return sorted(boxes,key=lambda b:b['area']*b['contrast'],reverse=True)[:24]
def arrangement(b):
    # only visually similar same-slot components; no semantic identity assertion
    edges=[]
    for i,a in enumerate(b):
        opts=[]
        for j,c in enumerate(b):
            if i==j or a['slot']!=c['slot']:continue
            dx=c['cx']-a['cx'];dy=c['cy']-a['cy'];dist=np.hypot(dx,dy)
            if not 8<=dist<=64 or max(a['area']/c['area'],c['area']/a['area'])>2:continue
            diff=float(np.abs(a['shape']-c['shape']).mean())
            if diff>.22:continue
            opts.append((dist,j,dx,dy,diff))
        if opts:
            dist,j,dx,dy,diff=min(opts)
            if j>i:edges.append((i,j,dx,dy,diff))
    return edges
rows=[]
for i,(m,im) in enumerate(zip(d['masks'],d['images'])):
    b=proposals(m,im.astype('float32'));e=arrangement(b)
    ang=np.array([np.arctan2(abs(y),abs(x)) for _,_,x,y,_ in e])*180/np.pi
    votes=[int((ang<=15).sum()),int(((ang>=30)&(ang<=60)).sum()),int((ang>=75).sum())]
    conf=max(votes)/len(e) if e else 0
    layout=int(np.argmax(votes)+1) if len(e)>=3 and conf>=.67 else 0
    rows.append(dict(index=i,category=int(d['category'][i]),boxes=[{k:v for k,v in a.items() if k!='shape'} for a in b],edges=e,orientation_votes=votes,orientation_proxy=layout,confidence=conf))
counts={str(k):sum(r['orientation_proxy']==k for r in rows) for k in range(4)}
q=dict(total=len(rows),with_candidates=sum(bool(r['boxes']) for r in rows),with_3_candidates=sum(len(r['boxes'])>=3 for r in rows),median_candidates=float(np.median([len(r['boxes']) for r in rows])),orientation_counts=counts,category_coverage={str(k):sum(r['category']==k and bool(r['boxes']) for r in rows) for k in range(4)},definition='Connected color-region proposals only; orientation proxy uses similar component centroid displacement. No motif identity or expert annotation.')
(out/'proposals.json').write_text(json.dumps(rows,indent=2));(out/'qc.json').write_text(json.dumps(q,indent=2))
# stratified review: first 4 high candidate count and 4 low count per class, deterministic
for cat in range(4):
    rr=sorted([r for r in rows if r['category']==cat],key=lambda r:(-len(r['boxes']),r['index']))
    selected=rr[:4]+rr[len(rr)//2:len(rr)//2+4]+rr[-4:]
    sheet=Image.new('RGB',(4*264,3*151),'white');draw=ImageDraw.Draw(sheet)
    for j,r in enumerate(selected):
        i=r['index'];x=j%4*264;y=j//4*151
        a=Image.fromarray(d['images'][i]);b=a.copy();pen=ImageDraw.Draw(b)
        for z in r['boxes']:pen.rectangle((z['x'],z['y'],z['x']+z['w']-1,z['y']+z['h']-1),outline='yellow',width=1)
        for a1,b1,*_ in r['edges']:
            aa,bb=r['boxes'][a1],r['boxes'][b1];pen.line((aa['cx'],aa['cy'],bb['cx'],bb['cy']),fill='cyan',width=1)
        sheet.paste(a,(x,y+19));sheet.paste(b,(x+130,y+19));draw.text((x,y),f"i{i} boxes {len(r['boxes'])} orient {r['orientation_proxy']}",fill='black')
    sheet.save(out/f'category{cat}_review.png')
print(json.dumps(q,indent=2))
