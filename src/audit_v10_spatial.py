from pathlib import Path
import json, numpy as np, cv2, hashlib
P=Path(__file__).resolve().parent; O=P/'V10_SPATIAL_PRIVATE'; O.mkdir(exist_ok=True)
d=dict(np.load(P/'KAGGLE_V9_COMPONENTS_PRIVATE/components.npz')); rows=json.loads((P/'TECHNICAL_PILOT_MANIFEST.json').read_text())
assert len(rows)==295 and all(r['split']=='train' for r in rows)
fit=set(d['source'][d['split']==0]); audit=set(d['source'][d['split']==1])
lookup={}
def digest(m,r):return hashlib.sha256(m.tobytes()+r.tobytes()).hexdigest()
for folder,stem in [('V7_EXPANDED_SHAPE_PRIVATE','candidates'),('V8_SHAPE_QC_PRIVATE','new_candidates'),('V8_SHAPE_QC_PRIVATE','contrast_rosette'),('V9_QC_PRIVATE','revised_candidates')]:
 a=np.load(P/folder/(stem+'.npz'));r=json.loads((P/folder/(stem+'.json')).read_text())
 for i,x in enumerate(r):lookup[(x['source'],digest(a['masks'][i],a['rgb'][i]))]=x
scale=[]
for m,r,s,k,sp in zip(d['mask'],d['rgb'],d['source'],d['cat'],d['split']):
 x=lookup[(s,digest(m,r))];b=x['box'];yy,xx=np.where(m>0);w,h=b[2]-b[0],b[3]-b[1]
 # actual foreground fraction inside the resized crop, compensating 56px padding.
 factor=max(w,h)/56
 scale.append(dict(source=int(s),category=int(k),split=int(sp),width=float((xx.max()-xx.min()+1)*factor),height=float((yy.max()-yy.min()+1)*factor)))
assert len(scale)==74 and sum(x['split']==0 for x in scale)==58
cv2.setNumThreads(1)
res=[]
for i,r in enumerate(rows):
 f=Path(r['image_path']);assert hashlib.sha256(f.read_bytes()).hexdigest()==r['image_sha256']
 im=cv2.resize(cv2.imread(str(f)),(128,128),interpolation=cv2.INTER_AREA)
 g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255;g-=cv2.GaussianBlur(g,(0,0),2)
 # normalized overlap correlation for whole image, FFT supplies candidates only
 ac=np.fft.fftshift(np.fft.ifft2(abs(np.fft.fft2(g,s=(256,256)))**2).real)
 cand=[]
 for dy in range(-64,65):
  for dx in range(0,65):
   if dx==0 and dy<=0 or not 12<=np.hypot(dx,dy)<=75:continue
   cand.append((ac[128+dy,128+dx],dx,dy))
 cand.sort(reverse=True);chosen=[]
 for _,dx,dy in cand[:200]:
  if any(np.hypot(dx-x,dy-y)<5 for x,y,_ in chosen):continue
  x=max(0,dx);X=min(128,128+dx);y=max(0,dy);Y=min(128,128+dy)
  a=g[y:Y,x:X].ravel();b=g[y-dy:Y-dy,x-dx:X-dx].ravel();a=a-a.mean();b=b-b.mean()
  c=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))
  if c>=.55:chosen.append((dx,dy,c))
  if len(chosen)>=12:break
 best=None
 for j,a in enumerate(chosen):
  for b in chosen[j+1:]:
   det=abs(a[0]*b[1]-a[1]*b[0]);sine=det/(np.hypot(*a[:2])*np.hypot(*b[:2]))
   if sine<.5 or det<144:continue
   # avoid selecting high-order shifts when a smaller reliable basis is available
   score=min(a[2],b[2])-.002*(np.hypot(*a[:2])+np.hypot(*b[:2]))
   if best is None or score>best[0]:best=(score,a,b)
 k=['flora','fauna','dekoratif','geometris'].index(r['category'])
 res.append(dict(source=i,category=k,has_shift=bool(chosen),basis=[list(best[1]),list(best[2])] if best else None,split='audit' if i in audit else 'train_pool'))
q=dict(scanned=len(res),one_or_more_shifts=sum(x['has_shift'] for x in res),two_vector_sources=sum(x['basis'] is not None for x in res),fit_scale_targets=58,fit_scale_sources=len(fit),audit_scale_targets=16,by_category={str(k):sum(x['basis'] is not None and x['category']==k and x['split']!='audit' for x in res) for k in range(4)},scale_px={str(k):[float(np.median([np.median([x[n] for x in scale if x['source']==s and x['split']==0]) for s in fit if any(x['source']==s and x['category']==k for x in scale)])) for n in ('width','height')] for k in range(4)},scope='Whole-image high-pass overlap correlation proxies; not verified primitive repeat cells or motif identity. Category sizes from approximate weak targets. No optimization.')
(O/'repeat_proxies.json').write_text(json.dumps(res,indent=2));(O/'scale_proxies.json').write_text(json.dumps(scale,indent=2));(O/'qc.json').write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
