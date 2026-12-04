"""HTTP verification of all three Studio V1.0 diagnostic backends."""
from pathlib import Path
import json,urllib.request,hashlib,shutil
R=Path(__file__).resolve().parent.parent;O=R/'08_FULL_EXPERIMENT/V9_FUSION/v9_fusion/studio';O.mkdir(exist_ok=True)
o=urllib.request.build_opener(urllib.request.ProxyHandler({}));u='http://127.0.0.1:18776'
res=o.open(u,timeout=10);assert res.status==200
page=res.read().decode();results={}
for mode,name in [('selected_texture','selected texture'),('selected_flat','selected flat'),('candidate_flat','candidate shape')]:
 model=f'SF-EndekGAN V9 {name} (text-only, diagnostic)';assert model in page
 d=dict(model=model,training_seed=42,latent_seed=42,motif_class='flora',prompt='Motif Endek burung biru dengan latar hitam, pola baris horizontal.')
 res=o.open(urllib.request.Request(u+'/generate',data=json.dumps(d).encode(),headers={'Content-Type':'application/json'}),timeout=120)
 assert res.status==200;x=json.load(res);meta=x['meta'];assert meta['mode']==mode and not meta['semantic_validated']
 f=Path(meta['image']);assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==meta['sha256']
 shutil.copy2(f,O/f'{mode}.png');meta['image']=f'{mode}.png';meta['http_get']=200;meta['http_post']=200;results[mode]=meta
assert results['selected_texture']['alpha_sha256']==results['selected_flat']['alpha_sha256']
assert results['selected_texture']['foreground_texture_delta_mae']>0
(O/'STUDIO_V10_TEST.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({k:{n:x[n] for n in ('http_post','foreground_fraction','foreground_texture_delta_mae','inference_seconds')} for k,x in results.items()},indent=2))
