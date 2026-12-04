"""Analyze exported pilot probe images. No expert or held-out accuracy claim."""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
def read(p):return np.asarray(Image.open(p).convert('RGB'),dtype=np.float32)/255
def chroma(x):
    r,g,b=x.transpose(2,0,1)
    sat=x.max(2)-x.min(2)
    red=(r>g+.10)&(r>b+.10)&(sat>.15)
    blue=(b>g+.10)&(b>r+.10)&(sat>.15)
    black=x.max(2)<.20
    return dict(red_fraction=float(red.mean()),blue_fraction=float(blue.mean()),dark_fraction=float(black.mean()),red_minus_blue=float((r-b).mean()))
def evaluate(root):
    probes=json.loads((root/'probes.json').read_text())
    assert len(probes)==16
    results=[]
    for step in (0,100,500):
        p=root/f'probe_step{step:03}'
        if not p.is_dir():continue
        pairs=[]
        for seed in (42,123):
            for i in range(0,16,4):
                for a,b in [(i,i+2),(i+1,i+3)]:
                    assert probes[a]['color']=='merah' and probes[b]['color']=='biru'
                    assert probes[a]['motif']==probes[b]['motif'] and probes[a]['layout']==probes[b]['layout']
                    x=read(p/f'{a:02}_seed{seed}.png');y=read(p/f'{b:02}_seed{seed}.png')
                    cx,cy=chroma(x),chroma(y)
                    pairs.append(dict(seed=seed,indices=[a,b],red_fraction_delta=cx['red_fraction']-cy['red_fraction'],blue_fraction_delta=cy['blue_fraction']-cx['blue_fraction'],red_blue_index_delta=cx['red_minus_blue']-cy['red_minus_blue'],rmse=float(np.sqrt(((x-y)**2).mean())),red_prompt=cx,blue_prompt=cy))
        div=[]
        for i in range(16):
            x=read(p/f'{i:02}_seed42.png');y=read(p/f'{i:02}_seed123.png')
            div.append(float(np.abs(x-y).mean()))
        results.append(dict(step=step,pairs=len(pairs),mean_red_delta=float(np.mean([r['red_fraction_delta'] for r in pairs])),mean_blue_delta=float(np.mean([r['blue_fraction_delta'] for r in pairs])),positive_red_blue_direction=sum(r['red_blue_index_delta']>0 for r in pairs),mean_seed_mae=float(np.mean(div)),pair_details=pairs))
    return dict(results=results,limitations=['RGB threshold diagnostics are not semantic or cultural accuracy','Two seeds are latent inference seeds, not independent training runs','Fixed technical probes are not held-out data','Motif structure and layout require separate evaluation; high chroma changes can still be wrong'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output_dir');a=ap.parse_args();root=Path(a.output_dir)
    r=evaluate(root);(root/'TECHNICAL_PROBE_DIAGNOSTICS.json').write_text(json.dumps(r,indent=2));print(json.dumps([{k:v for k,v in x.items() if k!='pair_details'} for x in r['results']],indent=2))
