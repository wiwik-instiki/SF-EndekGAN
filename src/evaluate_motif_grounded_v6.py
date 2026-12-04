"""Matched technical probe diagnostics; no semantic accuracy or expert score.
Run --reference-only to validate archived V3/V4 while V5 is queued.
"""
from pathlib import Path
import argparse,json,itertools,hashlib
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent.parent
BASES={3:R/'results/TECHNICAL_PILOT_V3',4:R/'results/GROUNDED_V4',5:R/'results/HIERARCHICAL_V5',6:R/'results/MOTIF_GROUNDED_V6'}
def coarse(a):
    # 16x16 block-mean RGB. Less sensitive to high-frequency pixel changes.
    return a.reshape(16,8,16,8,3).mean((1,3))
def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def evaluate(path,probes):
    assert json.loads((path/'probes.json').read_text(encoding='utf-8'))==probes
    logs=[json.loads(l) for l in (path/'training.jsonl').read_text().splitlines() if l.strip()]
    assert [x['step'] for x in logs]==list(range(25,501,25))
    assert all(np.isfinite(v) for x in logs for v in x.values() if isinstance(v,(int,float)))
    rows=[]
    for step in (0,100,500):
        d=path/f'probe_step{step:03}';ims={}
        for seed in (42,123):
            for i in range(16):
                f=d/f'{i:02}_seed{seed}.png';a=np.asarray(Image.open(f).convert('RGB'),dtype=np.float32)/255
                assert a.shape==(128,128,3)
                ims[seed,i]=a
        fine={k:[] for k in ('motif','color','layout')};low={k:[] for k in fine}
        red=[];blue=[];dark=[]
        for seed in (42,123):
            for i,j in itertools.combinations(range(16),2):
                diff=[k for k in fine if probes[i][k]!=probes[j][k]]
                if len(diff)!=1:continue
                k=diff[0];a,b=ims[seed,i],ims[seed,j]
                fine[k].append(rmse(a,b));low[k].append(rmse(coarse(a),coarse(b)))
            for i in range(16):
                a=ims[seed,i];r,g,b=a.transpose(2,0,1);dark.append(float((a.max(2)<.2).mean()))
                if probes[i]['color']=='merah':red.append(float(((r>g+.1)&(r>b+.1)).mean()))
                else:blue.append(float(((b>g+.1)&(b>r+.1)).mean()))
        row=dict(step=step,images=32,pair_counts={k:len(v) for k,v in fine.items()},pixel_rmse={k:float(np.mean(v)) for k,v in fine.items()},coarse_rgb_rmse={k:float(np.mean(v)) for k,v in low.items()},latent_mae=float(np.mean([np.abs(ims[42,i]-ims[123,i]).mean() for i in range(16)])),coarse_latent_mae=float(np.mean([np.abs(coarse(ims[42,i])-coarse(ims[123,i])).mean() for i in range(16)])),red_fraction=float(np.mean(red)),blue_fraction=float(np.mean(blue)),dark_fraction=float(np.mean(dark)))
        rows.append(row)
    return rows
def main(reference_only):
    probes=json.loads((BASES[3]/'probes.json').read_text());assert len(probes)==16
    versions=(3,4) if reference_only else (3,4,5,6)
    results={str(v):evaluate(BASES[v],probes) for v in versions}
    out=R/'results/MOTIF_GROUNDED_V6'
    report=dict(status='REFERENCE_ONLY_V6_NOT_EVALUATED' if reference_only else 'TECHNICAL_DIAGNOSTICS_VISUAL_REVIEW_REQUIRED',images=96*len(versions),training_seed=42,latent_seeds=[42,123],versions=results,limitations=['Coarse RGB sensitivity is not shape or layout accuracy. Explicit palette differs from V3.','Fixed probes, no independent training replicates or held-out evaluation.','Visual review of V6 and semantic decision are separate; no automatic GO.'])
    f=out/('V6_REFERENCE_DIAGNOSTICS.json' if reference_only else 'V3_V4_V5_V6_COMPARATIVE_DIAGNOSTICS.json');f.write_text(json.dumps(report,indent=2))
    if not reference_only:
        panel=Image.new('RGB',(8*138,8*154),'white');draw=ImageDraw.Draw(panel)
        for j,v in enumerate(versions):
            for i in range(16):
                x=(i%8)*138;y=(j*2+i//8)*154
                draw.text((x+2,y+2),f'V{v} P{i:02} S42',fill='black')
                panel.paste(Image.open(BASES[v]/'probe_step500'/f'{i:02}_seed42.png'),(x+2,y+19))
        panel.save(out/'V3_V4_V5_V6_STEP500_COMPARISON.png')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reference-only',action='store_true');a=ap.parse_args();main(a.reference_only)