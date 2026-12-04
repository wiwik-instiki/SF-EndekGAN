from pathlib import Path
import json,hashlib,itertools
import numpy as np
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parent.parent
p=root/'results/GROUNDED_V4'
v3=root/'results/TECHNICAL_PILOT_V3'
probes=json.loads((p/'probes.json').read_text())
assert probes==json.loads((v3/'probes.json').read_text()) and len(probes)==16
def evaluate(base,regions=False):
    results=[]
    for step in (0,100,500):
        d=base/f'probe_step{step:03}';images={}
        for s in (42,123):
            for i in range(16):
                f=d/f'{i:02}_seed{s}.png';a=np.asarray(Image.open(f).convert('RGB'),dtype=np.float32)/255
                assert a.shape==(128,128,3)
                images[s,i]=a
        pairs={k:[] for k in ('motif','color','layout')};direction=[];red=[];blue=[];dark=[]
        for s in (42,123):
            for i,j in itertools.combinations(range(16),2):
                diff=[k for k in pairs if probes[i][k]!=probes[j][k]]
                if len(diff)!=1:continue
                k=diff[0];a,b=images[s,i],images[s,j];pairs[k].append(float(np.sqrt(np.mean((a-b)**2))))
                if k=='color':
                    if probes[i]['color']=='biru':a,b=b,a
                    direction.append(float((a[:,:,0]-a[:,:,2]).mean()-(b[:,:,0]-b[:,:,2]).mean()))
            for i in range(16):
                a=images[s,i];R,G,B=a.transpose(2,0,1)
                dark.append(float((a.max(2)<.2).mean()))
                if probes[i]['color']=='merah':red.append(float(((R>G+.1)&(R>B+.1)).mean()))
                else:blue.append(float(((B>G+.1)&(B>R+.1)).mean()))
        row=dict(step=step,images=32,mean_rmse={k:float(np.mean(v)) for k,v in pairs.items()},pair_counts={k:len(v) for k,v in pairs.items()},mean_latent_mae=float(np.mean([np.abs(images[42,i]-images[123,i]).mean() for i in range(16)])),red_blue_direction_correct=sum(x>0 for x in direction),mean_red_blue_index_delta=float(np.mean(direction)),red_prompt_red_fraction=float(np.mean(red)),blue_prompt_blue_fraction=float(np.mean(blue)),mean_dark_fraction=float(np.mean(dark)))
        if regions:
            rec=json.loads((d/'report.json').read_text());assert len(rec)==32
            f=np.array([x['region_fractions'] for x in rec]);assert f.shape==(32,4) and np.allclose(f.sum(1),1)
            row.update(mean_region_fractions=f.mean(0).tolist(),mean_dominant_region=float(f.max(1).mean()),mean_active_regions=float((f>.01).sum(1).mean()),region_fraction_equal_color_pairs=all(np.allclose(f[j],f[j+2]) for j in range(0,32,4)) and all(np.allclose(f[j+1],f[j+3]) for j in range(0,32,4)))
        results.append(row)
    return results
a=evaluate(v3);b=evaluate(p,True)
logs=[json.loads(l) for l in (p/'training.jsonl').read_text().splitlines() if l.strip()]
assert [x['step'] for x in logs]==list(range(25,501,25)) and all(np.isfinite(v) for x in logs for v in x.values() if isinstance(v,(int,float)))
ck={f.name:dict(bytes=f.stat().st_size,sha256=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()) for f in p.glob('checkpoint_step*.pt')}
if not ck:ck=json.loads((p/'V4_COMPARATIVE_EVALUATION.json').read_text())['checkpoint_integrity']
assert len(ck)==2
summary=dict(status='NO_GO_UNCHANGED_EXTENSION',total_images_v4=96,total_images_v3=96,training_seed=42,latent_seeds=[42,123],v3=a,v4=b,checkpoint_integrity=ck,training_log_rows=len(logs),visual_review={'step0':'red/blue by deterministic palette before learning; random fine texture','step100':'category-associated abstract variations; no identifiable requested motifs','step500':'larger category-associated texture differences; horizontal/diagonal and flower/bird/diamond/rosette not reliably identifiable'},limitations=['pixel sensitivity is not semantic accuracy','V4 explicit palette works at initialization; color gain not learned','coarse source-category and lexical layout proxies; no independent object classifier or expert scoring','one training seed, fixed technical probes, no held-out evaluation','matched steps not matched computation'],decision='Do not extend unchanged V4 to 2000 steps; preserve checkpoint500 as diagnostic only. Prioritize learning coherent motif geometry and independent layout checks.')
(p/'V4_COMPARATIVE_EVALUATION.json').write_text(json.dumps(summary,indent=2))
panel=Image.new('RGB',(8*138,4*154),'white');draw=ImageDraw.Draw(panel)
for j,base in enumerate((v3,p)):
    for i in range(16):
        x=(i%8)*138;y=(j*2+i//8)*154
        draw.text((x+2,y+2),f'V{3+j} P{i:02} S42',fill='black')
        panel.paste(Image.open(base/'probe_step500'/f'{i:02}_seed42.png'),(x+2,y+19))
panel.save(p/'V3_V4_STEP500_COMPARISON.png')
print(json.dumps(summary,indent=2),flush=True)
