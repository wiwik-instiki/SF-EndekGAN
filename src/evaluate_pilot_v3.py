from pathlib import Path
import json,hashlib,collections,itertools
import numpy as np
from PIL import Image,ImageDraw
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent/'results/TECHNICAL_PILOT_V3'
probes=json.loads((p/'probes.json').read_text())
assert len(probes)==16
r=[]
for step in (0,100,500):
    d=p/f'probe_step{step:03}'
    images={}
    for seed in (42,123):
        for i in range(16):
            f=d/f'{i:02}_seed{seed}.png'
            im=np.asarray(Image.open(f).convert('RGB'),dtype=np.float32)/255
            assert im.shape==(128,128,3)
            images[seed,i]=im
    pairs={k:[] for k in ('motif','color','layout')}
    directions=[];black=[];red=[];blue=[]
    for seed in (42,123):
        for i,j in itertools.combinations(range(16),2):
            diff=[k for k in pairs if probes[i][k]!=probes[j][k]]
            if len(diff)!=1:continue
            k=diff[0];a,b=images[seed,i],images[seed,j]
            pairs[k].append(float(np.sqrt(np.mean((a-b)**2))))
            if k=='color':
                if probes[i]['color']=='biru':a,b=b,a
                directions.append(float((a[:,:,0]-a[:,:,2]).mean()-(b[:,:,0]-b[:,:,2]).mean()))
        for i in range(16):
            a=images[seed,i];R,G,B=a.transpose(2,0,1)
            black.append(float((a.max(2)<.2).mean()))
            if probes[i]['color']=='merah':red.append(float(((R>G+.1)&(R>B+.1)).mean()))
            else:blue.append(float(((B>G+.1)&(B>R+.1)).mean()))
    latent=[float(np.abs(images[42,i]-images[123,i]).mean()) for i in range(16)]
    r.append(dict(step=step,images=len(images),unique_sha256=len({hashlib.sha256((d/f'{i:02}_seed{s}.png').read_bytes()).hexdigest() for s,i in images}),pair_counts={k:len(v) for k,v in pairs.items()},mean_rmse={k:float(np.mean(v)) for k,v in pairs.items()},mean_latent_mae=float(np.mean(latent)),red_blue_direction_correct=sum(v>0 for v in directions),color_pairs=len(directions),mean_red_blue_index_delta=float(np.mean(directions)),mean_dark_fraction=float(np.mean(black)),red_prompt_red_fraction=float(np.mean(red)),blue_prompt_blue_fraction=float(np.mean(blue))))
logs=[json.loads(line) for line in (p/'training.jsonl').read_text().splitlines() if line.strip()]
assert len(logs)==20 and [x['step'] for x in logs]==list(range(25,501,25))
assert all(np.isfinite(v) for row in logs for v in row.values() if isinstance(v,(int,float)))
summary=dict(status='NO_GO_EXTENSION',steps=[0,100,500],training_seed=42,latent_seeds=[42,123],total_generated_images=96,training_log_rows=len(logs),diagnostics=r,visual_review={'0':'near uniform gray random initialization','100':'similar purple/mustard abstract shape across prompts and latent seeds','500':'similar reddish abstract textile-like texture; weak color shift, no recognizable requested motifs or layouts'},decision='Do not extend unchanged training to 2000 steps; near-collapse of motif/layout and latent response. Step500 retained for diagnostic inference only; not validated best model.',limitations=['RGB RMSE and latent MAE measure sensitivity, not semantic accuracy','single training seed, fixed technical probes, no validation or test data','expert evaluation reserved for final generated outputs'])
(p/'PILOT_EVALUATION.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
panel=Image.new('RGB',(16*132,3*155),'white');draw=ImageDraw.Draw(panel)
for j,step in enumerate((0,100,500)):
    for i in range(16):
        x=i*132;y=j*155;draw.text((x,y),f'{step} P{i:02}',fill='black')
        panel.paste(Image.open(p/f'probe_step{step:03}'/f'{i:02}_seed42.png'),(x,y+17))
panel.save(p/'PROBE_COMPARISON_SEED42.png')
