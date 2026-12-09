"""Guarded development generation/export and blinded review packet.
No training, no official/external test. Never execute without approved release and final checkpoints.
Key and caption alternatives frozen by independent custodian before any generated image is seen.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from run_role_alignment_pilot import prepare,safe_path,require
from rgb_exploratory_inference_gate import validate_inference
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,ARMS,prompt,palette_phrase,encode
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def run(root,inference_release,run_root,key_path,out):
    release,r,train,approval=validate_inference(root,inference_release,key_path)
    dev=json.loads(safe_path(release.parent,r["dev_manifest"]).read_text())
    noise=r["dev_noise_ids"]
    require(len(noise)==4 and len(set(noise))==4 and all(type(i)==int and 0<=i<2**32 for i in noise),"invalid fixed noise IDs")
    require(len(dev)==16 and all(v["review_status"]=="TECHNICAL_CANDIDATE_NOT_RELEASED" for v in dev),"development not approved")
    targets=np.array([v["target_palette_percent"] for v in dev]);eligible=np.array([v["palette_edit_eligible"] for v in dev])
    require(targets.shape==(16,3) and np.issubdtype(targets.dtype,np.integer) and (targets>=0).all() and (targets.sum(1)==100).all() and eligible.dtype==np.bool_,"invalid palette targets")
    t0=[prompt(v["verified_morphology"],palette_phrase(targets[i]),v["verified_layout"]) for i,v in enumerate(dev)]
    t1=[prompt(v["verified_morphology"],palette_phrase(targets[i,[2,0,1]]),v["verified_layout"]) for i,v in enumerate(dev)]
    sid=[v["source_sha256"] for v in dev];key=readcsv(key_path)
    # Each approved, same-category alternative must be independently adjudicated by custodian; no generated data used.
    require(len(key)==256 and len({v["trial_id"] for v in key})==256,"trial count/identity")
    require({(v["arm"],v["source_id"],v["noise_id"]) for v in key}=={(a,s,str(n)) for a in ARMS for s in sid for n in noise},"trial coverage")
    for v in key:
        i=sid.index(v["source_id"]);require(v["correct_choice"] in ("1","2"),"choice invalid")
        correct=v["caption_"+v["correct_choice"]];wrong=v["caption_"+str(3-int(v["correct_choice"]))]
        require(correct==t0[i] and wrong.strip() and wrong!=correct,"caption binding mismatch")
        require(v["negative_verified"]=="YES" and v["negative_category"]==dev[i]["category"],"unverified distractor")
        require(v["trial_id"].isalnum(),"unsafe trial ID")
    require(not out.exists(),"refuse overwrite")
    x,p,e,ti,tr,vocab=prepare(train,release.parent) # recomputes train-only vocabulary
    ids,roles=encode(t0+t1,vocab)
    unknown=int((ids==1).sum());total=int(ids.ne(0).sum())
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0),"approved T4 required")
    devc=torch.device("cuda:0")
    rng=[torch.Generator(device="cpu").manual_seed(i) for i in noise]
    z=torch.stack([torch.randn(100,generator=g) for g in rng]).to(devc)
    orig=[];ed=[];receipts={}
    with torch.inference_mode():
        for a in ARMS:
            ck=run_root/a/"checkpoint_300.pt";log=json.loads((run_root/a/"RUN_LOG.json").read_text())
            require(sha(ck)==approval["checkpoint_hashes"][a],"frozen checkpoint mismatch")
            require(log["step"]==300 and log["arm"]==a and log["release_sha256"]==sha(release) and log["checkpoint_sha256"]==sha(ck),"unverified final checkpoint")
            state=torch.load(ck,map_location="cpu",weights_only=False)
            require(state["step"]==300 and state["arm"]==a and state["release_sha256"]==sha(release),"checkpoint metadata")
            E=RoleSemanticStudent(len(vocab)+2).to(devc).eval();G=Generator().to(devc).eval()
            E.load_state_dict(state["E"]);G.load_state_dict(state["G"])
            c=E(ids.to(devc),roles.to(devc),ARMS[a][0])
            arr=[]
            for i in range(32):
                fake=G(z,c[i:i+1].expand(4,-1))
                require(bool(torch.isfinite(fake).all()),"nonfinite output")
                arr.append(((fake.clamp(-1,1)+1)*127.5).round().to(torch.uint8).cpu().numpy())
            arr=np.stack(arr);orig.append(arr[:16]);ed.append(arr[16:]);receipts[a]=sha(ck)
            del E,G,state
    orig=np.stack(orig);ed=np.stack(ed)
    out.mkdir(parents=True)
    np.savez_compressed(out/"GENERATED_DEV_PRIVATE.npz",original=orig,edited=ed,arm_ids=np.array(list(ARMS)),source_ids=np.array(sid),noise_ids=np.array(noise),target=targets,eligible=eligible)
    blind=out/"BLIND_REVIEW";blind.mkdir()
    # Reviewers see only opaque ID, image, two captions. Do not disclose key, arm or source mapping.
    with (blind/"TRIALS.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["trial_id","image","caption_1","caption_2","choice","reviewer"]);w.writeheader()
        for v in sorted(key,key=lambda q:q["trial_id"]):
            a=list(ARMS).index(v["arm"]);i=sid.index(v["source_id"]);j=noise.index(int(v["noise_id"]))
            name=v["trial_id"]+".png";Image.fromarray(orig[a,i,j].transpose(1,2,0)).save(blind/name)
            w.writerow(dict(trial_id=v["trial_id"],image=name,caption_1=v["caption_1"],caption_2=v["caption_2"],choice="",reviewer=""))
    receipt={"inference_release_sha256":sha(inference_release),"release_sha256":sha(release),"device":torch.cuda.get_device_name(0),"torch":torch.__version__,"training_repeated":False,"generated_sha256":sha(out/"GENERATED_DEV_PRIVATE.npz"),"key_sha256":sha(key_path),"checkpoint_sha256":receipts,"unknown_dev_tokens":unknown,"total_dev_tokens":total,"trials":256,"status":"CUSTODIAN_VERIFY_BEFORE_SCORING"}
    receipt["blind_files_sha256"]={f.name:sha(f) for f in sorted(blind.iterdir()) if f.is_file()}
    (out/"GENERATION_RECEIPT.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--inference-release",type=Path,required=True)
    ap.add_argument("--run-root",type=Path,required=True)
    ap.add_argument("--key",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if not a.inference_release.is_file():raise SystemExit("HOLD: approved inference release absent")
    run(a.root,a.inference_release,a.run_root,a.key,a.out)
