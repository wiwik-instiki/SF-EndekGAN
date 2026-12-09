"""Guarded four-arm Kaggle training entrypoint. No approved bundle exists yet.
A signed release must be prepared by the PI/custodian. Never run on draft captions."""
import argparse,hashlib,json,os,random,time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from sf_endekgan_role_alignment import *

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def safe_path(root,s):
    p=(root/s).resolve();require(p.is_relative_to(root.resolve()),"unsafe bundle path");return p
def validate_exploratory_release(path,release):
    root=path.parent
    require(release.get("approved_by_pi") is True and bool(release.get("approval_record")),"HOLD: exploratory execution approval missing")
    require(release.get("scope")=="EXPLORATORY_TRAINING_ONLY" and release.get("claims_permitted")==False,"HOLD: scope mismatch")
    require(release.get("cloud_rights_verified") is True,"HOLD: actual data-owner cloud permission")
    att=safe_path(root,release["rights_attestation"]);require(sha(att)==release["rights_attestation_sha256"],"rights evidence hash mismatch")
    evidence=json.loads(att.read_text(encoding="utf-8"))
    require(evidence.get("confirmed") is True and bool(evidence.get("attested_by")) and bool(evidence.get("permission_record")),"HOLD: missing custodian attestation")
    require(evidence.get("scope")=="PRIVATE_KAGGLE_48_TRAIN_16_DEV_METADATA" and evidence.get("design_sha256")==release["design_sha256"],"HOLD: permission scope mismatch")
    require(release.get("group_adjudication_complete") is False and release.get("physical_lineage_status")=="UNVERIFIED_SCREENED_SOURCES_ONLY","HOLD: truthful lineage disposition required")
    require(release.get("internal_caption_review_complete") is False and release.get("caption_status")=="AI_TECHNICAL_CAPTIONS_ACCEPTED_FOR_EXPLORATION","HOLD: caption scope mismatch")
    require(release.get("dev_evaluator_ready") is False and release.get("semantic_evaluation_hold") is True,"HOLD: independent evaluation remains gated")
    require(release.get("formal_validation_complete") is False and release.get("prior_art_disposition_approved") is False,"HOLD: no unsupported formal or prior-art claims")
    require(release.get("seed")==42 and release.get("steps_per_arm")==300 and release.get("max_gpu_seconds")==7200 and release.get("batch_sources")==8 and release.get("arms")==["A","B","C","D"],"budget/arm mismatch")
    for name in ("sf_endekgan_candidate.py","sf_endekgan_role_alignment.py","run_role_alignment_pilot.py"):
        require(release["code_sha256"].get(name)==sha(Path(__file__).with_name(name)),"code hash mismatch "+name)
    design=safe_path(root,release["design_file"]);require(sha(design)==release["design_sha256"],"design hash mismatch")
    decision=safe_path(root,release["scope_decision"]);require(sha(decision)==release["scope_decision_sha256"],"scope decision hash mismatch")
    doc=json.loads(decision.read_text(encoding="utf-8"))
    require(doc.get("status")=="EXPLORATORY_PILOT_APPROVED_IN_CHAT_CONDITIONAL_ON_RIGHTS" and doc.get("design_sha256")==release["design_sha256"],"invalid exploratory decision")
    # Bind exact original staged manifests; no change to rows or captions. No physical group fabricated.
    manifests=[]
    for split,count,quota in (("train",48,12),("development",16,4)):
        key="train" if split=="train" else "dev"
        f=safe_path(root,release[key+"_manifest"]);require(sha(f)==release[key+"_manifest_sha256"],"manifest digest mismatch")
        rows=json.loads(f.read_text(encoding="utf-8"))
        require(len(rows)==count and Counter(x["category"] for x in rows)==dict.fromkeys(("flora","fauna","dekoratif","geometris"),quota),"quota mismatch")
        require(len({x["source_sha256"] for x in rows})==count,"duplicate source")
        for x in rows:
            require(x["split"]==split and x["review_status"]=="TECHNICAL_CANDIDATE_NOT_RELEASED" and not x["fabric_design_group"],"candidate status/lineage mismatch")
            require(x["verified_morphology"].strip() and x["verified_layout"].strip(),"missing role text")
            if split=="train":require(sha(safe_path(root,x["image_path"]))==x["source_sha256"],"source image digest mismatch")
        manifests.append(rows)
    require(not ({x["source_sha256"] for x in manifests[0]}&{x["source_sha256"] for x in manifests[1]}),"source leakage")
    # The custodian attests the exact staged source and metadata hashes; release remains training only.
    require(evidence.get("train_manifest_sha256")==release["train_manifest_sha256"] and evidence.get("dev_manifest_sha256")==release["dev_manifest_sha256"],"permission manifest mismatch")
    return release,manifests[0]

def validate_release(path):
    probe=json.loads(path.read_text(encoding="utf-8"))
    if probe.get("status")=="APPROVED_EXPLORATORY_TRAINING":return validate_exploratory_release(path,probe)
    release=json.loads(path.read_text(encoding="utf-8"));root=path.parent
    require(release.get("status")=="APPROVED_FROZEN","HOLD: no approved frozen release")
    require(release.get("approved_by_pi") is True and bool(release.get("approval_record")),"HOLD: PI approval missing")
    require(release.get("cloud_rights_verified") is True and release.get("group_adjudication_complete") is True,"HOLD: rights/group review")
    require(release.get("internal_caption_review_complete") is True and release.get("dev_evaluator_ready") is True,"HOLD: review/evaluator")
    require(release.get("prior_art_disposition_approved") is True and release.get("formal_validation_complete") is True,"HOLD: protocol review")
    require(release.get("seed")==42 and release.get("steps_per_arm")==300 and release.get("max_gpu_seconds")==7200 and release.get("batch_sources")==8,"budget mismatch")
    require(release.get("arms")==["A","B","C","D"],"arm mismatch")
    code=release.get("code_sha256",{})
    for name in ("sf_endekgan_candidate.py","sf_endekgan_role_alignment.py","run_role_alignment_pilot.py"):
        require(code.get(name)==sha(Path(__file__).with_name(name)),f"code hash mismatch {name}")
    manifest=safe_path(root,release["train_manifest"])
    require(sha(manifest)==release["train_manifest_sha256"],"manifest hash mismatch")
    rows=json.loads(manifest.read_text(encoding="utf-8"))
    require(len(rows)==48 and Counter(r["category"] for r in rows)==dict.fromkeys(("flora","fauna","dekoratif","geometris"),12),"training quota mismatch")
    require(len({r["source_sha256"] for r in rows})==48 and len({r["fabric_design_group"] for r in rows})==48,"duplicate source/design group")
    dev=safe_path(root,release["dev_manifest"])
    require(sha(dev)==release["dev_manifest_sha256"],"dev manifest hash mismatch")
    devrows=json.loads(dev.read_text(encoding="utf-8"))
    require(len(devrows)==16 and Counter(r["category"] for r in devrows)==dict.fromkeys(("flora","fauna","dekoratif","geometris"),4),"dev quota mismatch")
    require(all(r["split"]=="development" and r["review_status"]=="APPROVED" and r["fabric_design_group"] for r in devrows),"dev review missing")
    require(len({r["source_sha256"] for r in devrows})==16 and len({r["fabric_design_group"] for r in devrows})==16,"dev duplicates")
    require(not ({r["source_sha256"] for r in rows}&{r["source_sha256"] for r in devrows}),"source leakage")
    require(not ({r["fabric_design_group"] for r in rows}&{r["fabric_design_group"] for r in devrows}),"design leakage")
    for r in rows:
        require(r["split"]=="train" and r["review_status"]=="APPROVED" and r["fabric_design_group"] and r["rights_evidence"],"unapproved source")
        require(r["verified_morphology"].strip() and r["verified_layout"].strip(),"missing role text")
        f=safe_path(root,r["image_path"]);require(sha(f)==r["source_sha256"],"original image hash mismatch")
    return release,rows

def atomic_save(obj,path):
    tmp=path.with_suffix(".tmp");torch.save(obj,tmp);os.replace(tmp,path)
def atomic_json(obj,path):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8");os.replace(tmp,path)

def prepare(rows,root):
    data=[]
    for r in rows:
        with Image.open(safe_path(root,r["image_path"])) as f:
            data.append(np.asarray(f.convert("RGB").resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32))
    x=torch.tensor(np.stack(data)).permute(0,3,1,2)/127.5-1
    p,cov=hard_palette(x);pp=p[:,[2,0,1]]
    e=(cov>=.10)&(.5*(p-pp).abs().sum(1)>=.20)
    p=torch.where(p.sum(1,keepdim=True)>0,p,torch.full_like(p,1/3))
    v=palette_text(p);target=v.float()/100
    s=[prompt(r["verified_morphology"],palette_phrase(v[i]),r["verified_layout"]) for i,r in enumerate(rows)]
    t=[prompt(r["verified_morphology"],palette_phrase(v[i,[2,0,1]]),r["verified_layout"]) for i,r in enumerate(rows)]
    vocab=make_vocab(s+t);ids,roles=encode(s+t,vocab)
    return x,target,e,ids,roles,vocab

def run(path,out):
    release,rows=validate_release(path);identity=sha(path)
    require(torch.cuda.is_available(),"CUDA GPU required")
    require("T4" in torch.cuda.get_device_name(0),"approved GPU is T4")
    device=torch.device("cuda:0")
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    x,p,eligible,ids,roles,vocab=prepare(rows,path.parent)
    out.mkdir(parents=True,exist_ok=True)
    statefile=out/"BUDGET_STATE.json"
    require(statefile.exists() or not any(out.glob("*/checkpoint_*.pt")),"budget ledger missing for existing checkpoints")
    state=json.loads(statefile.read_text()) if statefile.exists() else {"release_sha256":identity,"gpu_seconds_reserved":0.,"attempted_updates":0,"finished":[]}
    atomic_json(state,statefile)
    require(state["release_sha256"]==identity,"release changed")
    # Persistent per-step reservation; a crash retains the reserved interval rather than resetting budget.
    cats=("flora","fauna","dekoratif","geometris")
    pools={k:[i for i,r in enumerate(rows) if r["category"]==k] for k in cats}
    n=len(rows)
    x,p,eligible,ids,roles=(t.to(device) for t in (x,p,eligible,ids,roles))
    for arm in release["arms"]:
        if arm in state["finished"]:continue
        torch.manual_seed(42);torch.cuda.manual_seed_all(42);random.seed(42);np.random.seed(42)
        E=RoleSemanticStudent(len(vocab)+2).to(device);G=Generator().to(device);D=Discriminator().to(device)
        go=torch.optim.Adam(list(E.parameters())+list(G.parameters()),lr=2e-4,betas=(0.0,.9))
        do=torch.optim.Adam(D.parameters(),lr=2e-4,betas=(0.0,.9))
        rng=torch.Generator(device="cpu").manual_seed(42)
        dest=out/arm;dest.mkdir(exist_ok=True);start=0;history=[]
        receipt=dest/"LATEST_CHECKPOINT.json"
        if receipt.exists():
            rec=json.loads(receipt.read_text());ck=safe_path(dest,rec["checkpoint"])
            require(rec["release_sha256"]==identity and sha(ck)==rec["checkpoint_sha256"],"checkpoint digest mismatch")
            # Only own verified checkpoints; release identity and digest checked first.
            a=torch.load(ck,map_location="cpu",weights_only=False)
            require(a["release_sha256"]==identity and a["arm"]==arm,"checkpoint identity mismatch")
            for model,key in ((E,"E"),(G,"G"),(D,"D")):model.load_state_dict(a[key])
            go.load_state_dict(a["go"]);do.load_state_dict(a["do"])
            rng.set_state(a["batch_rng"]);torch.set_rng_state(a["cpu_rng"]);torch.cuda.set_rng_state_all(a["cuda_rng"])
            random.setstate(a["python_rng"]);np.random.set_state(a["numpy_rng"])
            start=a["step"];history=a["history"]
        require(0<=start<=300,"bad checkpoint step")
        if start==300:
            if arm not in state["finished"]:state["finished"].append(arm);atomic_json(state,statefile)
            continue
        for block in range(start,300,10):
            for step in range(block+1,min(block+10,300)+1):
                previous=state["gpu_seconds_reserved"]
                require(previous+60<=7200,"insufficient remaining GPU budget for next step")
                # 60s conservative crash reservation; completed steps replace it with measured time.
                # A hung GPU kernel still needs the external Kaggle session timeout; this is not a hard watchdog.
                state["gpu_seconds_reserved"]=previous+60
                state["attempted_updates"]+=1
                atomic_json(state,statefile);begin=time.monotonic()
                ix=[pools[k][j] for k in cats for j in torch.randperm(12,generator=rng)[:2].tolist()]
                pair=ix+[i+n for i in ix];z=torch.randn(8,100,generator=rng).to(device);zz=torch.cat((z,z))
                real=torch.cat((x[ix],cycle(x[ix])));allowed=global_allowed([rows[i]["category"] for i in ix]*2).to(device)
                D.train();D.requires_grad_(True);do.zero_grad(set_to_none=True);go.zero_grad(set_to_none=True)
                with torch.no_grad():c=E(ids[pair],roles[pair],ARMS[arm][0]);fake=G(zz,c)
                dl=d_objective(D,real,fake,c,allowed);require(bool(torch.isfinite(dl)),"nonfinite D");dl.backward()
                require(all(q.grad is None or torch.isfinite(q.grad).all() for q in D.parameters()),"nonfinite D gradient");do.step()
                D.zero_grad(set_to_none=True);D.requires_grad_(False);D.eval()
                c=E(ids[pair],roles[pair],ARMS[arm][0]);fake=G(zz,c)
                gl,parts=g_objective(D,fake,c,allowed,p[ix],eligible[ix],arm)
                require(bool(torch.isfinite(gl)),"nonfinite G");gl.backward()
                require(all(q.grad is None or torch.isfinite(q.grad).all() for m in (E,G) for q in m.parameters()),"nonfinite G gradient");go.step()
                history.append({"step":step,"D":float(dl.detach()),"G":float(gl.detach()),**{k:float(v.detach()) for k,v in parts.items()}})
                torch.cuda.synchronize()
                state["gpu_seconds_reserved"]=previous+time.monotonic()-begin
                atomic_json(state,statefile)
                require(state["gpu_seconds_reserved"]<7200,"GPU budget exhausted; no extra run")
            ck=dest/f"checkpoint_{step:03d}.pt"
            atomic_save({"release_sha256":identity,"arm":arm,"step":step,"E":E.state_dict(),"G":G.state_dict(),"D":D.state_dict(),"go":go.state_dict(),"do":do.state_dict(),"batch_rng":rng.get_state(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"history":history},ck)
            digest=sha(ck)
            atomic_json({"arm":arm,"step":step,"checkpoint":ck.name,"checkpoint_sha256":digest,"release_sha256":identity},receipt)
            atomic_json({"arm":arm,"step":step,"checkpoint_sha256":digest,"release_sha256":identity,"history":history},dest/"RUN_LOG.json")
            # Preserve 100/200/300 milestones and the current rolling 10-step checkpoint.
            for old in dest.glob("checkpoint_*.pt"):
                if old!=ck and int(old.stem.rsplit("_",1)[1]) not in (100,200,300):old.unlink()
            print(arm,step,"checkpoint",digest,flush=True)
        state["finished"].append(arm);atomic_json(state,statefile)
    print("Training arms completed. Development evaluation requires separate evaluator; no test access.")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--release",type=Path,required=True);ap.add_argument("--out",type=Path);ap.add_argument("--check",action="store_true");args=ap.parse_args()
    if not args.release.is_file():raise SystemExit("HOLD: approved release file is absent")
    if args.check:validate_release(args.release);print("Release preflight passed (not training).")
    else:
        require(args.out is not None,"output directory required")
        run(args.release,args.out)
