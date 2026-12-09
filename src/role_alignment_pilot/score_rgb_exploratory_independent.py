"""Independent development scoring adapter; no model execution or optimizer."""
from pathlib import Path
import json,argparse,hashlib
import numpy as np
from independent_rgb_evaluator import score,semantic,readcsv,require,ARMS,sha
def main(a):
    e=json.loads(a.inference_release.read_text(encoding="utf-8"))
    require(e.get("status")=="APPROVED_EXPLORATORY_INFERENCE" and e.get("no_training") is True,"inference approval missing")
    for n in ("score_rgb_exploratory_independent.py","independent_rgb_evaluator.py"):
        require(e["inference_code_sha256"][n]==sha(Path(__file__).with_name(n)),"scoring hash mismatch")
    r=json.loads(a.training_release.read_text(encoding="utf-8"))
    require(sha(a.training_release)==e["training_release_sha256"] and r["status"]=="APPROVED_EXPLORATORY_TRAINING","training identity mismatch")
    require(sha(a.dev)==e["dev_manifest_sha256"]==r["dev_manifest_sha256"],"dev hash mismatch")
    require(sha(a.key)==e["approved_key_sha256"],"key mismatch")
    g=json.loads((a.generated/"GENERATION_RECEIPT.json").read_text(encoding="utf-8"))
    require(g["inference_release_sha256"]==sha(a.inference_release) and g["release_sha256"]==sha(a.training_release) and g["key_sha256"]==sha(a.key) and g["checkpoint_sha256"]==e["checkpoint_hashes"] and g["training_repeated"] is False,"generation identity mismatch")
    files=list((a.generated/"BLIND_REVIEW").iterdir())
    require(len(files)==257 and {p.name:sha(p) for p in files}==g["blind_files_sha256"],"blind packet mismatch")
    approval=json.loads(a.provenance.read_text(encoding="utf-8"))
    require(approval.get("confirmed") is True and approval.get("custodian_name")==e["custodian_name"] and approval.get("generation_receipt_sha256")==sha(a.generated/"GENERATION_RECEIPT.json") and approval.get("evidence","").strip(),"HOLD: custodian provenance confirmation required")
    data=a.generated/"GENERATED_DEV_PRIVATE.npz";require(sha(data)==g["generated_sha256"],"generated data changed")
    dev=json.loads(a.dev.read_text(encoding="utf-8"));key=readcsv(a.key);answers=readcsv(a.answers)
    require(len(dev)==16 and len(key)==256 and all(x["negative_verified"]=="YES" for x in key),"unapproved key")
    require(len(answers)==512 and len({x["reviewer"].strip().casefold() for x in answers})==2 and all(x["reviewer"].strip().casefold()!=e["custodian_name"].strip().casefold() for x in answers),"two separate blinded reviewers required")
    with np.load(data,allow_pickle=False) as z:
        ids=[x["source_sha256"] for x in dev];noise=e["dev_noise_ids"]
        require(z["source_ids"].tolist()==ids and z["noise_ids"].tolist()==noise and z["arm_ids"].tolist()==list(ARMS),"array ordering")
        require(z["original"].shape==(4,16,4,3,128,128),"wrong array shape")
        require({(x["arm"],x["source_id"],x["noise_id"]) for x in key}=={(arm,i,str(j)) for arm in ARMS for i in ids for j in noise},"key coverage")
        targets=np.array([x["target_palette_percent"] for x in dev]);eligible=np.array([x["palette_edit_eligible"] for x in dev])
        require(np.array_equal(z["target"],targets) and np.array_equal(z["eligible"],eligible),"target mismatch")
        require(int(eligible.sum())>=8 and all(any(b and x["category"]==k for b,x in zip(eligible,dev)) for k in ("flora","fauna","dekoratif","geometris")),"eligible coverage")
        technical=score(z["original"],z["edited"],targets,eligible)
    sem=semantic(key,answers)
    result={"status":"EXPLORATORY_DEVELOPMENT_ONLY","training_release_sha256":sha(a.training_release),"inference_release_sha256":sha(a.inference_release),"generated_sha256":sha(data),"judgment_sha256":sha(a.answers),"technical":technical,"semantic":sem,"limitations":["Single seed, internal development; physical design lineage unverified.","No external/test claims or established novelty.","Pixel L1 diversity proxy, not LPIPS; forced-choice semantic review not cultural authenticity."]}
    require(not a.out.exists(),"refuse overwrite");a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("inference-release","training-release","dev","key","generated","provenance","answers","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
