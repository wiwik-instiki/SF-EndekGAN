"""Separate exploratory inference approval. Never changes the training release or its checkpoints."""
from pathlib import Path
import csv,json,hashlib,sys
R=Path(__file__).resolve().parents[1];P=R/'07_PILOT_TRAINING';S=P/'RGB_PRIVATE_RELEASE_STAGING'
from run_role_alignment_pilot import validate_release,require,safe_path
from sf_endekgan_role_alignment import prompt,palette_phrase
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def training_and_plan(root):
    train=root/'APPROVED_RGB_EXPLORATORY_RELEASE.json'
    t,rows=validate_release(train);require(t['status']=='APPROVED_EXPLORATORY_TRAINING','wrong training release')
    stage=root/'07_PILOT_TRAINING/RGB_PRIVATE_RELEASE_STAGING'
    plan=json.loads((stage/'RGB_INDEPENDENT_EVALUATION_CANDIDATE_PRIVATE.json').read_text())
    require(plan['training_release_sha256']==sha(train) and plan['checkpoint_verification_complete'] is True,'checkpoint plan mismatch')
    require(plan['dev_manifest_sha256']==t['dev_manifest_sha256'] and plan['candidate_key_sha256']==t['dev_key_sha256'],'locked development mismatch')
    return train,t,rows,plan
def approved_decisions(root,decision_file,verify_packet=True):
    train,t,rows,plan=training_and_plan(root)
    stage=root/'07_PILOT_TRAINING/RGB_PRIVATE_RELEASE_STAGING'
    if verify_packet:require(sha(stage/'REVIEW_16_DISTRACTORS_PRIVATE.html')==plan['custodian_review_packet_sha256'],'review packet changed')
    review=readcsv(stage/'FINAL_16_DISTRACTOR_CUSTODIAN_REVIEW.csv')
    decisions=readcsv(decision_file);d={x['review_id']:x for x in decisions}
    require(len(decisions)==len(d)==len(review)==16 and set(d)=={x['review_id'] for x in review},'exact 16 decisions required')
    require(all(x['custodian_decision']=='APPROVE' and x['custodian_name'].strip() and x['decision_evidence'].strip() for x in decisions),'HOLD: reject/unsure/missing reasons must be resolved before inference')
    require(len({x['custodian_name'].strip().casefold() for x in decisions})==1,'one accountable custodian required')
    key=stage/'DEV_BLIND_KEY_CANDIDATE_PRIVATE.csv'
    require(sha(key)==plan['candidate_key_sha256'],'candidate key changed')
    dev=json.loads(safe_path(root,t['dev_manifest']).read_text());by={x['source_sha256']:x for x in dev}
    review_by_id={x['review_id']:x for x in review}
    k=readcsv(key);require(len(k)==256 and len({x['trial_id'] for x in k})==256,'key count')
    require({(x['arm'],x['source_id'],x['noise_id']) for x in k}=={(a,s,str(n)) for a in t['arms'] for s in by for n in t['dev_noise_ids']},'key coverage')
    for x in k:
        q=by[x['source_id']];z=review_by_id[str(q['id'])]
        require(x['correct_choice'] in ('1','2') and x['negative_verified']=='NO','candidate key status')
        require(x['caption_'+x['correct_choice']]==z['source_caption'] and x['caption_'+str(3-int(x['correct_choice']))]==z['alternative_caption'] and x['negative_category']==q['category'],'pair binding')
    return train,t,rows,plan,k,decisions
def freeze(decision_file):
    train,t,rows,plan,key,decisions=approved_decisions(R,decision_file)
    out=S/'RGB_INFERENCE_FROZEN_PRIVATE';require(not out.exists(),'refuse overwrite')
    out.mkdir()
    evidence=out/'CUSTODIAN_16_DECISIONS.csv';evidence.write_bytes(Path(decision_file).read_bytes())
    keyfile=out/'DEV_BLIND_KEY_APPROVED_PRIVATE.csv'
    with keyfile.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(key[0]));w.writeheader()
        for row in key:w.writerow(dict(row,negative_verified='YES'))
    r={'status':'APPROVED_EXPLORATORY_INFERENCE','training_release_sha256':sha(train),'design_sha256':t['design_sha256'],'dev_manifest_sha256':t['dev_manifest_sha256'],'checkpoint_hashes':plan['checkpoint_hashes'],'approved_key':keyfile.relative_to(R).as_posix(),'approved_key_sha256':sha(keyfile),'custodian_decisions':evidence.relative_to(R).as_posix(),'custodian_decisions_sha256':sha(evidence),'review_table_sha256':sha(S/'FINAL_16_DISTRACTOR_CUSTODIAN_REVIEW.csv'),'review_packet_sha256':plan['custodian_review_packet_sha256'],'custodian_name':decisions[0]['custodian_name'].strip(),'scope_approval':'User instruction 2026-12-09: GO untuk penyelesaian validasi pembanding dan pelepasan inference menggunakan checkpoint yang tersedia.','scope':'Internal exploratory development inference only; physical fabric lineage unverified, AI technical captions, SF-GAN full text and direct Scopus unresolved. No novelty/generalization/cultural authenticity claims. No training.','no_training':True,'dev_noise_ids':t['dev_noise_ids'],'inference_code_sha256':{n:sha(P/n) for n in ('rgb_exploratory_inference_gate.py','export_rgb_exploratory_inference.py','score_rgb_exploratory_independent.py','independent_rgb_evaluator.py')}}
    dest=out/'INFERENCE_RELEASE.json';put(dest,r);print('Inference release frozen:',sha(dest));return dest
def validate_inference(root,release,key_path):
    train,t,rows,plan=training_and_plan(root)
    e=json.loads(Path(release).read_text(encoding='utf-8'))
    require(e.get('status')=='APPROVED_EXPLORATORY_INFERENCE' and e.get('no_training') is True,'HOLD: no approved inference release')
    require(e['training_release_sha256']==sha(train) and e['design_sha256']==t['design_sha256'] and e['dev_manifest_sha256']==t['dev_manifest_sha256'] and e['checkpoint_hashes']==plan['checkpoint_hashes'] and e['dev_noise_ids']==t['dev_noise_ids'],'training/evaluation identity mismatch')
    for n,h in e['inference_code_sha256'].items():require(sha(root/'07_PILOT_TRAINING'/n)==h,'inference code mismatch')
    evidence=safe_path(root,e['custodian_decisions']);require(sha(evidence)==e['custodian_decisions_sha256'],'custodian evidence changed')
    require(sha(root/'07_PILOT_TRAINING/RGB_PRIVATE_RELEASE_STAGING/FINAL_16_DISTRACTOR_CUSTODIAN_REVIEW.csv')==e["review_table_sha256"] and e["review_packet_sha256"]==plan["custodian_review_packet_sha256"],"review provenance mismatch")
    _,_,_,_,candidate,decisions=approved_decisions(root,evidence,verify_packet=False)
    require(e['custodian_name']==decisions[0]['custodian_name'].strip(),'custodian mismatch')
    require(Path(key_path).resolve()==safe_path(root,e['approved_key']) and sha(key_path)==e['approved_key_sha256'],'approved key mismatch')
    require(readcsv(key_path)==[dict(v,negative_verified='YES') for v in candidate],'approved key does not match confirmed pairs')
    return train,t,rows,e
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python rgb_exploratory_inference_gate.py CUSTODIAN_16_DECISIONS.csv')
    if not Path(sys.argv[1]).is_file():raise SystemExit('HOLD: custodian decision file absent')
    freeze(Path(sys.argv[1]))
