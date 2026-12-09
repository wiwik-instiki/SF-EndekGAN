"""Locked technical-only inference. No semantic key, no optimizer, no training."""
from pathlib import Path
import json,hashlib,os,sys,tempfile,zipfile,time
import numpy as np
import torch
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise RuntimeError(m)
def main(root,run_root,out,approval):
    root,run_root,out=map(Path,(root,run_root,out))
    sys.path.insert(0,str(root/'07_PILOT_TRAINING'))
    from run_role_alignment_pilot import validate_release,prepare
    from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,ARMS,prompt,palette_phrase,encode
    from independent_rgb_evaluator import score
    release=root/'APPROVED_RGB_EXPLORATORY_RELEASE.json'
    require(sha(release)==approval['training_release_sha256'],'training release mismatch')
    r,train=validate_release(release)
    require(r['status']=='APPROVED_EXPLORATORY_TRAINING' and approval['status']=='APPROVED_TECHNICAL_ONLY' and approval['no_training'] is True and approval['semantic_evaluation']=='HOLD','scope mismatch')
    require(sha(root/r['design_file'])==approval['design_sha256'],'design mismatch')
    devpath=root/r['dev_manifest'];require(sha(devpath)==approval['dev_manifest_sha256']==r['dev_manifest_sha256'],'dev manifest mismatch')
    require(sha(root/'07_PILOT_TRAINING/independent_rgb_evaluator.py')==r['independent_evaluator_sha256'],'evaluator hash mismatch')
    dev=json.loads(devpath.read_text(encoding='utf-8'));noise=r['dev_noise_ids']
    require(len(dev)==16 and noise==[42,123,2025,3407] and all(x['split']=='development' for x in dev),'scope data mismatch')
    targets=np.array([v['target_palette_percent'] for v in dev]);eligible=np.array([v['palette_edit_eligible'] for v in dev])
    require(targets.shape==(16,3) and (targets>=0).all() and (targets.sum(1)==100).all() and eligible.dtype==np.bool_ and eligible.sum()==15,'locked targets mismatch')
    require(all(any(e and v['category']==k for e,v in zip(eligible,dev)) for k in ('flora','fauna','dekoratif','geometris')),'coverage')
    require(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'approved Tesla T4 required')
    device=torch.device('cuda:0')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    _,_,_,_,_,vocab=prepare(train,root)
    t0=[prompt(v['verified_morphology'],palette_phrase(targets[i]),v['verified_layout']) for i,v in enumerate(dev)]
    t1=[prompt(v['verified_morphology'],palette_phrase(targets[i,[2,0,1]]),v['verified_layout']) for i,v in enumerate(dev)]
    ids,roles=encode(t0+t1,vocab)
    z=torch.stack([torch.randn(100,generator=torch.Generator(device='cpu').manual_seed(i)) for i in noise]).to(device)
    require(not out.exists(),'refuse overwrite')
    original=[];edited=[];receipts={};timing={}
    with torch.inference_mode():
        for a in ARMS:
            ck=run_root/a/'checkpoint_300.pt';log=json.loads((run_root/a/'RUN_LOG.json').read_text())
            h=sha(ck);require(h==approval['checkpoint_hashes'][a]==log['checkpoint_sha256'] and log['release_sha256']==sha(release) and log['step']==300 and log['arm']==a,'checkpoint integrity')
            state=torch.load(ck,map_location='cpu',weights_only=False)
            require(state['release_sha256']==sha(release) and state['arm']==a and state['step']==300,'checkpoint identity')
            E=RoleSemanticStudent(len(vocab)+2).to(device).eval();G=Generator().to(device).eval()
            E.load_state_dict(state['E']);G.load_state_dict(state['G'])
            require(all(torch.isfinite(t).all().item() for m in (E,G) for t in m.state_dict().values()),'nonfinite weights')
            torch.cuda.synchronize();start=time.monotonic()
            c=E(ids.to(device),roles.to(device),ARMS[a][0]);arr=[]
            for i in range(32):
                fake=G(z,c[i:i+1].expand(4,-1))
                require(bool(torch.isfinite(fake).all()),'nonfinite generation')
                arr.append(((fake.clamp(-1,1)+1)*127.5).round().to(torch.uint8).cpu().numpy())
            torch.cuda.synchronize();timing[a]=time.monotonic()-start
            arr=np.stack(arr);original.append(arr[:16]);edited.append(arr[16:]);receipts[a]=h
            del E,G,state
            print('INFERENCE_ARM_COMPLETE',a,128,flush=True)
    x=np.stack(original);y=np.stack(edited)
    require(x.shape==y.shape==(4,16,4,3,128,128),'generation shape mismatch')
    out.mkdir(parents=True)
    npz=out/'GENERATED_DEV_PRIVATE.npz'
    np.savez_compressed(npz,original=x,edited=y,arm_ids=np.array(list(ARMS)),source_ids=np.array([v['source_sha256'] for v in dev]),noise_ids=np.array(noise),target=targets,eligible=eligible)
    with np.load(npz,allow_pickle=False) as q:
        require(np.array_equal(q['target'],targets) and np.array_equal(q['eligible'],eligible),'NPZ binding')
        metrics=score(q['original'],q['edited'],q['target'],q['eligible'])
    receipt={'status':'TECHNICAL_INFERENCE_COMPLETE','training_release_sha256':sha(release),'technical_approval_sha256':approval['approval_sha256'],'design_sha256':approval['design_sha256'],'dev_manifest_sha256':sha(devpath),'checkpoint_sha256':receipts,'evaluator_sha256':sha(root/'07_PILOT_TRAINING/independent_rgb_evaluator.py'),'generated_sha256':sha(npz),'original_images':256,'edited_images':256,'total_images':512,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'noise_ids':noise,'eligible_sources':int(eligible.sum()),'unknown_dev_tokens':int((ids==1).sum()),'total_dev_tokens':int(ids.ne(0).sum()),'forward_seconds_by_arm':timing,'optimizer_steps':0,'semantic_evaluation':'HOLD','candidate_key_used':False,'training_repeated':False,'development_pixels_loaded':False,'official_test_accessed':False}
    (out/'GENERATION_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    (out/'TECHNICAL_METRICS.json').write_text(json.dumps({'status':'EXPLORATORY_TECHNICAL_ONLY','generation_receipt_sha256':sha(out/'GENERATION_RECEIPT.json'),'metrics':metrics,'limitations':['Single seed, internal development only.','Palette TV uses dominant chromatic channels; structure error measures preservation under color edit, not morphology accuracy.','Pixel L1 diversity proxy, not LPIPS.','Semantic evaluation HOLD; no novelty or generalization claim.']},indent=2),encoding='utf-8')
    print('TECHNICAL_INFERENCE_COMPLETE 512',flush=True)
