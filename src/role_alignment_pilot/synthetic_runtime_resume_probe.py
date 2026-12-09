"""Synthetic-only runtime/restore probe for existing SF-EndekGAN implementation.
Never reads research images, manifests, or real prompts. Not the pilot.
Run CPU locally or T4 in a private code-only notebook.
"""
import argparse,hashlib,json,random,tempfile
from pathlib import Path
import numpy as np
import torch
from sf_endekgan_role_alignment import RoleSemanticStudent,Generator,Discriminator,global_allowed,d_objective,g_objective
from run_role_alignment_pilot import atomic_save
def main(device,out):
    torch.set_num_threads(2)
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    if device.type=="cuda":
        assert "T4" in torch.cuda.get_device_name(0),"Expected Tesla T4"
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    # Two artificial sources in different categories and paired channel permutation.
    ids=torch.tensor([[2,3,4,0],[5,6,7,0],[2,6,4,0],[5,3,7,0]],device=device)
    roles=torch.tensor([[1,2,3,0]]*4,device=device)
    cats=["synthetic_a","synthetic_b"]*2
    allowed=global_allowed(cats).to(device)
    p=torch.tensor([[.8,.1,.1],[.1,.8,.1]],device=device)
    eligible=torch.tensor([True,True],device=device)
    def models():
        E=RoleSemanticStudent(8).to(device);G=Generator().to(device);D=Discriminator().to(device)
        go=torch.optim.Adam(list(E.parameters())+list(G.parameters()),lr=.0002,betas=(0.0,.9))
        do=torch.optim.Adam(D.parameters(),lr=.0002,betas=(0.0,.9))
        return E,G,D,go,do
    def step(m):
        E,G,D,go,do=m
        z=torch.randn(2,100,device=device);zz=torch.cat((z,z))
        x=torch.rand(2,3,128,128,device=device)*2-1;real=torch.cat((x,x[:,[2,0,1]]))
        D.train();D.requires_grad_(True);do.zero_grad(set_to_none=True);go.zero_grad(set_to_none=True)
        with torch.no_grad():
            c=E(ids,roles,True);fake=G(zz,c)
        dl=d_objective(D,real,fake,c,allowed);assert bool(torch.isfinite(dl));dl.backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in D.parameters());do.step()
        D.zero_grad(set_to_none=True);D.requires_grad_(False);D.eval()
        c=E(ids,roles,True);fake=G(zz,c)
        gl,_=g_objective(D,fake,c,allowed,p,eligible,"D")
        assert bool(torch.isfinite(gl));gl.backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for a in (E,G) for v in a.parameters());go.step()
        return [float(dl.detach()),float(gl.detach())]
    m=models();first=step(m)
    out.mkdir(parents=True,exist_ok=True)
    ck=out/"SYNTHETIC_TEMP_CHECKPOINT.pt";assert not ck.exists()
    try:
        state={k:o.state_dict() for k,o in zip(("E","G","D","go","do"),m)}
        state.update(cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None,python_rng=random.getstate(),numpy_rng=np.random.get_state(),step=1)
        atomic_save(state,ck);digest=hashlib.sha256(ck.read_bytes()).hexdigest()
        ref=step(m)
        resumed=models();r=torch.load(ck,map_location="cpu",weights_only=False)
        assert r["step"]==1
        for k,o in zip(("E","G","D","go","do"),resumed):o.load_state_dict(r[k])
        torch.set_rng_state(r["cpu_rng"]);random.setstate(r["python_rng"]);np.random.set_state(r["numpy_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(r["cuda_rng"])
        actual=step(resumed)
        max_delta=max(float((a-b).abs().max()) for u,v in zip(m[:3],resumed[:3]) for a,b in zip(u.state_dict().values(),v.state_dict().values()))
        delta=max(abs(a-b) for a,b in zip(ref,actual))
        assert delta<=1e-5 and max_delta<=1e-5,(delta,max_delta)
        report={"status":"SYNTHETIC_RUNTIME_RESUME_PASS","device":str(device),"torch":torch.__version__,"gpu_name":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"first_step_losses":first,"continuation_losses":ref,"resumed_losses":actual,"max_loss_delta":delta,"max_state_delta":max_delta,"temporary_checkpoint_sha256":digest,"synthetic_paired_updates_executed":3,"research_optimizer_steps":0,"research_data_accessed":False,"pilot_authorized":False,"limitations":"Synthetic Arm D optimizer/restore probe only. Does not execute full training runner, evaluate model performance or establish two-hour GPU budget."}
        (out/"SYNTHETIC_RUNTIME_RECEIPT.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2),flush=True)
    finally:
        if ck.exists():ck.unlink()
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--device",choices=["cpu","cuda"],required=True);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():raise SystemExit("CUDA unavailable")
    main(torch.device(args.device),args.out)
