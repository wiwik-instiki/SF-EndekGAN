"""V6 training-only candidate loss: localized visual anchors and repeat-patch relations.
No ground-truth segmentation, no cultural assessment, no inference-time crop retrieval.
"""
import torch
import torch.nn.functional as F
def descriptor(im,box):
    x,y,X,Y=box
    a=F.interpolate(im[...,y:Y,x:X],size=(24,24),mode='bilinear',align_corners=False)
    g=(a*a.new_tensor([.299,.587,.114]).view(1,3,1,1)).sum(1,keepdim=True)
    # retain coarse edge positions while reducing illumination dependence
    dx=F.pad(g[:,:,:,1:]-g[:,:,:,:-1],(0,1,0,0))
    dy=F.pad(g[:,:,1:,:]-g[:,:,:-1,:],(0,0,0,1))
    m=torch.sqrt(dx.square()+dy.square()+1e-6)
    m=m/(m.mean((2,3),keepdim=True)+.03)
    return torch.cat([F.avg_pool2d(m,3),F.avg_pool2d(dx.abs(),3)*4,F.avg_pool2d(dy.abs(),3)*4],1)
def grounding_loss(pred,real,indices,anchors,pairs):
    roi=[];rel=[]
    for j,i in enumerate(indices):
        a=pred[j:j+1];b=real[j:j+1]
        for box in anchors.get(i,[]):
            roi.append(F.smooth_l1_loss(descriptor(a,box),descriptor(b,box).detach()))
        for p in pairs.get(i,[]):
            n=p['size'];x,y,X,Y=p['x'],p['y'],p['x2'],p['y2']
            b1=(x,y,x+n,y+n);b2=(X,Y,X+n,Y+n)
            # Match real patch difference, rather than force identical generated regions.
            fa,fb=descriptor(a,b1),descriptor(a,b2)
            ra,rb=descriptor(b,b1).detach(),descriptor(b,b2).detach()
            rel.append(F.smooth_l1_loss(fa-fb,ra-rb)+.5*(F.smooth_l1_loss(fa,ra)+F.smooth_l1_loss(fb,rb)))
    z=pred.sum()*0
    return (torch.stack(roi).mean() if roi else z,torch.stack(rel).mean() if rel else z,len(roi),len(rel))
if __name__=='__main__':
    import json
    from pathlib import Path
    from kaggle_technical_v3 import load
    from kaggle_grounded_v4 import prepare,tensor_batch
    from sf_hierarchical_v5 import HierarchicalGAN
    P=Path(__file__).resolve().parent
    d,v,*_=load(P/'KAGGLE_TECHNICAL_V3_PRIVATE');prepare(d,v)
    aa=json.loads((P/'V6_REPEAT_QC_PRIVATE/VISUAL_DRAFT_BOXES.json').read_text())
    rr=json.loads((P/'V6_REPEAT_QC_PRIVATE/pairs.json').read_text())
    anchors={r['index']:r['boxes'] for r in aa}
    pairs={r['index']:[q for q in r['pairs'] if q['ncc']>=.85 and q['rgb_corr']>=.8] for r in rr}
    torch.manual_seed(42);torch.set_num_threads(2)
    idx=[2,138,225,281];s,cat,lay,real,mask,pal,teacher=tensor_batch(d,idx,'cpu')
    G=HierarchicalGAN(len(v)+2);z,_,_=G.posterior(mask,torch.randn(4,100))
    pred,*_=G(s,cat,lay,z,pal)
    a,b,n,m=grounding_loss(pred,real,idx,anchors,pairs)
    assert n>0 and m>0
    loss=a+b;assert torch.isfinite(loss);loss.backward()
    g=sum(float(p.grad.detach().square().sum()) for p in G.parameters() if p.grad is not None)**.5
    assert 0<g<float('inf')
    result=dict(status='PASS_REAL_DATA_GRADIENT_NO_OPTIMIZATION',anchor_loss=float(a),repeat_relation_loss=float(b),gradient_norm=g,anchor_boxes=n,repeat_pairs=m,source_indices=idx,optimizer_steps=0,scope='V6 loss prototype only; no trained generator or semantic claim')
    print(json.dumps(result,indent=2));(P/'V6_REAL_DATA_SMOKE.json').write_text(json.dumps(result,indent=2))
