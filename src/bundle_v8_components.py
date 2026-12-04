from pathlib import Path
import json
p=Path(__file__).resolve().parent
base=(p/'kaggle_v7_components.py').read_text(encoding='utf-8')
head=base[:base.index('def main(')]
run=base[base.index('def main('):base.index("if __name__=='__main__':")]
run=run.replace('def main(root,dry):','def main(root,dry,config):')
run=run.replace("branches={'shape':ShapeBranch(v).to(dev),'layout':LayoutBranch(v).to(dev),'texture':TextureBranch(v).to(dev)}",'''if config=='matched':
        fit=fit[d['new_shape'][fit]==0];pf=pf[d['new_pair'][pf]==0]
    assert len(fit)==(35 if config=='matched' else qc['fit_targets'])
    branches={'shape':V8Shape(v).to(dev),'layout':V8Layout(v).to(dev),'texture':V8Texture(v).to(dev)}
    _,fm,_=imgs(fit)
    proto=torch.stack([torch.stack([coarse(fm[np.flatnonzero((d['cat'][fit]==k)&(d['source'][fit]==i))]).mean(0) for i in np.unique(d['source'][fit][d['cat'][fit]==k])]).mean(0) for k in range(4)])''')
run=run.replace("return F.smooth_l1_loss(model(t('pair_txt',idx).long()),t('pair_target',idx).float())","return layout_objective(model(t('pair_txt',idx).long()),t('pair_target',idx).float(),t('pair_layout',idx).long())")
run=run.replace('p,mu,lv=model(txt,m);return sloss(p,m,mu,lv)','return shape_objective(model,txt,m,t("cat",idx).long(),proto)')
run=run.replace('p,_=model(txt,m,r);return mae(p,m,r).mean()','p,_=model(txt,m,r);return texture_objective(p,m,r)')
run=run.replace("Path(__file__).with_name('V7_COMPONENT_INTEGRATED_SMOKE.json')","Path(__file__).with_name('V8_'+config+'_SMOKE.json')")
run=run.replace("Path('/kaggle/working/v7_components')","Path('/kaggle/working/v8_components')/config").replace("O.mkdir(exist_ok=False)","O.mkdir(exist_ok=False,parents=True)")
run=run.replace("seed=42,state=m.state_dict()","seed=42,config=config,state=m.state_dict()")
# Evaluate prior-only probes with exactly V7 CPU RNG seeds; keep actual generated masks separate from private audit crops.
anchor="        sheet.save(O/'PRIVATE_COMPONENT_REVIEW.png')"
run=run.replace(anchor,anchor+'''
        names=['bunga','burung','roset','belah ketupat'];pr={};panel=Image.new('RGB',(640,360),'white');pen=ImageDraw.Draw(panel);all_masks=[]
        zz=torch.cat([torch.randn(1,32,generator=torch.Generator().manual_seed(s)) for s in (42,123,2025,10,20,30,40,50)]).to(dev)
        for k,name in enumerate(names):
            ids=[vocab[w] for w in ['motif']+name.split()];tt=torch.tensor([ids+[0]*(12-len(ids))]*8,device=dev)
            soft=branches['shape'].decode(tt,zz);aa=soft>=.5;all_masks.append(aa)
            near=fm[np.flatnonzero(d['cat'][fit]==k)]
            sims=[float(iou(soft[j:j+1].expand_as(near),near).max()) for j in range(8)]
            pair=[float(iou(soft[i:i+1],soft[j:j+1])[0]) for i in range(8) for j in range(i+1,8)]
            pr[name]=dict(samples=8,foreground_fraction=float(aa.float().mean()),empty_masks=int((aa.sum((1,2,3))==0).sum()),mean_pairwise_iou=float(np.mean(pair)),mean_nearest_fit_iou=float(np.mean(sims)),max_nearest_fit_iou=max(sims))
            for j in range(8):
                im=Image.fromarray(aa[j,0].byte().cpu().numpy()*255);im.save(O/f'prior_{k}_{j}.png');panel.paste(im.convert('RGB'),(j*80,k*90+18));pen.text((j*80,k*90),f'{name[:7]} {j}',fill='black')
        cross=[float(iou(all_masks[i].float(),all_masks[j].float()).mean()) for i in range(4) for j in range(i+1,4)]
        results['prior']=dict(per_category=pr,mean_cross_category_same_latent_iou=float(np.mean(cross)))
        panel.save(O/'PRIOR_ONLY_REVIEW.png')''')
run=run.replace("steps_per_branch=200,seed=42,device=","steps_per_branch=200,seed=42,config=config,fit_sources=len(set(d['source'][fit])),fit_targets=len(fit),fit_pairs=len(pf),device=")
run=run.replace("scope='Conditional reconstruction diagnostic only; internal source-disjoint audit, weak targets, restricted tokens; not full GAN or general text understanding.'","scope='Exploratory component diagnostic; frozen internal V7 audit. No expert/official test. Shape/texture reconstruction uses target inputs. Prior-only is separate; not full GAN.'")
assert "V8Shape(v)" in run and "shape_objective" in run and "mean_cross_category_same_latent_iou" in run
v8=(p/'sf_v8_components.py').read_text(encoding='utf-8').replace('from kaggle_v7_components import ShapeBranch as V7Shape, LayoutBranch as V7Layout, TextureBranch as V7Texture, mae','V7Shape=ShapeBranch;V7Layout=LayoutBranch;V7Texture=TextureBranch')
student=(p/'sf_endekgan_candidate.py').read_text(encoding='utf-8').split('class AdaIN')[0]
head=head.replace('from sf_endekgan_candidate import SemanticStudent','')
entry="""if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--dry',action='store_true');a=ap.parse_args()
    root=Path(a.dataset) if a.dataset else next(Path('/kaggle/input').rglob('components.npz')).parent
    for config in ('matched','expanded'):main(root,a.dry,config)
"""
src=student+'\n'+head+'\n'+v8+'\n'+run+'\n'+entry
compile(src,'v8_components_bundle.py','exec')
o=p/'KAGGLE_KERNEL_V8_COMPONENTS';o.mkdir(exist_ok=True)
(o/'v8_components_bundle.py').write_text(src,encoding='utf-8')
(o/'kernel-metadata.json').write_text(json.dumps(dict(id='niluhwiwiksrirahayu/sf-endekgan-v8-components-seed42',title='SF-EndekGAN V8 Components Seed42',code_file='v8_components_bundle.py',language='python',kernel_type='script',is_private='true',enable_gpu='true',enable_internet='false',dataset_sources=['niluhwiwiksrirahayu/sf-endekgan-v8-components-private'],competition_sources=[],kernel_sources=[]),indent=2))
print('Compiled V8 bundle',len(src))
