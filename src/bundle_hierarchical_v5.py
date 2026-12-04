from pathlib import Path
import json
p=Path(__file__).resolve().parent
dest=p/'KAGGLE_KERNEL_HIERARCHICAL_V5';dest.mkdir(exist_ok=True)
base=(p/'sf_endekgan_candidate.py').read_text(encoding='utf-8').split("if __name__=='__main__':")[0]
v3=(p/'kaggle_technical_v3.py').read_text(encoding='utf-8')
loader=v3[v3.index('def load(root):'):v3.index('def tensors(')]
v4=(p/'sf_grounded_v4.py').read_text(encoding='utf-8')
disc=v4[v4.index('class ImageD'):v4.index('def backward(')]
model=(p/'sf_hierarchical_v5.py').read_text(encoding='utf-8').replace('from sf_endekgan_candidate import SemanticStudent,ResidualUp','').replace('from sf_grounded_v4 import ImageD,StructureD,layloss','')
run=(p/'kaggle_hierarchical_v5.py').read_text(encoding='utf-8').replace('from kaggle_technical_v3 import load','').replace('    from sf_grounded_v4 import ImageD,StructureD\n    from sf_hierarchical_v5 import HierarchicalGAN,backward\n','')
src=base+'\n'+disc+'\n'+model+'\n'+loader+'\n'+run
compile(src,'sf_hierarchical_v5_bundle.py','exec')
(dest/'sf_hierarchical_v5_bundle.py').write_text(src,encoding='utf-8')
meta=dict(id='niluhwiwiksrirahayu/sf-endekgan-hierarchical-v5-seed42',title='SF-EndekGAN Hierarchical V5 Seed42',code_file='sf_hierarchical_v5_bundle.py',language='python',kernel_type='script',is_private='true',enable_gpu='true',enable_internet='false',dataset_sources=['niluhwiwiksrirahayu/sf-endekgan-technical-pilot-v3-private'],competition_sources=[],kernel_sources=[])
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('Bundle compiled',len(src),'characters')
