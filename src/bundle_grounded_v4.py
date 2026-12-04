from pathlib import Path
import json
p=Path(__file__).resolve().parent
dest=p/'KAGGLE_KERNEL_GROUNDED_V4';dest.mkdir(exist_ok=True)
base=(p/'sf_endekgan_candidate.py').read_text(encoding='utf-8').split("if __name__=='__main__':")[0]
v3=(p/'kaggle_technical_v3.py').read_text(encoding='utf-8')
loader=v3[v3.index('def load(root):'):v3.index('def tensors(')]
model=(p/'sf_grounded_v4.py').read_text(encoding='utf-8').replace('from sf_endekgan_candidate import SemanticStudent,ResidualUp','')
run=(p/'kaggle_grounded_v4.py').read_text(encoding='utf-8').replace('from kaggle_technical_v3 import load','').replace('    from sf_grounded_v4 import GroundedGAN,ImageD,StructureD,backward\n','')
# Preserve original dataset and bundle only code for Kaggle script.
src=base+'\n'+model+'\n'+loader+'\n'+run
compile(src,'sf_grounded_v4_bundle.py','exec')
(dest/'sf_grounded_v4_bundle.py').write_text(src,encoding='utf-8')
meta=dict(id='niluhwiwiksrirahayu/sf-endekgan-grounded-v4-seed42',title='SF-EndekGAN Grounded V4 Seed42',code_file='sf_grounded_v4_bundle.py',language='python',kernel_type='script',is_private='true',enable_gpu='true',enable_internet='false',dataset_sources=['niluhwiwiksrirahayu/sf-endekgan-technical-pilot-v3-private'],competition_sources=[],kernel_sources=[])
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('Bundle compiled',len(src),'characters')
