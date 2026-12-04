from pathlib import Path
import json
p=Path(__file__).resolve().parent
o=p/'KAGGLE_KERNEL_V7_COMPONENTS';o.mkdir(exist_ok=True)
base=(p/'sf_endekgan_candidate.py').read_text(encoding='utf-8').split('class AdaIN')[0]
runner=(p/'kaggle_v7_components.py').read_text(encoding='utf-8').replace('from sf_endekgan_candidate import SemanticStudent','')
src=base+'\n'+runner
compile(src,'v7_components_bundle.py','exec')
(o/'v7_components_bundle.py').write_text(src,encoding='utf-8')
(o/'kernel-metadata.json').write_text(json.dumps(dict(id='niluhwiwiksrirahayu/sf-endekgan-v7-components-seed42',title='SF-EndekGAN V7 Components Seed42',code_file='v7_components_bundle.py',language='python',kernel_type='script',is_private='true',enable_gpu='true',enable_internet='false',dataset_sources=['niluhwiwiksrirahayu/sf-endekgan-v7-components-private'],competition_sources=[],kernel_sources=[]),indent=2))
print('Compiled V7 private bundle')
