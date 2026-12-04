from pathlib import Path
import json
p=Path(__file__).resolve().parent;o=p/'KAGGLE_KERNEL_V9_FUSION';o.mkdir(exist_ok=True)
s=(p/'KAGGLE_KERNEL_V8_COMPONENTS/v8_components_bundle.py').read_text(encoding='utf-8')
# Retain parent architecture and utility functions; exclude V8 entry point.
s=s[:s.index('def main(root,dry,config):')]+(p/'v9_fusion_runner.py').read_text(encoding='utf-8')
compile(s,'v9_fusion_bundle.py','exec');(o/'v9_fusion_bundle.py').write_text(s,encoding='utf-8')
(o/'kernel-metadata.json').write_text(json.dumps(dict(id='niluhwiwiksrirahayu/sf-endekgan-v9-fusion-seed42',title='SF-EndekGAN V9 Fusion Seed42',code_file='v9_fusion_bundle.py',language='python',kernel_type='script',is_private='true',enable_gpu='true',enable_internet='false',dataset_sources=['niluhwiwiksrirahayu/sf-endekgan-v9-fusion-private'],competition_sources=[],kernel_sources=[]),indent=2))
print('Bundle compiled')
