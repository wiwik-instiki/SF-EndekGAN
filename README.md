# SF-EndekGAN
Research in progress: controllable text-to-image generation of Balinese Endek motifs using factorized semantic conditioning, learned structure, palette composition and adversarial refinement.

## Status (2026-12-03)
No SF-EndekGAN model has been trained. Existing inference evidence comes from archived V2/DF-GAN checkpoints, third-party AttnGAN COCO, recovered RupaGen (assumed LoRA alpha/r=1) and procedural proof. These outputs do not establish motif-specific adherence.
- 296 training caption drafts, zero human approvals.
- One cross-split high-correlation candidate, quarantined on training side pending review.
- Weak palette decomposition: 296 sources, not semantic masks.
- Repeat-cell screen: 26/296 axis-aligned candidates, zero verified cells.
- Fixed 32px repeat prototype and palette intervention loss passed synthetic gradient tests; no learned period selection or real-data training.
- Restricted prompt parser: three accepted and three rejected tests; no trained checkpoint.
- Kaggle pilot held pending approved release and integration of repeat/counterfactual objectives. Current runner uses prior full-image architecture only.

## Contents and reproduction
src contains candidate models, parser and guarded pilot runner. results contains sanitized diagnostics and generated baseline images. Raw dataset, third-party weights and credentials excluded.
Python 3, PyTorch, NumPy, Pillow and sentence-transformers required. Run python src/sf_repeat_counterfactual.py and python src/prompt_parser.py for synthetic checks. No approved dataset distributed; no full experiments, novelty or superiority claim.
