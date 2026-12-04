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

## Technical pilot V3 — 2026-12-04
This supersedes the earlier expert-approval pretraining gate. Expert evaluation is reserved for generated outputs. Technical QC does not certify semantics.
- 370/370 source identities matched historical metadata; original prompts contain image-specific inconsistencies.
- 295 train-only AI caption candidates passed technical checks; one candidate quarantined. No validation/test images in pilot payload.
- Two strict 64px repeat candidates, 293 full-image fallbacks. Dual-path implementation passes synthetic tests but V3 fixes full-image route and freezes router/periodic refiner.
- Frozen MiniLM embeddings precomputed; 191 vocabulary tokens; 16 technical probes, two latent seeds. Real-data forward/backward on CPU passed without optimization.
- V3 uses adversarial, weak structure/palette, teacher distillation, reconstruction, diversity and synthetic area-ranked palette-slot counterfactual losses. Slot edits are not verified semantic role edits.
- Private dataset uploaded (9/9 files). Kaggle kernel version 1 submitted and status RUNNING verified on 2026-12-04. Seed42, GPU, 500 steps G and D, batch4, 128px. No completion, trained checkpoint or semantic performance claim.
- src/kaggle_technical_v3.py is the exploratory runner; older runners are archived candidates. src/evaluate_technical_probes.py is a diagnostic only, not a held-out or expert score.
- src/sf_pilot_runtime.py rejects missing checkpoints; it is a local adapter template, not a standalone public application. Raw arrays, photos, credentials and private source metadata excluded.
- Pilot: https://www.kaggle.com/code/niluhwiwiksrirahayu/sf-endekgan-technical-pilot-v3-seed42 (private).

### Kernel retry (2026-12-04)
Version 1 exited before optimizer initialization because the Kaggle PyTorch version requires both Adam beta values to be floats. Changed (0,.99) to (0.0,0.99) only. Version 2 submitted; no completed training result yet.
