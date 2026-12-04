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

### Completed exploratory pilot V3 (2026-12-04)
Kaggle kernel version 2 completed on Tesla T4: 500 G and 500 D updates, 53.25 s recorded loop time. Both checkpoints (steps 100 and 500) strictly reloaded. All 96 generated probes, 3 contact sheets, training log (20 entries), diagnostic evaluation and checkpoint hashes archived in results/TECHNICAL_PILOT_V3. Checkpoint weights and source data remain private.
The 500-step pilot shows stronger pixel sensitivity to color (RMSE 0.06249) but weak motif (0.00450) and layout (0.01262) sensitivity, with near-collapse across prompts. Red-dominant output persists even for blue prompts (blue fraction 0.96%). Latent MAE 0.02410. These are exploratory technical diagnostics, not semantic accuracy or independent test scores.
Decision: NO-GO for unchanged extension to 2,000 steps. No validated best checkpoint. Step500 exposed in local Studio V0.6 as diagnostic only; actual HTTP POST 200 with strict checkpoint load. Expert review reserved for final generated designs. Proposed next revision: reduce reconstruction-driven collapse, stronger grounded conditional matching, explicit attribute targets, and a matched reconstruction/conditioning pilot. No routing, periodicity, authenticity or novelty superiority claim.
Run python src/evaluate_pilot_v3.py results/TECHNICAL_PILOT_V3 to reproduce probe diagnostics. The pilot runner requires the private training package.

## Grounded V4 exploratory pilot (2026-12-04)
V3 no-go motivated a new candidate: learned hard region maps, explicit palette composition, latent modulation at every upsampling stage, conditional structural discriminator with category/layout supervision and category mismatches, and no pixel reconstruction objective. See results/GROUNDED_V4/V4_PILOT_PROTOCOL.md for limitations.
Actual-data forward/backward passed without local optimization. GPU kernel version 1 submitted under niluhwiwiksrirahayu, 500 updates, same private V3 data, 16 technical probes x 2 latent seeds. Status at submission QUEUED. This is matched steps, not matched compute or a controlled ablation. Explicit palette is a deterministic control; it does not demonstrate learned color adherence. Source category and lexical layout are coarse proxies, not object-level annotations. No V4 trained result claimed.
Private job: https://www.kaggle.com/code/niluhwiwiksrirahayu/sf-endekgan-grounded-v4-seed42

### Completed Grounded V4 exploratory pilot (2026-12-04)
V4 completed 500 G and 500 joint D updates on Tesla T4, recorded elapsed 42.5806 s. Both checkpoints strictly loaded locally; 96 probes, three contact sheets, 20 log entries, comparison panel and diagnostics archived under results/GROUNDED_V4. Weights and source images remain private. At step500, motif/color/layout pixel RMSE = .242975/.431895/.140397 and latent MAE=.035051; V3 values .004504/.062486/.012619/.024101. V4 blue fraction for blue prompts .755836 versus .009590 for V3. Explicit palette produces red/blue control before training, so the color gain is not learned semantic accuracy. V4 latent MAE dropped 77.95% from step100; visual probes remain abstract, without reliable motif identities or horizontal/diagonal adherence. NO-GO unchanged 2000-step extension. No held-out or expert evaluation, no verified best model or routing/periodicity claim. Studio V0.7 diagnostic-only backend using step500 returned HTTP 200; CPU RNG differs from Kaggle CUDA. Runtime requires private checkpoint. Run python src/evaluate_grounded_v4.py for archived image diagnostics; checkpoint hashes are read from existing report when private weights are absent.

## Hierarchical V5 exploratory pilot (2026-12-04)
V4 failed the semantic gate and showed a 77.95% drop in latent MAE between steps100 and500. V5 introduces multiscale region logits, source-specific geometry posterior, multiscale reconstruction, latent regression, coarse diversity margin and a low-pass structural discriminator. Same 295 train-only sources, batch4, 128px, 500 steps, seed42, 16 probes and two latent seeds. Fresh initialization. Actual-data forward/backward and 32 initialization probe checks passed on CPU without optimization. G including training encoder: 1,644,312 parameters; joint D: 1,909,449. Kernel version1 submitted, status QUEUED at submission. No trained V5 result claimed. Explicit palette and weak category/layout conditioning retained. No matched-compute/ablation, held-out evaluation, learned repeat-cell or expert score. See results/HIERARCHICAL_V5/V5_PILOT_PROTOCOL.md. Expert evaluation is reserved for final generated outputs.
Private GPU job: https://www.kaggle.com/code/niluhwiwiksrirahayu/sf-endekgan-hierarchical-v5-seed42

### Completed Hierarchical V5 pilot (2026-12-04)
Version 1 completed 500 generator and 500 joint discriminator updates on Tesla T4, recorded training elapsed 59.8049 s. The API had been reporting queued version 2, while version 1 was already successful; outputs recovered through browser and duplicate version 2 cancelled. 96 V5 probes and 20 finite training log rows verified, two checkpoints strictly loaded and SHA-256 recorded. Comparative diagnostic covers 288 images across V3–V5. At step500 V5 latent MAE .130666 vs V4 .035051; coarse latent MAE .073219 vs .015001; coarse motif RMSE .125870 vs .106374; coarse layout RMSE .025468 vs .039730. V5 latent MAE dropped 19.17% from step100. Visual outputs remain abstract, requested motif identity and arrangement not reliably recognizable. NO-GO unchanged 2000-step extension. Palette is explicit, not learned; no independent expert/held-out evaluation, no ablation or matched-compute claim. Studio V0.8 step500 diagnostic HTTP GET/POST 200, restricted prompt vocabulary and private checkpoint. See results/HIERARCHICAL_V5/V5_DECISION.json and comparative diagnostics. Run python src/evaluate_hierarchical_v5.py for archived probe evaluation (no checkpoint required); local runtime/verifier require private project files.

## V6 motif-grounding preparation (2026-12-04)
Train-only audit of 295 images: 291 connected-component candidate sources but only 54 with confident local displacement orientation; 241 unknown. Multi-scale repeat patch correspondence found 804 pairs in 170 sources (median NCC .8711). Stricter NCC >=.85 and RGB correlation >=.8 yields 503 pairs in 119 sources (fauna only 8). Visual inspection shows real correspondences but partial motifs/borders remain. Twelve AI visual-draft sources with 49 approximate boxes cover four broad categories; not cultural labels or semantic masks. A localized gradient-descriptor reconstruction and repeat-relation loss prototype passed a real-data CPU backward test on 4 sources, 17 anchor boxes and 13 strict repeat pairs; zero optimizer steps. HOLD GPU training: insufficient motif-level supervision and no verified global layout ground truth. Raw source data, private proposals and annotated overlays excluded. See results/V6_GROUNDING_AUDIT/V6_GROUNDING_AUDIT.json. The source prototype requires private train files; no V6 training result claimed.

### Motif-grounded V6 pilot submission (2026-12-04)
Expanded AI visual drafts to 60 distinct image hashes, 15 per category, 163 approximate boxes, 75 retained local centroid relations and 303 capped repeat-patch pairs in 119 train sources. Exact hash uniqueness does not establish independent sources; no expert annotation or verified global layout. V6 adds localized anchor/repeat/spatial relation losses (weights 2/2/1) to the V5 posterior reconstruction branch. G+encoder and D parameter counts remain 1,644,312 and 1,909,449. Real-data integrated backward and palette invariance checks passed; zero local optimizer steps. Fresh 500-update pilot using unchanged 295 train sources and category-balanced sampling submitted to private Kaggle GPU kernel version1, RUNNING confirmed at submission. No V6 trained result claimed. Private annotation coordinates, source images, and embedded bundle excluded. See results/MOTIF_GROUNDED_V6.
