# V13 A2 follow-up / A3 candidate (2026-12-07)

A2 completed 1400 Tesla T4 optimizer updates; GPU FP32 inverse max 3.3021e-5, FP64 5.6621e-14; CPU reproduction FP32 2.3842e-6, FP64 8.1046e-15. All original gates pass. Independent generalization is untested.

## Coefficient-ray diagnostic
Scale the frozen A2 coefficients by alpha in {0,.25,.5,.75,1}; no optimization. Same 51 fit-only outer envelopes/20 sources; no probe or legacy targets. See COEFFICIENT_RAY_AUDIT.json. Reduced deformation sacrifices IoU; contour margin and conditioning need not vary monotonically. Alpha=.75 barely clears original IoU threshold but max sampled interior condition remains 28.45. Do not replace trained A2 with a scaled checkpoint. Grid64 and 1024 contour samples are not a certified global bound.

## Candidate A3 tail-risk regularizer
For positive determinant D and singular values sigma1>=sigma2, q=||J||_F^2/D=kappa+1/kappa. Define e=[log q-log(3+1/3)]_+^2 + [|log D|-log 4]_+^2. For each target and region, R(e)=0.5 mean(top 5% e)+0.5 max(e). Average R_inside+R_contour+0.25 R_outside across targets. If the pointwise constraints kappa<=3 and D in [1/4,4] actually hold, then sigma_min>=sqrt(1/12) and sigma_max<=sqrt(12). Sampled penalties do not guarantee those constraints. Retain A2 contour and digital topology losses; replace its mean distortion term rather than treating topology as morphology. Candidate code passed synthetic identity and nonidentity forward/backward, zero optimizer steps.

Proposed next GPU experiment (not executed): paired fresh-start A2 control and A3 candidate, same 51 fit targets, seed42, seven groups, 200 steps/group, lr .018, same architecture, no probes. A3 replaces .01 mean distortion term with .01 tail-risk term; preserve other weights. Compare original gates and dense foreground/contour/background max and P99 condition, singular extrema, phase and boundary checks. Predefine the primary comparison (lower sampled max interior condition and contour condition while keeping original engineering gates); report tradeoff and no claim of global certification. If the candidate passes, evaluate independent source groups with a locked protocol before any text-conditioned claims. One seed is feasibility only. No A3 training result exists yet.

## Related work and scope
Behrmann et al. (ICML 2019), https://proceedings.mlr.press/v97/behrmann19a.html; Behrmann et al. (AISTATS 2021), https://proceedings.mlr.press/v130/behrmann21a.html; Koehler et al. (ICML 2021), https://proceedings.mlr.press/v139/koehler21a.html. Invertibility and conditioning are known problems, not novelty claims. Potential research contribution is morphology-aware region-specific distortion control jointly evaluated with digital topology and field of view, subject to comparison and literature review. Outer envelopes alone do not capture internal motif ink or cultural authenticity.

Decision: A2 retained; GO for matched A3 feasibility pilot only; HOLD Stage B and full GAN training. No private data or per-target checkpoints exported.
