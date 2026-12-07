# V13 Stage A — Topology-preserving decoder feasibility

Frozen 2026-12-07 before interpretation of GPU outcomes. Stage A is an oracle per-instance reconstruction test on 51 weak filled outer envelopes from 20 fit sources, not a conditional generator, not an independent test and not a claim of cultural fidelity. The 7 legacy and 8 new V12 diagnostic targets are excluded. V12 probe results remain historical diagnostic evidence only.

## Verified primary literature and adaptation

- Dinh et al., Density Estimation Using Real NVP, ICLR 2017, https://research.google/pubs/density-estimation-using-real-nvp/ — triangular affine coupling provides explicit inverses. We use a spatial coordinate warp, not likelihood-based density estimation.
- Behrmann et al., Invertible Residual Networks, ICML 2019, https://proceedings.mlr.press/v97/behrmann19a.html — alternative contraction-based invertibility; not implemented in this stage.
- Sun et al., Topology-Preserving Shape Reconstruction and Registration via Neural Diffeomorphic Flow, CVPR 2022, https://doi.org/10.1109/CVPR52688.2022.02018 — implicit template deformation; our 2D affine coupling is not a reproduction of their neural ODE.
- Wang et al., TopoGAN, ECCV 2020, https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/5932_ECCV_2020_paper.php — topology distribution learning, reserved as later comparator.
- Stucki et al., Topologically Faithful Image Segmentation via Induced Matching of Persistence Barcodes, ICML 2023, https://proceedings.mlr.press/v202/stucki23a.html — spatial topology matching; later paired loss comparator, not implemented here.
- Kervadec et al., Boundary Loss for Highly Unbalanced Segmentation, MIDL 2019, https://proceedings.mlr.press/v102/kervadec19a.html — signed-distance boundary objective.
- TopoGen: Topology-Aware 3D Generation with Persistence Points, CGF 2025, https://doi.org/10.1111/cgf.70257 — recent topology conditioning in 3D; not directly comparable to this 2D experiment.

## Exact Stage A parameterization

For each fit instance independently, initialize 8 alternating axis coupling blocks to identity. Let u be unchanged coordinate, v changed coordinate. Basis phi_j(u)=exp(-((u-c_j)/0.32)^2) with 17 centers equally spaced on [-2,2], plus bias. s_k(u)=0.35 tanh(w_s^T phi), t_k(u)=0.45 tanh(w_t^T phi). F_k(u,v)=(u,v exp(s_k(u))+t_k(u)); inverse=(u,(v-t_k(u))exp(-s_k(u))). The exact determinant per layer is exp(s_k(u)), and composition determinant is exp(sum_k s_k), bounded between exp(-2.8) and exp(2.8). Smooth globally invertible plane map preserves a disk's continuous topology; numerical rasterization/cropping may break digital topology. The bound is not a minimum-width guarantee.

A neutral disk radius 0.55 in normalized coordinates is transformed by the coupling map. For pixel coordinate x, q=Phi^{-1}(x), logit l=18(0.55^2-||q||^2), p=sigmoid(l). Train with mean BCEWithLogits plus smoothed Dice loss plus 0.25 signed-distance boundary disagreement (p-target)*SDF/64 plus 0.005 squared inverse log determinant. Loss weights are provisional engineering values, not literature optima.

No class template, no target-derived shape retrieval at inference, no PH loss, no Fourier descriptor loss, no constrained optimizer, no text encoder, no GAN. This stage isolates representational feasibility before adding those components. Source-balanced aggregate metrics use within-source means then equal source weighting. Digital topology uses 8-connected foreground and 4-connected background at resolutions 64 and 128, no postprocessing. Report border touches and roundtrip error. See PROTOCOL.json for thresholds fixed before GPU outcomes; they are engineering gates, not literature benchmarks.

Only Kaggle CUDA may perform optimizer updates. CPU smoke and nonidentity analytic Jacobian comparison do not update weights. Seven groups of up to eight independent shapes, 200 AdamW steps per group, 1400 total updates. This budget is not comparable to V12 shared model updates. Per-instance coefficients are not a deployable T2I generator. If capacity passes, next stage is a parameter-matched conditional decoder comparison with newly frozen source-disjoint evaluation before claims of generalization. Avoid publishing source masks, source IDs, private annotations or coefficients.
