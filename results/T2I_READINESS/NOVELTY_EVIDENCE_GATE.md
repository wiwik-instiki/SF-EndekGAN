# SF-EndekGAN — novelty evidence gate (2026-12-08)

Original title, method name, text-only RGB Endek generation, dissertation scope and journal target remain locked. This is a candidate contribution and literature-screening record, not an implemented new version or a claim of originality.

Closest works to inspect:
- DF-GAN, CVPR 2022, deep text-image fusion and matching-aware discriminator: https://mlanthology.org/cvpr/2022/tao2022cvpr-dfgan/
- WSC-GAN, 2023, sentence/word contrastive alignment: https://pubmed.ncbi.nlm.nih.gov/37673029/
- SF-GAN, semantic fusion, contrastive loss and dynamic convolution: https://www.sciencedirect.com/science/article/pii/S0957417424024503
- BA-GAN, bi-affine semantic fusion, contrastive consistency and lightweight parameters: https://doi.org/10.1145/3743093.3771058
- ACTIG, IJCV 2025, attribute-centric contrastive loss with CLIP-A and feature augmentation/image-free training: https://doi.org/10.1007/s11263-025-02371-0
- EvoGen, ICLR 2025, contrastive minimal-discrepancy image pairs and diffusion curriculum: https://mlanthology.org/iclr/2025/han2025iclr-progressive/
- T2I-CompBench++, TPAMI 2025, attribute binding and compositional evaluation: https://doi.org/10.1109/tpami.2025.3531907
- Endek LoRA diffusion, JANAPATI 2026: https://ejournal.undiksha.ac.id/index.php/janapati/article/view/111817
- SR-GAN embroidery pattern generation: https://www.sciencedirect.com/science/article/abs/pii/S1047320326000027

Full ACTIG HTML inspected; SF-GAN, BA-GAN and SR-GAN full texts not accessible during this screening, so claims about absence of similar mechanisms are not justified. Existing work already covers semantic fusion, contrastive learning, compact models, attribute disentanglement, hard negatives and Endek generation. No first-in-world claim.

Candidate differentiator within existing SF-EndekGAN scope: evidence-gated, role-specific semantic alignment for Endek motif morphology, palette, layout; compare verified same-category attribute mismatches with global contrastive alignment, and fixed-noise single-attribute interventions with preservation of nonedited properties. Use existing semantic fusion and counterfactual concepts; no architecture changes authorized. V13 A2 is optional auxiliary geometry evidence only, with failed class-coefficient transfer retained; it cannot substantiate text-to-image novelty. Existing random-init preflight uses cross-category negatives only and has no demonstrated attribute-specific mechanism. Any candidate loss must be specified and reviewed against ACTIG/SF-GAN/BA-GAN/EvoGen before implementation and before training. Do not present standard masked InfoNCE or weighted sums as new mathematics.

Evidence required: matched text-only EndekGAN-T2I V2 and DF-GAN-MiniLM; SF-GAN or BA-GAN if reproducibly accessible and adapted, and ACTIG-style attribute contrastive control if feasible, else disclose comparator limitations. Domain LoRA baseline only under fair resolution/data/resource reporting. Ablation: same backbone global conditioning vs semantic fusion vs alignment; verify within-category attribute discrimination, edit success and preservation, RGB quality and diversity, inference parameters/FLOPs/latency. Use validated captions, independent source groups, sealed evaluation, paired fixed noise within model, matched budgets, three seeds in final evaluation if pilot passes. No superiority or lightweight claim until measured. Pilot feasibility only, no repeated test tuning. If differentiator is already covered in full prior art or contributes no measurable advantage, report limited domain application/negative result rather than claiming method novelty. No V14 or training release. Existing data gate remains HOLD.
