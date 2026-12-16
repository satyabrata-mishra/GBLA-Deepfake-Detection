# Arch4C — Literature and Novelty Check (first pass, 2026-12-16)

**Purpose.** Rule 14 (no novelty claims without literature justification) and `ARCH4C_RESEARCH_CONTRIBUTIONS.md` §5/§7 require a
literature memo before any claim of the form "we propose / we are the first". This is a **first pass**: web searches on
2026-12-16 plus one primary source read in detail (GenD). It is not a systematic review.

**Evidence levels used below.**
- **Read** — primary source text was read for the facts stated (arXiv HTML).
- **Indexed** — facts come from search-result listings / abstracts only; the full text has not been read. Verify before citing.
- **Canonical** — standard reference known to the field; not re-checked in this pass. Verify the bibliographic entry before citing.

---

## 1. Summary

| Arch4C element | Closest prior work found | Verdict |
|---|---|---|
| Frozen CLIP ViT-L/14, LayerNorm tuning, L2-normalised CLS, CE + alignment + uniformity, FF++ c23 (4 generators), 32 frames/video | **GenD** (Yermakov, Čech, Matas, Fritz; arXiv 2508.06248, v3 17 Nov 2025; earlier version arXiv 2503.19683) — *Read* | **Prior art.** Our λ=∞ baseline is a GenD-style recipe. Must be cited as such; no novelty. |
| PEFT comparison (LoRA / BitFit / LN-tuning) on CLIP for deepfakes | GenD supplementary Table S2 — *Read (summary only; table not verified)* | Partly prior. GenD compares LoRA, BitFit, LN-tuning and full fine-tuning on accuracy. Our EXP-M33 adds **matched parameter budgets, adapters and VPT-deep, and calibration**. Empirical contribution, moderate novelty. |
| Prototype / class-mean head (w = c_f − c_r, threshold b, temperature ρ; 2 trainable scalars) | ResProto-FD (AAAI 2026, CLIP residual prototype sets, cosine scoring) — *Indexed*; PUDD (arXiv 2406.15921, DINOv2 prototypes) — *Indexed*; dynamic prototypes (arXiv 2006.15473) — *Indexed*; NCM classifiers (Mensink et al., 2013), Prototypical Networks (Snell et al., 2017) — *Canonical* | Prototype heads for deepfake detection exist. Ours is a **simpler** variant (fixed class-mean direction on an LN-tuned encoder). Low–medium novelty; describe as a design choice, not a new head. |
| Private margin on fakes against the real prototype, ReLU(z·c_r − m_g) | Single-Center Loss (Li et al., CVPR 2021, arXiv 2103.09096) — *Indexed*; later real-centred variants: RCDN (arXiv 2601.12111), LRD-Net with an EMA real centre (arXiv 2604.10862), real-centric consistency learning (arXiv 2205.07201) — *Indexed* | **Related prior art** (real-centred margin losses). Must be cited; our version differs only in using a per-generator margin. |
| Per-generator score-space scalars (m_g, ρ_g) used in training, discarded at deployment | Post-hoc per-domain temperature scaling: MD-TS (Yu, Bates, Ma, Jordan, arXiv 2206.02757) — *Indexed*; cluster-wise post-hoc calibration (Gong et al., arXiv 2104.00742) — *Indexed*. Train-time heads dropped at inference: DFF-Adapter (AAAI-26, forgery-type head) — *Indexed* | No exact prior found in this pass (training-time per-generator margin + temperature, discarded at deployment). **But our own evidence argues against claiming it:** ρ_g is near-uniform (EXP-M28) and neither component is needed for NT AUC; a shared pair works equally well (EXP-M32). Not a contribution. |
| BGTC (batch-mean probability targets via the private temperature) | Train-time calibration losses: MDCA (Hebbalaguppe et al., CVPR 2022, arXiv 2203.13834), DCA (Liang et al., arXiv 2009.04057), MMCE (Kumar et al., ICML 2018) — *Indexed* | Same family (batch-level confidence–frequency matching). Must be cited; at most an adaptation. |
| PSC, the quadratic coupling (m_g − αρ_g − γ)² | None found | No prior found, but it is an empirical term with a weak ablation (decision 2026-12-10). Do not claim it as a principled contribution. |
| Calibration of CLIP deepfake detectors (ECE / Brier, in-domain and on 8 external sets) | GenD reports **no** calibration metric (AUROC, AP, EER, TPR@FPR only) — *Read*. Recent preprints report detector ECE: CDTS (arXiv 2606.29484; raw ECE of Xception / EfficientNet / CLIP on DFD), a continuously-evolving detector benchmark (arXiv 2607.13234), and speech-deepfake calibration (arXiv 2309.05384) — *Indexed*. | **The least-occupied area found.** Calibration is rarely reported for CLIP face-forgery detectors, and not by the closest method (GenD). Main contribution candidate, phrased as an empirical finding. |
| Prototype head vs linear head for calibration (general ML) | No controlled study found. One toy result: prototype softmax can be **badly** calibrated under shifted embeddings (Mochi, arXiv 2604.22031); VOLTA (arXiv 2604.08639) reports low ECE with a normalised prototype classifier — *Indexed* | No consensus to lean on. EXP-M32 (fixed prototype direction vs learned direction: ECE 10.30 vs 18.38, Δ −8.08 [−8.56, −6.87]) is a controlled within-study result worth reporting. |
| PEFT for CLIP-based forgery detection at ~0.1–0.2M parameters | **Effort** (Yan et al., ICML 2025, PMLR 267; arXiv 2411.15633): SVD orthogonal subspace, CLIP ViT-L/14, ≈ 0.19M trainable parameters — *Indexed*. Forensics Adapter (arXiv 2411.19715, CVPR 2025) — *Indexed* | **Important missing baselines.** Reviewers will ask why Effort (same backbone, similar budget) is not compared. |

---

## 2. What this means for the paper

1. **Positioning.** Arch4C is GenD's recipe (LN-tuned CLIP, hyperspherical losses) with the linear head replaced by a fixed
   class-mean (prototype) head and a training-only per-generator score-space term. The scientific content is the
   **evaluation**: a pre-registered, multi-seed comparison at matched ~100k-parameter budgets against LN + linear (GenD-style),
   LoRA, adapters and VPT-deep, with calibration as the primary lens.
2. **Defensible claims** (empirical, "we find", not "we are the first"):
   - At ~100k trainable parameters, a fixed prototype head on LN-tuned CLIP gives the best **in-domain** calibration among
     the GenD-style head, LoRA, adapters and VPT-deep (EXP-M33 C1), at parity on accuracy (C2).
   - The calibration gain comes from the **fixed** prototype direction, not from the per-generator terms (EXP-M32).
   - Externally, it is among the best-calibrated models but not uniquely so (EXP-M36 C3), and calibration across datasets
     is dominated by a class-prior/bias effect: it should be reported per dataset, not as a single mean.
   - Negative results: no unseen-generator gain (LOGO, EXP-M31), no cross-dataset AUC gain (EXP-M29), and the crop-defect
     test (EXP-M36 R).
3. **Do not claim:** a new backbone or tuning strategy (GenD); a new prototype-detector family (ResProto-FD, PUDD); a new
   real-centred margin (Single-Center Loss line); a new calibration loss (MDCA/DCA/MMCE family); per-generator scalars as a
   mechanism (our own ablations).
4. **Name of the baseline.** Call λ=∞ a "GenD-style LN + linear baseline (our re-implementation)". Differences from GenD that
   must be checked before saying "re-implementation": loss weights (GenD: α = 0.1 align, β = 0.5 uniform for CLIP, chosen on
   validation), optimiser/schedule (GenD: Adam, no weight decay, cosine cyclic LR, batch 128, bf16), augmentation (an
   earlier GenD version used slerp latent augmentation), and face cropping.
5. **Do not compare our numbers to GenD's published table** unless the protocol matches (crops, frames, dataset versions and
   splits). GenD evaluates 14 datasets, 6 of which overlap ours (UADFV, DFD, Celeb-DF v2, FakeAVCeleb, PolyGlotFake,
   FaceShifter); our in-house λ=∞ is the matched-protocol comparison.

---

## 3. Gaps that a reviewer is likely to raise

| Gap | Severity | Option |
|---|---|---|
| No Effort (ICML 2025) baseline at a similar budget | High | Train Effort with our protocol (GPU training, needs approval), or justify the omission and discuss it |
| No DFDC (GenD and most papers report it) | Medium | Data not on CDAC (limitation h); state it |
| Prototype-head prior art (ResProto-FD) not compared | Low–medium | Discuss as related work; different setting (memory of residual prototypes) |
| Loss selected with FF++ test NT; c23 only | Medium | Disclose (already in the limitations) |
| Calibration related work in deepfake detection is thin in this pass | Medium | Second pass: read CDTS (2606.29484) and other 2026 calibration preprints in full |

---

## 4. Reference list for the paper (status)

| Reference | Used for | Status |
|---|---|---|
| Yermakov, Čech, Matas, Fritz. *Deepfake Detection that Generalizes Across Benchmarks* (GenD). arXiv 2508.06248 (v3, 17 Nov 2025); code github.com/yermandy/GenD. Venue listed by search as WACV 2026 (not confirmed in the paper text) | Backbone recipe, λ=∞ baseline, PEFT comparison | Read (main text); supplementary S2 not verified; venue to confirm |
| Yermakov et al. *Unlocking the Hidden Potential of CLIP in Generalizable Deepfake Detection*. arXiv 2503.19683 | Earlier version of the LN-tuning recipe | Indexed |
| Jing, Zheng, Peng. *ResProto-FD: Visual-Language Residual Prototype Sets for Generalized Face Forgery Detection*. AAAI 2026, 40(7):5548–5556 | Prototype detectors | Indexed |
| *PUDD: Towards Robust Multi-modal Prototype-based Deepfake Detection*. arXiv 2406.15921 | Prototype detectors | Indexed |
| *Interpretable and Trustworthy Deepfake Detection via Dynamic Prototypes*. arXiv 2006.15473 | Prototype detectors | Indexed |
| Li et al. *Frequency-aware Discriminative Feature Learning Supervised by Single-Center Loss for Face Forgery Detection*. CVPR 2021 | Real-centred margin | Indexed |
| RCDN (arXiv 2601.12111); LRD-Net (arXiv 2604.10862); real-centric consistency learning (arXiv 2205.07201) | Real-centred variants | Indexed |
| Yan et al. *Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection* (Effort). ICML 2025, PMLR 267:70268–70288 | PEFT baseline at a similar budget | Indexed |
| *Forensics Adapter: Unleashing CLIP for Generalizable Face Forgery Detection*. arXiv 2411.19715 | CLIP adapter detector | Indexed |
| DFF-Adapter (AAAI-26) | Training-only head dropped at inference | Indexed (exact title to confirm) |
| Hebbalaguppe et al. *A Stitch in Time Saves Nine: A Train-Time Regularizing Loss for Improved Neural Network Calibration* (MDCA). CVPR 2022 | BGTC family | Indexed |
| Liang et al. DCA, arXiv 2009.04057; Kumar et al. MMCE, ICML 2018 | BGTC family | Indexed |
| Yu, Bates, Ma, Jordan. *Robust Calibration with Multi-domain Temperature Scaling*. arXiv 2206.02757 (NeurIPS 2022) | Per-domain temperatures | Indexed |
| Gong et al. *Confidence Calibration for Domain Generalization under Covariate Shift*. arXiv 2104.00742 | Per-domain post-hoc calibration | Indexed |
| CDTS (arXiv 2606.29484); continuously evolving detection benchmark (arXiv 2607.13234); speech-deepfake calibration (arXiv 2309.05384) | Calibration of deepfake detectors | Indexed |
| Radford et al. (CLIP, 2021); Cherti et al. (OpenCLIP); Rössler et al. (FaceForensics++, 2019); Li et al. (Celeb-DF, 2020); Wang & Isola (alignment/uniformity, 2020); Guo et al. (temperature scaling, 2017); Müller et al. (label smoothing, 2019); Hu et al. (LoRA, 2022); Houlsby et al. (adapters, 2019); Jia et al. (VPT, 2022); Snell et al. (Prototypical Networks, 2017); Mensink et al. (NCM, 2013) | Standard methods and datasets | Canonical — verify entries |
| DFD, UADFV, WildDeepfake, PolyGlotFake, FakeAVCeleb, OpenForensics, DF-40 dataset papers | Datasets | Not yet collected |

---

## 5. Next steps for the second pass (no experiment implied)

1. Read in full: GenD supplementary (Table S2: PEFT parameter counts and results), ResProto-FD, Single-Center Loss, MDCA,
   MD-TS, Effort, DFF-Adapter, and the 2026 detector-calibration preprints; move each from *Indexed* to *Read*.
2. Confirm GenD's venue and the citation of the alignment/uniformity losses (Wang & Isola 2020).
3. Collect BibTeX for every reference from the publisher or arXiv page; no reference is cited from memory alone.
4. Decide (user decision) whether an Effort baseline is needed (GPU training) or is discussed as a limitation.
