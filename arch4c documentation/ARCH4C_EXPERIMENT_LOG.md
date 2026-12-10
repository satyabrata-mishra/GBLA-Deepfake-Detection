# Arch4C — Experiment Log (post-lock)

Chronological record of every experiment run **after** the Arch4C + `PSC_BGTC` lock (M17/M18).
Historical results (M0–M27b) are summarised in `ARCH4C_EXPERIMENTAL_STATUS.md` and are not rewritten here.

**Rules.** Architecture and loss stay locked (`runs/paper_tables/locked_recipe.json`). Each entry records the
objective and hypotheses *before* execution; results are added only from the executed notebook's outputs.
Never edit a past entry's results — add a dated amendment instead.

---

## Feedback tracker (supervisor feedback received 2026-12-10)

Source: `Feedback_Satyabrata_Working.docx` (5 points). Decision (2026-12-10): **Arch4C stays locked**; feedback is
answered with analysis and evaluation only. PSC is kept as an empirical term and its weak ablation is disclosed.

| # | Feedback point | Status | Addressed by |
|---|---|---|---|
| 1 | Meta-learn (m_g, ρ_g) under LOGO / invariant-learning framing (IRM, V-REx, GroupDRO) | **Not pursued** — would change the locked method (future work) | — |
| 2a | Gradient analysis of ρ_g | In progress | EXP-M28 (H1, H2, analytic derivation + autograd check) |
| 2b | Derive PSC or drop it | Decided: keep, disclose. Current linear form m = αρ is not derivable from the equal-logit-margin condition (which gives m·e^(−ρ) = const). Ablation PSC_BGTC vs BGTC is within ~1 std (NT 89.42±0.19 vs 89.20±0.49). | Manuscript disclosure |
| 2c | Geometry study (w, per-generator scalars vs CLIP space) | In progress | EXP-M28 (geometry section) |
| 3 | Calibration as headline: ECE, Brier, FF++-chosen threshold, calibration under perturbation; compare vs post-hoc temperature scaling and label smoothing | In progress (TS baseline, ECE/Brier, val threshold, crop-level perturbations). Label-smoothing baseline needs training → pending | EXP-M28; LS baseline = later experiment |
| 4 | Feature → (m, ρ) map at test time | **Not pursued** — architecture change (future work) | — |
| 5 | Stronger evaluation: DFDC, LOGO primary, c23/c40, Pareto vs LoRA/adapters/VPT, seeds + CIs | Partly: bootstrap CIs in EXP-M28. DFDC / c40 data not on CDAC per repo; LOGO for Arch4C and PEFT Pareto need training → pending | EXP-M28 (CIs); later experiments |

---

## EXP-M28 — Calibration, threshold transfer and mechanism analysis of locked Arch4C

| Field | Value |
|---|---|
| Experiment ID | EXP-M28 |
| Notebooks | `M28a.ipynb` (GPU, inference only) → `M28b.ipynb` (CPU only) |
| Date prepared | 2026-12-10 |
| Architecture | Arch4C + `PSC_BGTC`, locked (M18 checkpoints). **No training, no weight change.** |
| Comparators | Arch1 GBLA λ=0.01 and full LN λ=∞ (M20/M4 checkpoints), seeds 0/1/2 |
| Datasets | FF++ c23 val + test (M0 crops), DFD, UADFV (new predictions in M28a); Celeb-DF full + official list, WildDeepfake, PolyGlotFake, FakeAVCeleb, OpenForensics, DF-40 (existing `runs/m22b…m27b/preds_*.csv`) |
| Execution environment | CDAC OnDemand (A100-SXM4-40GB expected; verified in the notebook's first cells) |
| Execution status | **Prepared, not executed** |

### Objective
Answer feedback points 2 and 3 (and the CI part of 5) for the locked model without retraining:
1. Measure calibration (ECE, adaptive ECE, Brier, NLL), not only AUC, on all 9 datasets.
2. Measure whether a decision threshold chosen on **FF++ val** transfers cross-dataset.
3. Compare raw Arch4C against post-hoc temperature scaling (TS) fitted on FF++ val, for every model.
4. Measure calibration under crop-level perturbations of FF++ test (JPEG quality, blur, down-scaling).
5. Explain the mechanism of the private log-temperatures ρ_g and the deployed shared ρ.
6. Quantify an implementation inconsistency found during onboarding (see below).
7. Add bootstrap 95% CIs and paired differences (Arch4C − baselines).

### Issue found in the code (verified by reading M18, to be quantified)
M18 replaces the EMA prototypes with exact training-set means (`exact_prototypes`) **after** the last checkpoint
save, then reports FF++/DFD/UADFV. `last.pt` therefore keeps the **EMA** prototypes, and every cross-dataset
notebook (M22b–M27b) evaluated Arch4C with EMA prototypes. M28a scores Arch4C both ways (`arch4c` = EMA, as
deployed in M22b–M27b; `arch4c_exact` = as reported in M18) so the gap is measured, not guessed.

### Analytic note (derived from the code, to be checked numerically in M28b)
With ℓ = (s − b)·e^(−ρ_g) and the CE term on logits [0, ℓ]:
- ∂L_CE/∂z = (σ(ℓ) − y)·e^(−ρ_g)·w → ρ_g is a per-generator gradient gain.
- ∂L_CE/∂ρ_g = −(σ(ℓ) − y)·ℓ → correct samples push ρ_g down (sharpen), misclassified samples push it up (soften).
- Deployed ρ is an EMA (0.99/step) of the active ρ_g; generators are trained in contiguous 225-step blocks, so
  0.99^225 ≈ 0.10 → ≈90% of the deployed ρ comes from the generator trained **last** in epoch 10.

### Hypotheses (stated before execution)
- **H1** Harder generators end with higher ρ_g (smaller gradient gain): ρ_NT is the largest of the four in every seed.
- **H2** The deployed ρ is close to ρ_g of the last-trained generator of epoch 10 (block order reproduced from the
  sampler's RNG).
- **H3** EMA vs exact prototypes changes Arch4C's FF++/DFD numbers measurably (|Δ NT video AUC| ≥ 0.3).
- **H4** (calibration, no direction assumed) Arch4C's raw calibration differs from the baselines'.

### Pre-registered decision criteria
- **Calibration as headline** only if, on the 8 external datasets, Arch4C (raw) has the lowest mean ECE **and**
  mean Brier of the three raw models, **and** is not worse than the TS-calibrated baselines, **and** its paired
  bootstrap 95% CI for ECE(Arch4C) − ECE(Arch1) is below 0 on ≥ 5 of 8 datasets. Otherwise calibration is
  reported as an analysis, not a contribution.
- **Threshold transfer** reported as balanced accuracy at the FF++-val threshold; no claim of superiority unless
  the paired CI excludes 0 on ≥ 5 of 8 datasets.
- H1/H2 are descriptive (4 generators × 3 seeds); they support a mechanism paragraph, not a statistical claim.

### Expected outcome
Prior evidence (M22b–M26B) shows Arch4C with high precision / low recall at 0.5, so the most likely result is that
raw Arch4C is **not** better calibrated than the baselines and that TS closes most gaps. This experiment decides
whether the calibration framing is viable before any training is spent on a label-smoothing baseline.

### Protocol details
- Video-level score = mean frame probability (FF++ unit = generator + video_id; OpenForensics = image; DF-40 = sample).
- External set for summaries: DFD, UADFV, Celeb-DF (official 518-video list), WildDeepfake, PolyGlotFake,
  FakeAVCeleb, OpenForensics, DF-40. Celeb-DF full set reported as supplementary.
- FF++ val = official val split, all 32 frames, original + DF/F2F/FS/NT (training distribution) for threshold and
  TS fitting; FaceShifter val predicted but not used for fitting.
- ECE: 15 equal-width bins on P(fake); adaptive ECE: 15 equal-mass bins. Both depend on class prevalence, which is
  reported per dataset.
- TS: one scalar T per checkpoint, fitted by frame-level NLL on FF++ val.
- Bootstrap: resample evaluation units (videos/images) with replacement, B = 1000; each family metric = mean over
  its 3 seeds on the same resample; paired differences use the same resample.
- Perturbations are applied to the 224 px crops (not video re-encoding), so they are **not** a substitute for FF++ c40.

### Files
- Inputs (cluster): `runs/m18`, `runs/m17/PSC_BGTC`, `runs/m20`, `runs/m4`, `runs/m22b`–`m27b`, `index/*.csv`, `faces*/`.
- Outputs (cluster): `runs/m28a/`, `runs/m28b/`, `runs/paper_tables/calibration_*.csv`.

### Results
_Pending execution on CDAC. Add results here only from the executed `M28a.ipynb` / `M28b.ipynb` outputs._

### Conclusions
_Pending._
