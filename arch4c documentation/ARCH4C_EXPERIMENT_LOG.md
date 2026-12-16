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
| 2a | Gradient analysis of ρ_g | **Done (EXP-M28 R7)**: gradients verified; H1 holds, H2 fails; ρ_g spread ≤ 0.09, negligible at deployment | EXP-M28 |
| 2b | Derive PSC or drop it | Decided: keep, disclose. Current linear form m = αρ is not derivable from the equal-logit-margin condition (which gives m·e^(−ρ) = const). Ablation PSC_BGTC vs BGTC is within ~1 std (NT 89.42±0.19 vs 89.20±0.49). | Manuscript disclosure |
| 2c | Geometry study (w, per-generator scalars vs CLIP space) | **Done (EXP-M28 R8)** | EXP-M28 |
| 2d | Component attribution of the in-domain gain (prototype head, per-generator private scalars); follows from points 2b/2c | **Done (EXP-M32)**: neither component is shown to be necessary for NT AUC (both CIs contain 0). The fixed prototype direction is what gives the calibration: removing it raises FF++ test ECE 10.30 → 18.38 [Δ −8.08, CI −8.56 to −6.87]. Exploratory: Arch4C − λ=∞ on NT is +1.91 [−0.39, 4.11] under the video bootstrap | EXP-M32 |
| 3 | Calibration as headline: ECE, Brier, FF++-chosen threshold, calibration under perturbation; compare vs post-hoc temperature scaling and label smoothing | **Analysed (EXP-M28 → M28c)**: on the reported exact head Arch4C has the lowest mean external ECE/Brier/NLL and best in-domain ECE, but pre-registered headline rule fails (4/8). Reported as qualified analysis. **Label smoothing done (EXP-M30)**: Arch4C raw beats raw LS (ε 0.1/0.2) and on FF++ test; pre-registered claim fails narrowly (LS 0.2 + video TS: external ECE 14.20 vs 14.42) → report as comparable to LS + post-hoc TS | EXP-M28, EXP-M28c, EXP-M30 |
| 4 | Feature → (m, ρ) map at test time | **Not pursued** — architecture change (future work) | — |
| 5 | Stronger evaluation: DFDC, LOGO primary, c23/c40, Pareto vs LoRA/adapters/VPT, seeds + CIs | Partly: bootstrap CIs in EXP-M28. DFDC / c40 data not on CDAC per repo; **LOGO done (EXP-M31)**: Arch4C has parity with the baselines on unseen generators (Δ −0.10 [−1.24, 1.02] vs λ=∞, −0.65 [−1.73, 0.50] vs Arch1), so the pre-registered claim is not supported. The seen-generator advantage holds on all 5 training sets (+0.9 to +1.1, CIs exclude 0). PEFT Pareto **done (EXP-M33)**: at ~100k parameters Arch4C is better calibrated than LoRA, adapters and VPT-deep (C1 supported; ECE Δ −1.69 to −6.34, all CIs below 0) and at parity on seen-generator AUC (C2 not supported; LoRA −0.61 [−1.34, 0.11]) | EXP-M28 (CIs), EXP-M31, EXP-M33 |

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
| Execution status | **Executed** on CDAC 2026-12-10 (A100-SXM4-40GB, torch 2.6.0+cu124, open_clip 3.3.0); M28a 12/12 cells, M28b 22/22 cells, 0 errors |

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
All numbers below are copied from the executed notebook outputs. Format: mean ± std over seeds 0/1/2 unless stated.
Metrics ×100 except NLL. In M28b, "FF++ test" means all 6 categories (FaceShifter included), so its AUC (95.65) is not the
"seen" AUC (96.69, M28a 5.1).

**R1. Reproduction (M28a 5.1).** `arch4c_exact`, `arch1` and `laminf` reproduce `per_seed_all.csv` on every FF++/DFD/UADFV
column for all 9 checkpoints. Max |diff| = 0.005 AUC points.

**R2. Prototype variant: EMA vs exact (M28a 3.2, 5.2; M28b 9.3). H3 holds.**
- cos(w_EMA, w_exact) = 0.838 / 0.785 / 0.789 (seeds 0/1/2). |m̄_EMA − m̄_exact| ≈ 0.75–0.78.
- Video AUC, EMA − exact (mean over seeds):

  | seen | DF | F2F | FS | NT | FSh | DFD | UADFV |
  |---|---|---|---|---|---|---|---|
  | −0.15 | +0.01 | +0.10 | −0.07 | **−0.64** | **−0.52** | −0.18 | +0.33 |

- FF++ val video ECE (raw): EMA 10.7 / 15.3 / 13.8, exact 6.3 / 7.9 / 7.0.
- Consequence: M18's FF++/DFD/UADFV numbers (exact) and the M22b–M27b external numbers (EMA) come from two different
  heads. The external datasets were **not** re-scored with exact prototypes in this experiment.

**R3. Temperatures fitted on FF++ val (frame NLL, M28b 4.1).**

| | s0 | s1 | s2 |
|---|---|---|---|
| Arch4C (EMA) | 0.99 | 1.10 | 1.03 |
| Arch4C exact | 0.96 | 0.85 | 0.88 |
| Arch1 | 1.51 | 1.76 | 1.79 |
| λ=∞ | 1.24 | 1.31 | 1.35 |

At frame level in-domain, Arch4C's learned temperature already lands near T = 1, while both baselines are
over-confident. At video level, however, TS increased ECE for Arch1 and λ=∞ on most datasets (see R4).

**R4. Calibration on the 8 external datasets (M28b 5.3). H4 holds, but not in Arch4C's favour.**

| | AUC | ECE | ACE | Brier | NLL | bal-acc@0.5 | bal-acc@val | TPR@val | TNR@val |
|---|---|---|---|---|---|---|---|---|---|
| Arch4C raw | 91.67±0.31 | 18.28±1.63 | 18.30±1.67 | 13.63±1.06 | 0.43 | 84.37±0.54 | **84.68±0.94** | 76.38±3.58 | **92.99±1.72** |
| Arch1 raw | 92.17±0.21 | 16.64±2.36 | 16.36±2.40 | 13.50±1.59 | 0.43 | 84.26±0.26 | 83.81±1.42 | 85.21±2.63 | 82.42±5.43 |
| λ=∞ raw | 91.78±0.82 | **14.80±0.81** | **14.52±0.63** | **12.31±0.59** | **0.39** | 83.70±1.50 | 83.43±2.46 | 83.69±3.76 | 83.18±8.21 |
| Arch4C TS | 91.66±0.33 | 18.46±1.86 | 18.43±1.87 | 13.66±1.10 | 0.43 | 84.38 | 84.70 | | |
| Arch1 TS | 92.08±0.29 | 19.24±2.53 | 19.03±2.58 | 13.85±1.46 | 0.44 | 84.29 | 83.92 | | |
| λ=∞ TS | 91.78±0.82 | 16.14±0.88 | 15.92±0.85 | 12.60±0.60 | 0.40 | 83.66 | 83.38 | | |

- Per-dataset raw ECE for Arch4C / Arch1 / λ=∞: DFD 21.7 / 16.1 / 10.7, UADFV 16.2 / 11.1 / 13.2, Celeb-DF-518 15.3 / 10.9 / 10.2,
  WildDeepfake 13.8 / 12.4 / 15.9, PolyGlotFake 38.6 / 41.6 / 36.4, FakeAVCeleb 24.3 / 22.5 / 19.5,
  OpenForensics 10.8 / 10.5 / 9.0, DF-40 5.6 / 8.1 / 3.6.
- Reliability diagrams (M28b 7.1): for every model on every video dataset, the curves lie **above** the diagonal, so
  P(fake) is under-predicted. Arch4C is furthest above the diagonal on DFD, Celeb-DF and WildDeepfake. This is a
  shift/offset error, which a single temperature (scaling around logit 0) cannot correct.

**R5. Paired bootstrap, Arch4C − Arch1, B = 1000 (M28b 6.1).** 95% CIs that exclude 0:
- ECE lower (better) on DF-40 (−2.55) and PolyGlotFake (−3.05). ECE higher (worse) on Celeb-DF-518 (+4.41), DFD (+5.61),
  FakeAVCeleb (+1.82) and UADFV (+5.11).
- bal-acc@val higher on Celeb-DF-518 (+4.14) and UADFV (+3.40). Lower on FakeAVCeleb (−1.06), OpenForensics (−3.50) and
  PolyGlotFake (−0.71).
- AUC higher on PolyGlotFake (+1.38), lower on OpenForensics (−3.58).
- Against λ=∞, Arch4C's ECE is significantly worse on 7 of 9 sets (FF++ test included). Its bal-acc@val is
  significantly better on Celeb-DF-518, DF-40, DFD, PolyGlotFake and UADFV, and worse on OpenForensics.

**R6. Crop-level perturbations of FF++ test (M28b 7.2; no CIs computed).** AUC for Arch4C / Arch1 / λ=∞:

| | clean | jpeg90 | jpeg70 | jpeg50 | jpeg30 | blur1.5 | down0.5 |
|---|---|---|---|---|---|---|---|
| AUC | 95.65 / 95.27 / 95.19 | 95.67 / 95.01 / 94.85 | 94.88 / 94.01 / 93.78 | 93.47 / 92.86 / 93.08 | 91.02 / 90.40 / 90.66 | 86.52 / 86.59 / 86.43 | 91.49 / 91.45 / 91.50 |
| bal-acc@val | 88.19 / 88.90 / 87.86 | 90.50 / 89.29 / 87.90 | 88.38 / 87.93 / 86.79 | 86.86 / 85.57 / 86.05 | 83.60 / 81.86 / 82.00 | 78.64 / 79.19 / 79.02 | 83.00 / 83.38 / 81.95 |

Arch4C is slightly ahead under JPEG at every quality level, by 0.4–0.9 AUC points over Arch1. It is tied under blur and down-scaling.

**R7. Mechanism (M28b 8.1–8.4).**
- Autograd confirms both analytic gradients exactly (float64).
- **H1 holds.** ρ_NT is the largest ρ_g in all 3 seeds. But the spread of ρ_g is only 0.047 / 0.090 / 0.061, so the
  gains e^(−ρ_g) are 7.55–8.36 and differ by at most ~10%.
- **H2 fails.** The deployed ρ is closer to the last block's ρ_g than to the mean ρ_g in seeds 0 and 1 (|Δ| 0.004 and 0.005),
  but not in seed 2 (0.0037 vs 0.0029). Because the ρ_g values are almost equal, H2 cannot be told apart.
- Swapping the deployed ρ for any single ρ_g, the mean ρ_g, or TS changes Arch4C's ECE by ≤ 1.2 points and
  bal-acc@0.5 by ≤ 0.04 (FF++ test, DFD, UADFV).
- Margins m_g drift from about 0.11–0.16 at epoch 1 to between −0.09 and 0.08 at epoch 10. m_NT stays the largest (≈0.072–0.078).
- Spearman(ρ_g, difficulty), with 4 points per seed: 0.4 / 0.2 / 0.2 against FF++ val AUC and the same against M5 LOGO AUC.

**R8. Geometry on FF++ val (M28b 9.1).**
- In frozen CLIP, the NT forgery direction is nearly orthogonal to DF and FS (cos −0.03, −0.09). The 4-generator mean
  direction has cos 0.37 with NT and 0.56 with FSh.
- After LayerNorm tuning, the shared direction has cos 0.96–0.97 with NT and 0.88–0.94 with FSh, in all three models.
- Cosine of the decision direction with the per-generator directions:

  | | DF | F2F | FS | NT | FSh |
  |---|---|---|---|---|---|
  | Arch4C w_EMA | 0.89–0.92 | 0.89–0.93 | 0.89–0.92 | 0.81–0.85 | 0.78–0.82 |
  | Arch4C w_exact | 0.89–0.93 | 0.88–0.92 | 0.89–0.92 | 0.87–0.91 | 0.85–0.90 |
  | Arch1 head | 0.82 | 0.82–0.83 | 0.80–0.82 | 0.76–0.78 | 0.73–0.78 |
  | λ=∞ head | 0.78 | 0.79–0.80 | 0.78–0.79 | 0.73–0.75 | 0.72–0.74 |

  Caveat: w is by construction a difference of class means, so it is naturally closer to mean-difference directions
  than a linear head trained by CE.

**R9. Pre-registered criteria (M28b 10.1).** C1a FAIL, C1b FAIL, C1c FAIL, C1d FAIL (2 of 8), C2 FAIL (2 of 8).
**Decision: calibration is not a headline contribution, and no threshold-transfer superiority is claimed.**

### Conclusions
1. **Feedback point 3 is answered negatively.** Raw Arch4C is not the best-calibrated model; λ=∞ is best on mean
   external ECE, Brier and NLL. Every model under-predicts P(fake) under domain shift, and this offset is not fixed by
   temperature scaling. Report this as an analysis result: "PEFT CLIP detectors are mis-calibrated cross-dataset,
   dominated by under-prediction of unseen fakes".
2. **Arch4C's distinctive operating point** at the FF++-val threshold is high specificity (TNR 93.0 vs 82–83) at lower
   recall (TPR 76.4 vs 84–85), with the highest mean bal-acc@val (84.68). This is descriptive only, because it was not
   pre-registered as a claim.
3. **Feedback point 2 (mechanism).** The analytic gradients are correct, and ρ_g orders NT as hardest (H1). But the
   private temperatures are nearly equal, and changing the deployment temperature has a negligible effect. So ρ_g acts
   as a training-time gradient gain, not as a deploy-time calibration device. The geometry result (LN tuning aligns
   generator directions that are close to orthogonal in frozen CLIP; the prototype direction aligns better with NT/FSh)
   is the stronger mechanistic story, subject to the caveat in R8.
4. **Prototype-variant inconsistency confirmed (H3).** Reported in-domain and external Arch4C numbers use different
   heads, and EMA is worse on NT (−0.64) and FSh (−0.52). This must be resolved before the paper tables are final.
5. **Method caveat for the TS baseline.** TS was fitted at frame level but evaluated on video-mean probabilities, and it
   worsened video-level ECE for the baselines. A video-level (and intercept-including, i.e. Platt) post-hoc baseline
   is needed before claiming anything about post-hoc calibration. Such a baseline is a post-hoc sensitivity analysis,
   not a change to the pre-registered result above.

---

## EXP-M29 — Re-score the external datasets with exact Arch4C prototypes

| Field | Value |
|---|---|
| Experiment ID | EXP-M29 |
| Notebook | `M29.ipynb` (GPU, inference only; the CPU analysis runs in the same notebook) |
| Date prepared | 2026-12-11 |
| Architecture | Arch4C + `PSC_BGTC`, locked (M18 checkpoints, seeds 0/1/2). **No training, no weight change.** |
| Prototypes | Exact training-set prototypes saved by M28a (`runs/m28a/prototypes/exact_arch4c_s{k}.pt`) |
| Comparators | Arch1 and λ=∞: existing predictions in `runs/m22b`–`m27b`, `runs/m28a` (not re-run) |
| Execution status | **Executed** on CDAC (A100-SXM4-40GB, torch 2.6.0+cu124, open_clip 3.3.0); 10/10 cells, 0 errors; inference 119.5 min for 1,419,319 crops × 3 seeds |

### Decision (recorded before execution)
On 2026-12-11 the user approved **exact prototypes as the reported Arch4C head for every dataset**. This was decided
before any external dataset had been scored with exact prototypes. The reasons are protocol consistency (M18 defines
evaluation with exact prototypes, and the M22b–M27b runs used EMA only because M18 never re-saved the checkpoint after
the swap), determinism, and use of training data only. **The M29 results are reported whatever their direction.**
The M22b–M27b EMA results stay in place as historical records, and the EMA − exact gap is disclosed.

### Objective
1. Score the same evaluation units as M22b–M27b with both heads in one pass. The EMA head checks reproduction; the
   exact head gives the numbers to report.
2. Produce the corrected external table for Arch4C (8 external datasets plus the full Celeb-DF set as supplementary),
   with Arch1 and λ=∞ unchanged.
3. Save the raw score `s` so the M28b calibration analysis can be re-run on the exact head without the GPU.

### Acceptance check (pre-registered)
- EMA reproduction: |video AUC (M29 EMA) − video AUC (M22b–M27b file)| ≤ 0.1 for every dataset × seed. If it fails,
  the exact-head results are not used until the cause is found.

### Hypotheses
None directional. In-domain, EMA − exact was NT −0.64, FSh −0.52, DFD −0.18 and UADFV +0.33 (EXP-M28 R2), so the
external sign is not predictable.

### Protocol
- Evaluation rows are taken from the existing `preds_arch4c_s0.csv` of each dataset (same crops, same labels, same units).
- Celeb-DF official subset: the video ids and labels in `runs/m22c/preds_official_arch4c_s0.csv`.
- Video score = mean frame P(fake). OpenForensics unit = image; DF-40 unit = sample.
- Paired bootstrap (B = 1000) of video AUC for Arch4C-exact − Arch1 and − λ=∞, where each family = mean over 3 seeds.

### Files
- Outputs (cluster): `runs/m29/<dataset>/preds_arch4c_s{k}.csv` (EMA re-run), `preds_arch4c_exact_s{k}.csv`,
  `runs/m29/summary.json`, `runs/paper_tables/arch4c_exact_external*.csv`.

### Results
All numbers below are copied from the executed `M29.ipynb`. Video AUC is given as mean ± std over seeds 0/1/2.

**R1. Acceptance check passed.** The M29 EMA head reproduces every M22b–M27b and M22c file: frame-level probabilities
are identical (max |Δ| = 0.0) and max |Δ video AUC| = 4.9e-6 across 7 sets × 3 seeds. The exact-head results are therefore usable.

**R2. Corrected external table (video AUC).** Arch4C uses exact prototypes everywhere; DFD/UADFV come from M28a.

| Dataset | Arch4C exact (reported) | Arch4C EMA (historical) | Arch1 | λ=∞ |
|---|---|---|---|---|
| DFD | 96.65±0.10 | 96.46±0.08 | 96.48±0.20 | 96.36±0.32 |
| UADFV | 99.26±0.33 | 99.60±0.19 | 99.54±0.18 | 99.43±0.05 |
| Celeb-DF (official 518) | 90.58±1.42 | 91.26±1.35 | 92.34±0.60 | 92.62±0.78 |
| WildDeepfake | 93.62±0.80 | 93.34±1.14 | 93.89±0.70 | 92.90±1.52 |
| PolyGlotFake | 90.15±0.43 | 89.40±0.57 | 88.02±1.23 | 87.74±1.77 |
| FakeAVCeleb | 95.30±0.34 | 95.84±0.03 | 96.05±0.05 | 95.97±0.25 |
| OpenForensics (image) | 76.16±1.53 | 75.38±1.63 | 78.96±1.48 | 76.84±1.71 |
| DF-40 (9 gens) | 92.33±0.40 | 92.09±0.52 | 92.11±0.32 | 92.34±0.92 |
| **Mean of 8 external** | **91.76±0.25** | 91.67±0.31 | **92.17±0.21** | 91.78±0.82 |
| Celeb-DF (full 6533, suppl.) | 92.82±0.93 | 93.27±0.82 | 93.94±0.63 | 94.27±0.58 |

**R3. EMA − exact gap (disclosure).** The sign is mixed. EMA is better on Celeb-DF-518 (+0.68), FakeAVCeleb (+0.54),
Celeb-DF full (+0.46) and UADFV (+0.33). Exact is better on OpenForensics (−0.78), PolyGlotFake (−0.75), WildDeepfake (−0.28),
DF-40 (−0.24) and DFD (−0.18). The mean of the 8 external datasets moves by only +0.08 (exact 91.76 vs EMA 91.67).

**R4. Balanced accuracy at 0.5 (no CIs).** Mean of 8 external: Arch4C exact 84.88±0.56, EMA 84.37±0.54, Arch1 84.26±0.26,
λ=∞ 83.70±1.50. The exact head moves the operating point: PolyGlotFake 78.21 → 82.77, WildDeepfake 83.96 → 86.67,
UADFV 98.30 → 93.88, Celeb-DF-518 81.89 → 79.31.

**R5. Paired bootstrap of video AUC (B = 1000, Arch4C exact − baseline, 95% CI).**

| Dataset | − Arch1 | − λ=∞ |
|---|---|---|
| PolyGlotFake | **+2.13 [+1.61, +2.64]** | **+2.41 [+1.83, +3.02]** |
| DFD | +0.16 [−0.13, +0.45] | +0.29 [−0.10, +0.71] |
| DF-40 | +0.22 [−0.11, +0.54] | −0.01 [−0.36, +0.34] |
| WildDeepfake | −0.27 [−2.20, +1.71] | +0.72 [−0.95, +2.56] |
| UADFV | −0.28 [−1.29, +0.27] | −0.17 [−1.29, +0.67] |
| FakeAVCeleb | **−0.75 [−0.98, −0.52]** | **−0.67 [−0.91, −0.41]** |
| Celeb-DF (official 518) | **−1.76 [−3.03, −0.56]** | **−2.05 [−3.53, −0.65]** |
| OpenForensics | **−2.80 [−3.01, −2.58]** | **−0.68 [−0.94, −0.45]** |
| Celeb-DF full (suppl.) | **−1.13 [−1.53, −0.72]** | **−1.45 [−1.94, −0.99]** |

Of the 8 external datasets, Arch4C exact is significantly better on 1, tied on 4 and significantly worse on 3, against both baselines.

### Conclusions
1. The prototype inconsistency is resolved. Every Arch4C number is now from one head (exact). The EMA numbers stay as
   historical records, and the gap table (R3) is disclosed.
2. Correcting the head does **not** change the cross-dataset picture. Arch4C is on par with λ=∞ on the external mean
   (91.76 vs 91.78) and 0.42 below Arch1. It is significantly better only on PolyGlotFake and significantly worse on
   Celeb-DF, FakeAVCeleb and OpenForensics.
3. The paper's claim must rest on the in-domain hard-generator result (FF++ NT 89.42±0.19 vs 86.45±1.24 / 87.51±0.37,
   M18/M20), the parameter budget, and the mechanism/geometry analysis (EXP-M28). It must not claim better cross-dataset
   generalisation.
4. The EXP-M28 calibration and threshold analysis used the EMA head for the 6 externals scored in M29. It has to be
   re-run on the exact head so the calibration tables match the reported head. That can be done on CPU from the files M29 saved.

---

## EXP-M28c — Calibration analysis on the reported (exact) Arch4C head + video-level post-hoc sensitivity

| Field | Value |
|---|---|
| Experiment ID | EXP-M28c (re-analysis of EXP-M28; no new predictions) |
| Notebook | `M28c.ipynb` (CPU only) |
| Date prepared | 2026-12-11 |
| Inputs | `runs/m28a/` (FF++ val/test, perturbations, DFD, UADFV), `runs/m29/` (Arch4C exact + EMA on the 6 other externals), `runs/m22b`–`m27b`, `runs/m22c` (Arch1, λ=∞) |
| Execution status | **Executed** on CDAC (CPU; numpy 2.2.6, pandas 2.3.3); 19/19 code cells, 0 errors |

### Why
EXP-M28 measured calibration with the EMA head on 6 of the 8 external datasets. Since EXP-M29, the reported Arch4C head
is the exact head everywhere, so the calibration and threshold tables must be recomputed on it. EXP-M28 conclusion 5 also
noted that TS was fitted on frames but evaluated on video means, which handicaps the post-hoc baseline.

### What changes relative to M28b
1. "Arch4C" = exact head (`arch4c_exact_s{k}`) on all datasets; the EMA head is kept as the reference row "Arch4C-EMA".
2. The EXP-M28 pre-registered criteria (C1a–C1d, C2) are re-applied unchanged to the reported head.
3. **Sensitivity analysis (post-hoc, not pre-registered as a claim):** two video-level calibrators fitted on FF++ val
   (original + DF/F2F/FS/NT videos) by NLL on x = logit(video-mean P(fake)):
   - video TS: σ(x / T);
   - Platt: σ(a·x + c).
   They are applied to every model, and ECE, Brier and balanced accuracy at 0.5 are reported. Caveat: c absorbs the FF++ val
   fake prevalence (0.80), which does not transfer to the externals' prevalence.

### Decision rule (stated before execution)
- If the criteria still fail on the exact head, calibration stays an analysis (no change to the EXP-M28 decision).
- The sensitivity results are reported whatever their direction. They cannot by themselves turn calibration into a
  headline claim, because they were defined after EXP-M28 had been seen.

### Results
All numbers below are copied from the executed `M28c.ipynb`. Format: mean ± std over seeds; metrics ×100 except NLL.
"Arch4C" = exact head; "Arch4C-EMA" is the reference row and reproduces M28b exactly.

**R1. Frame-level temperatures on FF++ val.** Arch4C exact: T = 0.96 / 0.85 / 0.88. Arch1: 1.51–1.79. λ=∞: 1.24–1.35.
Video-level ECE on FF++ val, raw: exact 6.3 / 7.9 / 7.0, EMA 10.7 / 15.3 / 13.8, Arch1 11.8 / 17.0 / 16.5, λ=∞ 8.9 / 12.2 / 13.3.

**R2. In-domain, FF++ test (all 6 categories).**

| | AUC | ECE | Brier | bal-acc@0.5 |
|---|---|---|---|---|
| Arch4C | 95.88±0.19 | **10.30±1.54** | **7.82±0.67** | **90.76±1.28** |
| Arch1 | 95.27±0.22 | 20.05±3.78 | 13.56±2.72 | 87.69±1.76 |
| λ=∞ | 95.19±0.45 | 17.10±2.64 | 11.50±1.63 | 87.76±0.60 |

Paired bootstrap ECE: Arch4C − Arch1 = −9.75 [−10.53, −8.09]; Arch4C − λ=∞ = −6.80 [−7.50, −5.18].

**R3. Mean of the 8 external datasets.**

| | AUC | ECE | ACE | Brier | NLL | bal-acc@0.5 | bal-acc@val | TPR@val | TNR@val |
|---|---|---|---|---|---|---|---|---|---|
| Arch4C raw | 91.76±0.25 | **14.42±0.33** | **14.28±0.39** | **11.68±0.38** | **0.37±0.01** | **84.88±0.56** | 83.88±0.05 | 73.54 | 94.22 |
| Arch1 raw | 92.17±0.21 | 16.64±2.36 | 16.36±2.40 | 13.50±1.59 | 0.43±0.05 | 84.26±0.26 | 83.81±1.42 | 85.21 | 82.42 |
| λ=∞ raw | 91.78±0.82 | 14.80±0.81 | 14.52±0.63 | 12.31±0.59 | 0.39±0.02 | 83.70±1.50 | 83.43±2.46 | 83.69 | 83.18 |
| Arch4C-EMA raw | 91.67±0.31 | 18.28±1.63 | 18.30±1.67 | 13.63±1.06 | 0.43±0.03 | 84.37±0.54 | 84.68±0.94 | 76.38 | 92.99 |

Raw ECE per dataset, Arch4C / Arch1 / λ=∞: DFD 13.0 / 16.1 / 10.7; UADFV 20.4 / 11.1 / 13.2; Celeb-DF-518 9.6 / 10.9 / 10.2;
WildDeepfake 18.6 / 12.4 / 15.9; PolyGlotFake 24.8 / 41.6 / 36.4; FakeAVCeleb 18.1 / 22.5 / 19.5; OpenForensics 3.9 / 10.5 / 9.0;
DF-40 7.0 / 8.1 / 3.6.

**R4. Paired bootstrap of ECE on the 8 external datasets (B = 1000).**
- Arch4C − Arch1: lower on DFD (−3.06), FakeAVCeleb (−4.40), OpenForensics (−6.59) and PolyGlotFake (−16.82); higher on
  UADFV (+9.29) and WildDeepfake (+6.19); n.s. on Celeb-DF-518 and DF-40.
- Arch4C − λ=∞: lower on FakeAVCeleb (−1.47), OpenForensics (−5.06) and PolyGlotFake (−11.57); higher on DF-40 (+3.45), DFD (+2.27),
  UADFV (+7.19) and WildDeepfake (+2.73); n.s. on Celeb-DF-518.
- bal-acc@val, Arch4C − Arch1: significantly lower on FakeAVCeleb (−3.00), OpenForensics (−4.03) and PolyGlotFake (−0.73); none higher.

**R5. Pre-registered criteria (EXP-M28 definitions, unchanged).** C1a **PASS**, C1b **PASS**, C1c **PASS**,
C1d **FAIL** (4 of 8; ≥ 5 required), C2 **FAIL** (0 of 8). **Decision under the pre-registered rule: calibration is not a
headline contribution**, and no threshold-transfer superiority is claimed.

**R6. Perturbations (FF++ test, crop-level, raw ECE).** Arch4C / Arch1 / λ=∞: clean 10.3 / 20.1 / 17.1; jpeg90 9.8 / 20.2 / 17.0;
jpeg70 11.8 / 18.1 / 16.2; jpeg50 13.6 / 18.4 / 16.8; jpeg30 16.8 / 20.3 / 25.1; blur1.5 12.2 / 28.5 / 24.4; down0.5 12.1 / 27.6 / 24.7.
Arch4C AUC is ≥ both baselines in every condition (e.g. jpeg30 91.29 vs 90.40 / 90.66). No CIs were computed.

**R7. Video-level post-hoc sensitivity (mean of 8 external datasets).**

| ECE / Brier / bal-acc@0.5 | raw | frame TS | video TS | Platt |
|---|---|---|---|---|
| Arch4C | 14.42 / 11.68 / 84.88 | 13.89 / 11.53 / 84.89 | **11.85 / 11.17** / 84.88 | 12.33 / 11.44 / 81.21 |
| Arch1 | 16.64 / 13.50 / 84.26 | 19.24 / 13.85 / 84.29 | 17.51 / 13.46 / 84.26 | 16.83 / 14.58 / 71.11 |
| λ=∞ | 14.80 / 12.31 / 83.70 | 16.14 / 12.60 / 83.66 | 14.71 / 12.28 / 83.70 | 15.95 / 13.89 / 72.13 |

- Raw Arch4C (14.42 / 11.68) is better than every post-hoc-calibrated baseline on mean ECE and Brier. The best is λ=∞ with
  video TS (14.71 / 12.28).
- Platt fits intercepts c = 1.15–2.50 for the baselines, which learn the 80% FF++ val fake prevalence, and this lowers external
  bal-acc@0.5 to 71–72. Arch4C's fitted intercept is smaller (c = 0.36–0.82). Platt is therefore not a sensible baseline on these sets.

### Conclusions
1. **With the reported (exact) head, the calibration picture reverses from EXP-M28.** Arch4C has the lowest mean external ECE,
   ACE, Brier and NLL, with the smallest seed variance (ECE std 0.33 vs 2.36 / 0.81). It stays ahead of every post-hoc
   calibrated baseline. In-domain, its ECE is half that of the baselines (10.3 vs 20.1 / 17.1, CI excludes 0) and stays lowest
   under all 6 perturbations. The EXP-M28 negative result came from the EMA head, which the paper no longer reports.
2. **The pre-registered headline rule still fails by one dataset (C1d: 4 of 8).** Arch4C is worse calibrated than both baselines on
   UADFV and WildDeepfake, which are the two smallest sets (98 and 174 videos). Under the rule written before EXP-M28, calibration
   stays an analysis result, not a headline contribution. It can be reported as a qualified empirical finding: "lowest mean
   external ECE/Brier/NLL and best in-domain calibration without post-hoc fitting; significant per-dataset advantage on 4 of 8 vs Arch1".
3. **Order-of-events disclosure for the paper.** The choice of exact prototypes (EXP-M29) was fixed on protocol grounds before any
   external calibration with exact prototypes was computed. The in-domain FF++ val ECE advantage of exact prototypes (EXP-M28 R2)
   was already known at that time.
4. Arch4C still does not transfer its FF++-val threshold better (C2 0 of 8). Its operating point stays high-specificity
   (TNR 94.2, TPR 73.5).
5. Feedback point 3 also asked for a comparison with label smoothing. That baseline needs training and has not been run.

---

## EXP-M30 — Label-smoothing baseline (feedback point 3)

| Field | Value |
|---|---|
| Experiment ID | EXP-M30 (training of a **baseline** only; Arch4C unchanged) |
| Notebooks | `M30a.ipynb` (GPU: train + FF++ val/test, DFD, UADFV predictions), `M30b.ipynb` (GPU: 6 other external datasets), `M30c.ipynb` (CPU: calibration analysis, M28c protocol) |
| Date pre-registered | 2026-12-11 (approved by the user before any notebook was built) |
| Execution status | M30a **executed** (CDAC, 2026-12-12; 6/6 runs, 0 errors); M30b **executed** (0 errors, 233 min); M30c **executed** (CPU, 0 errors) |

### Objective
Answer feedback point 3 ("compare against label smoothing"): is Arch4C's calibration advantage more than what a standard
label-smoothing regulariser gives the same backbone?

### Design (fixed before execution)
- Model: λ=∞ baseline (full LN + linear head, P = 104,450), M20 recipe and code unchanged (CE + 0.1·align + 0.5·uniform, custom
  Adam, cosine LR 3e-4→1e-5 with 1 warm-up epoch, 10 epochs, batch 128, generator round-robin, same augmentation).
  The only change: `F.cross_entropy(..., label_smoothing=ε)`.
- ε ∈ {0.1, 0.2}; both reported. ε = 0.2 gives two-class targets 0.1 / 0.9, the BGTC targets of Arch4C; ε = 0.1 is the common default.
- Seeds {0, 1, 2}, all trained fresh (6 runs). Output: `runs/m30a/ls{ε}/…`, predictions `runs/m30a/<ds>/preds_ls{ε}_s{k}.csv`
  (same columns as M28a: prob and logit = l₁ − l₀).
- Evaluation identical to EXP-M28c: video = mean frame P(fake); ECE 15 bins, Brier, NLL; frame TS and video TS/Platt fitted on
  FF++ val (original + 4 training generators); paired unit bootstrap B = 1000; Arch4C = exact head.

### Pre-registered decision rule
"Arch4C is better calibrated than label smoothing" is claimed only if **all** hold, for **each** ε:
1. raw Arch4C mean external ECE (8 datasets) **and** mean external Brier are lower than the LS model's, both raw and with video TS;
2. the 95% bootstrap CI of ΔECE (Arch4C − LS) on FF++ test is entirely below 0.
Per-dataset results and AUCs are reported whatever the outcome. If LS matches or beats Arch4C, the manuscript states that the
calibration benefit is comparable to label smoothing.

### Results (M30a, M30b — from the executed notebook outputs)

**R1. Training and checks (M30a).** All 6 runs finished 10 epochs (≈ 8.0 min/epoch, 7 loader workers). Checks passed: torch
`label_smoothing` = hand-written smoothed CE for ε ∈ {0, 0.1, 0.2}; ε = 0 reproduces the M20 loss; λ=∞ deltas stayed 0.

**R2. FF++ test / DFD / UADFV video AUC (M30a, mean ± std, 3 seeds).**

| Model | seen | NT | FSh | DFD | UADFV | mean P(fake) real / fake videos |
|---|---|---|---|---|---|---|
| λ=∞ + LS 0.1 | 95.94±0.29 | 85.92±0.99 | 90.28±2.36 | 96.16±0.18 | 99.46±0.15 | 21.06±3.93 / 73.06±4.43 |
| λ=∞ + LS 0.2 | 96.01±0.25 | 86.25±1.14 | 90.00±1.65 | 96.08±0.12 | 99.29±0.11 | 26.60±2.55 / 71.02±2.52 |
| λ=∞ (M20, no smoothing) | 96.31±0.14 | 87.51±0.37 | 90.73±1.77 | 96.36±0.32 | 99.43±0.05 | — |

Label smoothing slightly lowers NT (−1.3 to −1.6) and does not change seen/FSh/DFD/UADFV beyond seed noise.

**R3. Acceptance check (M30b).** Re-scoring UADFV with the M30b scorer reproduced M30a exactly (Δ AUC = 0, max |Δ frame prob| = 0) for all 6 checkpoints.

**R4. External video AUC (M30b, mean ± std over seeds).**

| Dataset | LS 0.1 | LS 0.2 | λ=∞ | Arch1 | Arch4C (exact) |
|---|---|---|---|---|---|
| DFD | 96.16±0.18 | 96.08±0.12 | 96.36±0.32 | 96.48±0.20 | 96.65±0.10 |
| UADFV | 99.46±0.15 | 99.29±0.11 | 99.43±0.05 | 99.54±0.18 | 99.26±0.33 |
| Celeb-DF (official 518) | 92.28±0.51 | 92.94±0.55 | 92.62±0.78 | 92.34±0.60 | 90.58±1.42 |
| WildDeepfake | 93.19±0.34 | 93.07±0.87 | 92.90±1.52 | 93.89±0.70 | 93.62±0.80 |
| PolyGlotFake | 87.22±2.84 | 86.95±1.57 | 87.74±1.77 | 88.02±1.23 | 90.15±0.43 |
| FakeAVCeleb | 96.12±0.47 | 96.14±0.35 | 95.97±0.25 | 96.05±0.05 | 95.30±0.34 |
| OpenForensics (image) | 77.38±0.48 | 76.75±1.54 | 76.84±1.71 | 78.96±1.48 | 76.16±1.53 |
| DF-40 (9 gens) | 92.16±1.12 | 91.94±1.03 | 92.34±0.92 | 92.11±0.32 | 92.33±0.40 |
| **Mean of 8** | 91.75±0.69 | 91.65±0.72 | 91.78±0.82 | 92.17±0.21 | 91.76±0.25 |
| Celeb-DF full (suppl.) | 94.08±0.30 | 94.39±0.41 | 94.27±0.58 | 93.94±0.63 | 92.82±0.93 |

Label smoothing leaves cross-dataset AUC unchanged (mean of 8 within 0.13 of λ=∞).

**R5. Reproduction (M30c).** The Arch4C / Arch1 / λ=∞ / EMA numbers equal M28c (44 values, max |diff| = 0); only the LS rows are new.

**R6. Calibration, mean of the 8 external datasets (video level, ×100 except NLL; mean ± std over seeds).**

| Model | ECE raw | Brier raw | NLL raw | ECE video-TS | Brier video-TS | FF++ test ECE raw | frame T (FF++ val) |
|---|---|---|---|---|---|---|---|
| **Arch4C (exact)** | **14.42±0.33** | **11.68±0.38** | **0.37±0.01** | 11.85±0.22 | 11.17±0.32 | **10.30±1.54** | 0.85–0.96 |
| λ=∞ | 14.80±0.81 | 12.31±0.59 | 0.39±0.02 | 14.71±0.95 | 12.28±0.62 | 17.10±2.64 | 1.24–1.35 |
| Arch1 | 16.64±2.36 | 13.50±1.59 | 0.43±0.05 | 17.51±2.88 | 13.46±1.53 | 20.05±3.78 | 1.51–1.79 |
| λ=∞ + LS 0.1 | 16.60±1.22 | 12.74±0.98 | 0.41±0.02 | 14.63±1.85 | 12.33±1.13 | 18.97±4.34 | 0.89–1.05 |
| λ=∞ + LS 0.2 | 19.01±0.46 | 13.30±0.58 | 0.43±0.01 | 14.20±0.92 | 12.12±0.68 | 19.99±2.55 | 0.69–0.74 |

FF++ test ΔECE (Arch4C − LS), paired bootstrap: −8.67 [−9.46, −7.38] vs LS 0.1; −9.69 [−10.49, −8.40] vs LS 0.2.
Per external dataset (bootstrap ECE): Arch4C significantly lower on 4/8 and higher on 3/8 vs LS 0.1; lower on 7/8, higher on 1/8 vs LS 0.2.
Label smoothing **worsens** the raw external ECE of λ=∞ (14.80 → 16.60 / 19.01) and makes it under-confident on FF++ val (T < 1 for ε = 0.2),
while also lowering NT AUC (R2).

**R7. Pre-registered decision rule.**

| Criterion | LS 0.1 | LS 0.2 |
|---|---|---|
| 1a Arch4C raw ECE and Brier < LS raw | PASS | PASS |
| 1b Arch4C raw ECE and Brier < LS + video TS | PASS (14.42 < 14.63; 11.68 < 12.33) | **FAIL** (ECE 14.42 > 14.20; Brier 11.68 < 12.12) |
| 2 FF++ test ΔECE CI < 0 | PASS | PASS |

**Decision: claim NOT SUPPORTED** (it required every criterion for both ε). The failure is a 0.22-point ECE margin against LS 0.2
after post-hoc video TS; Brier still favours Arch4C there.

### Conclusions
1. Arch4C's raw calibration is better than label smoothing at both ε on the pre-registered raw comparison and on FF++ test
   (≈ 9 ECE points, CIs well below 0). Label smoothing does not reproduce the effect: it makes λ=∞'s external ECE worse, not better.
2. The pre-registered headline claim fails narrowly: label smoothing ε = 0.2 **plus** video-level temperature scaling reaches a
   slightly lower mean external ECE (14.20 vs 14.42), though not a lower Brier. Per the rule, the manuscript must state that Arch4C's
   external calibration is **comparable** to label smoothing followed by post-hoc temperature scaling, and better than raw label smoothing.
3. If Arch4C is also post-hoc calibrated (video TS), it stays the best-calibrated model (ECE 11.85, Brier 11.17); this is a
   like-for-like comparison but was not part of the pre-registered rule, so it is reported as analysis.
4. AUC: label smoothing changes nothing on the externals and costs 1.3–1.6 NT points; it is not an alternative to BGTC for the NT gain.
5. Feedback point 3 is now answered completely (TS, Platt, label smoothing, threshold transfer, perturbation).

---

## EXP-M31 — Leave-one-generator-out (LOGO) for Arch4C with seed-matched baselines (feedback point 5)

| Field | Value |
|---|---|
| Experiment ID | EXP-M31 (locked Arch4C recipe re-trained on other generator folds; no architectural change) |
| Notebooks | `M31a.ipynb` (GPU: Arch4C, 4 folds × 3 seeds), `M31b.ipynb` (GPU: λ=∞ and Arch1, 4 folds × seeds 1–2), `M31c.ipynb` (CPU: LOGO table, bootstrap, geometry) |
| Date pre-registered | 2026-12-11 (approved by the user before any notebook was built) |
| Execution status | M31a, M31b, M31c **executed**; analysis complete 2026-12-14. **Pre-registered claim NOT SUPPORTED (parity)** |

### Objective
Report generalisation to an unseen FF++ generator for all five folds, not only FaceShifter, with three seeds per model.

### Design (fixed before execution)
- Folds: hold out one of {DF, F2F, FS, NT}; train on the other three plus FaceShifter, as M5 did. The FaceShifter fold is the
  standard setting already trained (Arch4C = M18, baselines = M20).
- Arch4C: locked recipe `PSC_BGTC` (M18 code), seeds {0, 1, 2} → 12 runs. Each checkpoint additionally stores the **exact**
  training-set prototypes, which are used for all reported numbers (EXP-M29 decision).
- Baselines: λ=∞ and Arch1 (λ=0.01), M5 code, seeds {1, 2} → 16 runs; seed 0 is the existing M5 run.
- Test: FF++ test, video AUC, held-out generator vs real test videos; also "seen" (other four).
- Implementation notes (M31a): the training frame holds real + all five generators; each fold's sampler uses its four blocks
  (900 steps/epoch, as M18). Exact prototypes, FF++ test predictions of both heads and a geometry file are saved per run.
  M5 saved no frame predictions, so M31b must also re-score the M5 seed-0 checkpoints for the bootstrap.

### Pre-registered decision rule
- Primary metric: mean held-out video AUC over the 5 folds (3 seeds each).
- "Arch4C generalises better under LOGO" only if its mean exceeds **both** baselines **and** the paired video-bootstrap 95% CI
  (B = 1000, folds pooled, seeds averaged) excludes 0 for both comparisons.
- The held-out-NT fold is reported separately (hardest fold, 64.4 for λ=∞ in M5; the Arch4C in-domain claim is about NT).
- Disclosure: the Arch4C loss was selected with FF++ test NT (M15c–M17), so the NT fold is not fully independent of design choices.

### Results

#### M31a — Arch4C, 4 folds × 3 seeds (from the executed notebook outputs)
Execution notes: the notebook was run across more than one kernel session. The NT-fold seed-0 run was finished in an earlier
session ("all outputs exist — skip"), and FS-fold seed 0 resumed from epoch 6, so their earlier epoch logs are not in the
committed outputs (they are in each run's `last.pt` / `results.json` on CDAC). Fold checks passed for all four folds (900
steps/epoch, held-out generator in no block); the locked-loss smoke step passed. Some epochs took longer (up to 55.6 min,
NT fold seed 2 epoch 9); training values show no break at those epochs, so this was most likely cluster load.

FF++ test video AUC (%), exact head; the FSh fold is M18 (exact head, as reported):

| held out | seed 0 | seed 1 | seed 2 | held-out mean ± std | seen mean ± std |
|---|---|---|---|---|---|
| NT | 62.58 | 60.22 | 61.08 | 61.29 ± 1.19 | 99.24 ± 0.11 |
| FS | 98.44 | 98.47 | 97.97 | 98.29 ± 0.28 | 95.80 ± 0.62 |
| DF | 99.29 | 99.32 | 99.00 | 99.20 ± 0.18 | 95.42 ± 0.16 |
| F2F | 85.92 | 83.66 | 87.33 | 85.64 ± 1.85 | 94.53 ± 0.69 |
| FSh (M18) | 92.59 | 90.89 | 92.53 | 92.00 ± 0.96 | 96.85 ± 0.11 |
| **5-fold mean** | 87.76 | 86.51 | 87.58 | **87.29 ± 0.68** | 96.37 ± 0.26 |

- EMA head (disclosure): the exact head's held-out AUC is 0.03–0.53 above the EMA head's on 10 of 12 runs and 0.02 below on DF seed 1. F2F seed 1 is the outlier: 83.66 exact against 82.11 EMA (+1.55).
- For orientation only (not the pre-registered comparison), M5 seed 0 gives a 5-fold mean of **87.49 for λ=∞ and 88.04 for
  Arch1**. Arch4C seed 0 gives 87.76. On the NT fold, Arch4C seed 0 scores 62.58, against 64.40 (λ=∞) and 62.29 (Arch1).
  Seeds 1–2 of the baselines (M31b) and the paired bootstrap (M31c) are needed before the decision rule can be applied.
- Unexpected result, not pre-registered: in the FS, DF and F2F folds, **seed 2** has a lower video accuracy at 0.5 than
  seeds 0 and 1 on every seen generator except NT. For example, on the FS fold, Deepfakes scores 86.43% at seed 2 against 92.50% and
  95.36% at seeds 0 and 1, with AUC 99.32. The AUC barely changes, so this is a shift of the decision threshold, not a loss
  of ranking. It will be checked in M31c from the saved predictions (real-video false-positive rate at 0.5, b and ρ from
  `geometry.pt`). Only AUC is in the decision rule.
- The NT margin m_NT ends highest in every fold where NT is trained (0.067–0.087 at epoch 10, against ≤ 0.05 for the other generators).
  This matches the standard-fold behaviour.

#### M31b — baselines λ=∞ and Arch1, seeds 1–2, and re-scoring of M5 seed 0 (from the executed notebook outputs)
- Checks: GBLA checks OK (finite-difference relative error 7.2e-4); fold checks OK (900 steps, held-out generator in no block).
- **Acceptance check passed:** the re-scored M5 seed-0 checkpoints reproduce all 16 M5 video AUCs exactly (max |Δ| = 0.000).
- The notebook ran over more than one kernel session: 11 of the 16 runs were finished earlier ("all outputs exist — skip"),
  FS-fold Arch1 seed 2 resumed from epoch 2, and the last 5 runs trained in the committed session. The per-run values of the
  earlier runs are in their `results.json` on CDAC and in `runs/m31b/per_run.csv`; M31c lists them all.

Held-out video AUC (FF++ test), mean ± std over seeds 0–2 (seed 0 = M5; FSh fold = M20/M4; Arch4C = M31a/M18, exact head):

| held out | λ=∞ | Arch1 | Arch4C |
|---|---|---|---|
| NT | 63.78 ± 0.56 | 62.91 ± 0.57 | 61.29 ± 1.19 |
| FS | 97.69 ± 0.43 | 98.43 ± 0.11 | 98.29 ± 0.28 |
| DF | 99.12 ± 0.17 | 99.27 ± 0.07 | 99.20 ± 0.18 |
| F2F | 85.61 ± 0.76 | 87.00 ± 0.35 | 85.64 ± 1.85 |
| FSh | 90.73 ± 1.77 | 92.08 ± 0.76 | 92.00 ± 0.96 |
| **5-fold mean (held out)** | 87.39 ± 0.29 | **87.94 ± 0.14** | 87.29 ± 0.68 |
| 5-fold mean (seen) | 95.28 ± 0.14 | 95.47 ± 0.17 | **96.37 ± 0.26** |

(5-fold means: mean over folds per seed, then mean ± std over the 3 seeds.)

- **Pre-registered rule, point-estimate part: fails.** Arch4C's mean held-out AUC (87.29) is below both λ=∞ (87.39) and
  Arch1 (87.94). The rule requires it to be above both, so "Arch4C generalises better under LOGO" is **not supported**
  whatever the bootstrap gives. M31c still runs the pre-registered paired bootstrap to show whether the differences are
  distinguishable from zero (parity or worse).
- NT fold (reported separately): Arch4C is lowest (61.29, against 63.78 and 62.91) and has the largest seed spread.
- Arch4C has the highest seen-generator AUC in every comparison (+0.9 to +1.1 on the 5-fold mean). This is an in-domain
  result and is consistent with the standard-fold findings.

#### M31c
Built 2026-12-14 and dry-run end to end on synthetic data; not executed. Implementation of the pre-registered bootstrap,
fixed before execution:
- Each replicate resamples, with replacement, the 140 real FF++ test videos **once**. That one draw is shared by all five
  folds ("folds pooled"), and each generator's 140 videos are drawn separately. The same draw is used for every model and
  seed ("paired"), and AUCs are averaged over seeds before taking the difference ("seeds averaged"). B = 1000,
  RNG seed 0, percentile 95% CI.
- Before analysis, every per-run held-out and seen AUC is recomputed from the prediction files and must match the run's own
  record within 0.05. The FSh-fold sources are the M28a predictions, which already reproduced to 0.005 in EXP-M28 R1.
- Reported without being part of the rule: the per-fold Δ with CIs (NT fold separately) and the seen-set Δ.
- Exploratory, not pre-registered: (7.1) real false-positive and fake true-positive rates at 0.5 with Arch4C's b and ρ,
  for the seed-2 threshold shift; (7.2) video ECE (15 bins) and Brier on the held-out set; (7.3) the relative position
  t of the held-out generator's mean val feature along the deployed score direction w.

**Results (from the executed notebook outputs).**

**R1. Reproduction passed.** All 90 per-run AUCs (45 runs × held-out and seen) recomputed from the prediction files match
each run's record within 0.005.

**R2. Pre-registered decision rule: NOT SUPPORTED, with parity on both comparisons.**

| comparison | Δ 5-fold mean held-out AUC | 95% CI | share of replicates ≤ 0 |
|---|---|---|---|
| Arch4C − λ=∞ | −0.10 | [−1.24, 1.02] | 0.545 |
| Arch4C − Arch1 | −0.65 | [−1.73, 0.50] | 0.863 |

Arch4C is below both baselines on the point estimate, and both CIs contain 0. Under LOGO, Arch4C is statistically
indistinguishable from λ=∞ and Arch1; it is neither better nor detectably worse.

**R3. Per-fold Δ (reported, not part of the rule).** No fold's CI excludes 0 for either comparison.
- NT fold (pre-registered separate report): Arch4C − λ=∞ = −2.49 [−5.93, 1.10]; Arch4C − Arch1 = −1.61 [−4.93, 1.95]. Arch4C
  is the lowest on NT in all three seeds against λ=∞, but the difference is not significant.
- The other folds are within ±1.4 AUC.

**R4. Seen generators (reported, from the design).** Arch4C's seen-set AUC is higher, and the CIs exclude 0:
+1.09 [0.53, 1.64] vs λ=∞ and +0.90 [0.35, 1.50] vs Arch1. By fold, Arch4C is best on FS, DF, F2F and FSh and tied on NT
(99.24 vs 99.27 / 99.24). The in-domain advantage of the standard setting therefore holds on five different training sets.

**R5. Exploratory: threshold shift of seed 2 (not pre-registered).**
- In the FS, DF and F2F folds, Arch4C seed 2 has a real-video false-positive rate at 0.5 of 26–30%, against 7–14% for seeds
  0–1.
- b and ρ are almost identical across seeds (within a fold, b varies by ≤ 0.003 across seeds; ρ lies between −2.07 and −2.13), so the shift is not caused by the
  scalars. The whole real score distribution moves up instead: the median real p is 0.31–0.33 at seed 2, against 0.24–0.29.
- **λ=∞ seed 2 shows the same shift** (mean real FPR 27.71%, against 8.43% and 5.14%); Arch1 does not (2–4%).
- So the effect is linked to the seed (seed 2 shares its data order and augmentation stream across models), not to Arch4C.
  It does not affect AUC.

**R6. Exploratory: calibration on the held-out generator (not pre-registered).** Video ECE and Brier on real + held-out
generator, raw probabilities:

| | ECE Arch4C | ECE λ=∞ | ECE Arch1 | Brier Arch4C | Brier λ=∞ | Brier Arch1 |
|---|---|---|---|---|---|---|
| 5-fold mean | **16.01** | 18.83 | 19.36 | **15.15** | 17.49 | 17.64 |

- ΔECE: −2.82 [−3.39, −1.64] vs λ=∞ and −3.35 [−4.20, −1.91] vs Arch1.
- ΔBrier: −2.34 [−2.96, −1.69] vs λ=∞ and −2.49 [−3.29, −1.69] vs Arch1.
- The results differ by fold. Arch4C is better on NT, F2F and FSh, and worse than both baselines on FS and DF, where Arch1
  is very well calibrated (ECE 7.6 and 6.0).
- The CIs cover resampling of test videos only, not the choice of training set. Because this was not pre-registered, it
  supports the calibration story but is not a confirmatory claim.

**R7. Exploratory: geometry of the held-out generator (not pre-registered).** The relative position t of the held-out
generator's mean val feature along the deployed w (0 = real mean, 1 = mean of the trained fakes):

| held out | Arch4C | λ=∞ | Arch1 |
|---|---|---|---|
| NT | 0.10 | 0.13 | 0.11 |
| FS | 1.06 | 1.04 | 1.11 |
| DF | 1.20 | 1.27 | 1.33 |
| F2F | 0.58 | 0.60 | 0.59 |
| FSh | 0.57 | 0.54 | 0.59 |

The values are almost identical across the three models. An unseen NT lands near the real side for every model
(t ≈ 0.1), whereas unseen FS and DF land on the fake side. This is why NT fails under LOGO and FS/DF are nearly solved. The
held-out generalisation pattern comes from the shared LN-tuned CLIP feature space, not from the head or loss; the Arch4C
loss neither helps nor harms it.

### Conclusions
1. **Pre-registered EXP-M31 claim not supported.** Under LOGO, Arch4C has parity with λ=∞ and Arch1 (Δ −0.10 and −0.65,
   both CIs contain 0). The manuscript must not claim better cross-generator generalisation. The FaceShifter-fold result is
   not evidence of it either: Arch1 matches Arch4C there (92.08 vs 92.01).
2. The NT fold is the hardest for every model (61–64). Arch4C is lowest there, but not significantly.
3. Arch4C's seen-generator advantage (+0.9 to +1.1 AUC, CIs exclude 0) holds on all five LOGO training sets, which
   strengthens the in-domain claim.
4. Exploratory analyses support two statements that can be reported as such:
   - held-out calibration is better on average, though fold-dependent;
   - the unseen-generator pattern is a property of the feature space shared by all three models.
5. The seed-2 threshold shift also appears in λ=∞, so it is a seed effect, not an Arch4C defect.
6. Feedback point 5 (LOGO part) is answered. DFDC/c40 (data not available) and the PEFT Pareto study remain open. *(PEFT Pareto pre-registered 2026-12-15 as EXP-M33; completed 2026-12-16, see EXP-M33 Results.)*

---

## EXP-M32 — Component ablations of locked Arch4C: prototype head and per-generator private scalars

| Field | Value |
|---|---|
| Experiment ID | EXP-M32 (ablation of the locked recipe: one component removed per variant; the locked Arch4C itself is unchanged) |
| Notebooks | `M32a.ipynb` (GPU: 2 variants × 3 seeds, standard fold), `M32b.ipynb` (CPU: paired bootstrap and decision; to be built after M32a runs) |
| Date pre-registered | 2026-12-14 (approved by the user as drafted, before any notebook was built) |
| Execution status | M32a executed (6/6 runs). M32b executed 2026-12-15 (outputs analysed from the committed notebook). **Complete.** |

### Objective
The claim that survives EXP-M28–M31 is the in-domain gain (FF++ test NT 89.42 ± 0.19, against 87.51 for λ=∞ and 86.45 for
Arch1) and calibration. EXP-M32 measures which component of Arch4C produces the NT gain.

### Design (fixed before execution)
| Variant | Change relative to locked Arch4C | Unchanged |
|---|---|---|
| **M32-LIN** (head ablation) | The fixed prototype direction w = norm(c_f − c_r) is replaced by a **learned** direction v (1024 values, Adam). The score is s = z·v̂ − b with v̂ = v/‖v‖, the same unit-norm scale as w. v starts at the warm-start prototype direction and b at m̄·w, so the initial logits equal Arch4C's: only "fixed from prototypes" vs "learned" differs. | Locked loss L0 + PSC + BGTC; per-generator (m_g, ρ_g); LN tuning; schedule; data. The margin term still uses the EMA real prototype c_r. |
| **M32-SHR** (private ablation) | The four per-generator pairs (m_g, ρ_g) are replaced by **one shared pair (m, ρ_s)** used for every generator. PSC, the λ penalty and the margin apply to it. The deployed ρ is its EMA, as in Arch4C. | Prototype head (exact prototypes at evaluation); everything else. |

- Standard fold (train on DF, F2F, FS, NT; FaceShifter unseen). Seeds 0–2, so 6 runs (~85 min each).
- Seeding as M18: `set_seed_all(seed)`, a fresh CLIP load, and sampler seed = run seed.
- Deployed parameters: LIN 103,426 (102,400 LN + 1,024 v + b + ρ); SHR 102,402.
- Comparison: locked Arch4C (M18 checkpoints, exact head; FF++/DFD/UADFV predictions from M28a). λ=∞ and Arch1 (M20) are
  shown for reference.
- Each run saves predictions for FF++ test, DFD and UADFV.

### Pre-registered decision rule
- Primary metric: FF++ test NT video AUC (real + NT test videos). Paired video bootstrap, B = 1000, seeds averaged.
- A component **contributes** to the NT gain only if Arch4C − variant > 0 **and** the 95% CI excludes 0. If the CI contains
  0, the component is **not shown to be necessary** and is described as a design choice.
- Secondary, reported but not part of the rule: FF++ test ECE difference with CI, plus seen-generator, FSh, DFD and UADFV AUC.
- Disclosure: the locked loss was selected with FF++ test NT (M15c–M17), which gives the locked model a slight advantage in
  this comparison.

### Implementation notes (M32a, built 2026-12-14)
- Built from the M18 cells. The locked loss function `arch4c_loss_locked` is unchanged. A `VariantState` maps each
  generator to its private slot (its own slot, or `"shared"` for SHR). For LIN, the head reads a grad-enabled copy of v, so
  the unchanged loss back-propagates into it.
- Checks run before training: with VARIANT = LOCKED, the new step must reproduce M18's `train_step` on the same batch
  (loss parts, θ, b, m_g, ρ_g); LIN's initial logits must equal Arch4C's; SHR must have one private pair, and it must move.
- Evaluation follows M18: exact training-set prototypes, then FF++ test, DFD and UADFV. Each run saves `exact_proto.pt`
  and `preds_{ffpp_test,dfd,uadfv}.csv` (s, logit, prob). LIN also records cos(v̂, w_exact).
- Every cell parses and there are no undefined names; no local GPU dry run (torch is not installed locally).
- Check revision, 2026-12-14, before any training. The first CDAC run of check 4.3 matched M18 on all loss parts and on b,
  m_g, ρ_g and ρ. It failed only the θ criterion "≥ 99.9% of entries identical": 99.683% were identical, and the maximum
  difference was 2.00e-5 = 2 × lr. That is the size of a sign flip at Adam step 1, where the update is about lr × sign(grad),
  on entries whose gradient is close to 0 and differs in the last bits between two bf16 passes. The θ criterion was replaced
  with a direct gradient comparison (relative difference ≤ 1e-2) plus "every θ difference ≤ 2.5 × lr". The printout also
  reports how large the gradients of the differing entries are. Two earlier fixes: the same cell had stopped on
  `AttributeError` because `AdamSlots.tensors` expected `v` on the plain M18 state; and the share-identical threshold was a
  guess made before seeing GPU behaviour.

### Results — M32a (executed; source: committed `M32a.ipynb` outputs)
**Scope of the evidence.** The notebook ran over several kernel sessions. The committed outputs show the 4.3 checks, the full
training logs and test tables of LIN seed 2 (resumed from its epoch-3 checkpoint) and SHR seed 2, and the summary table 6.1,
which reads all six `results.json`. Seeds 0–1 printed only "all outputs exist — skip" in the final session, so their per-epoch
logs are not in the notebook.

**Checks (4.3), final run.** All 9 passed (`M32a CHECKS OK`). LOCKED vs M18: max |Δθ| 2.00e-5 (= 2 × lr), 99.720% identical,
relative θ-gradient difference 7.04e-3, and the largest |grad| among differing entries is 4.69e-4 of the maximum. Loss parts
for M18, LIN and SHR are identical on the check batch (loss 0.5845).

**Video AUC, FF++ test (6.1, mean ± std over seeds 0–2; orientation only, the decision is M32b's):**

| Model | seen | NT | FSh (unseen) | DFD | UADFV |
|---|---|---|---|---|---|
| Arch4C (M18) | 96.85 ± 0.11 | 89.42 ± 0.19 | 92.00 ± 0.96 | 96.65 ± 0.10 | 99.26 ± 0.33 |
| M32-LIN | 96.92 ± 0.22 | 89.60 ± 0.84 | 90.47 ± 1.95 | 96.82 ± 0.36 | 99.78 ± 0.10 |
| M32-SHR | 96.81 ± 0.11 | 89.17 ± 0.51 | 92.00 ± 1.22 | 96.60 ± 0.27 | 99.18 ± 0.32 |
| λ=∞ (M20) | 96.31 ± 0.14 | 87.51 ± 0.37 | 90.73 ± 1.77 | 96.36 ± 0.32 | 99.43 ± 0.05 |
| Arch1 (M20) | 96.07 ± 0.46 | 86.45 ± 1.24 | 92.08 ± 0.76 | 96.48 ± 0.20 | 99.54 ± 0.18 |

Per-seed NT: LIN 90.53 / 88.91 / 89.35; SHR 89.65 / 88.64 / 89.21; Arch4C 89.27 / 89.36 / 89.64.

**Observations (descriptive, before the bootstrap):**
- Both variants are within about 0.25 of Arch4C's mean NT AUC, and both stay above λ=∞ (87.51) and Arch1 (86.45) in every seed.
  If M32b confirms this, neither component is necessary for the NT gain, which would then come from what the variants share
  with Arch4C (the locked loss terms and training recipe), not from the fixed prototype direction or the per-generator scalars.
- LIN seed 2: the learned direction ends at cos(v̂, w_exact) = 0.822 (cos with the EMA direction 0.92–0.99 during epochs
  4–10), so v moves away from the prototype direction without changing the AUC. LIN's FSh is lower and more variable
  (90.47 ± 1.95; seed 1 88.37).
- SHR seed 2: the shared margin ends at m = −0.077 and ρ_s = −1.895 (LIN seed 2's per-generator ρ_g end between −2.15 and
  −2.06). Video accuracy at 0.5 for SHR seed 2 is 91.71 on the seen set (LIN seed 2: 88.86), with similar AUC.
- Training time ≈ 8.0 min per epoch for both variants.

### Results — M32b (executed; source: committed `M32b.ipynb` outputs)
**Inputs and reproduction.** 45 prediction files. FF++ test 26,880 frames / 840 videos; DFD 109,454 frames / 3,431 videos
(363 real, 3,068 fake); UADFV 3,136 frames / 98 videos. All runs share the same units and frame counts. AUCs recomputed from
the predictions match every run's `results.json`: FF++ max |Δ| 0.005, DFD/UADFV max |Δ| 0.005. Bootstrap point estimates equal
the section-3 values.

**R1. Pre-registered decision (FF++ test NT video AUC, paired video bootstrap, B = 1000, seeds averaged).**

| Component removed | Arch4C NT | Variant NT | Δ (Arch4C − variant) | 95% CI | Replicates ≤ 0 | Contributes |
|---|---|---|---|---|---|---|
| Prototype direction → learned v (LIN) | 89.42 | 89.60 | −0.18 | [−1.55, 1.13] | 0.622 | no |
| Per-generator (m_g, ρ_g) → shared (SHR) | 89.42 | 89.16 | +0.26 | [−0.11, 0.70] | 0.091 | no |

**Verdict: neither component is shown to be necessary for the NT result.** Under the pre-registered rule both are design
choices. SHR is closer to the threshold (Δ +0.26, 9.1% of replicates ≤ 0) but its CI contains 0.

**R2. Secondary metrics (pre-registered, not part of the rule; same replicates).**

| Comparison | ECE (FF++ test) | seen AUC | FSh AUC | DFD AUC | UADFV AUC |
|---|---|---|---|---|---|
| Arch4C − LIN | **−8.08 [−8.56, −6.87]** (10.30 vs 18.38) | −0.07 [−0.46, 0.30] | **+1.53 [0.32, 2.82]** | −0.17 [−0.36, 0.03] | −0.51 [−1.87, 0.03] |
| Arch4C − SHR | **−1.34 [−1.80, −0.62]** (10.30 vs 11.64) | +0.04 [−0.06, 0.16] | +0.01 [−0.33, 0.34] | +0.05 [−0.01, 0.11] | +0.08 [0.00, 0.36] |

Raw video ECE on FF++ test (seed mean): Arch4C 10.30, LIN 18.38, SHR 11.64, λ=∞ 17.10, Arch1 20.05. The Arch4C, λ=∞ and Arch1
values equal EXP-M28c R6 "clean" (10.3 / 17.1 / 20.1). The UADFV CI for SHR has lower bound 0.00 (printed as not excluding 0).

**R3. Exploratory, not pre-registered: NT against the reference baselines (same replicates).**

| Comparison | Δ NT | 95% CI | CI excludes 0 |
|---|---|---|---|
| Arch4C − λ=∞ | +1.91 | [−0.39, 4.11] | no |
| Arch4C − Arch1 | +2.97 | [0.79, 4.94] | yes |
| LIN − λ=∞ | +2.09 | [0.22, 4.19] | yes |
| LIN − Arch1 | +3.15 | [1.57, 4.95] | yes |
| SHR − λ=∞ | +1.66 | [−0.66, 3.87] | no |
| SHR − Arch1 | +2.71 | [0.49, 4.72] | yes |

**R4. Exploratory diagnostics (from `results.json`).**
- LIN: cos(v̂, w_exact) at the end is 0.870 / 0.800 / 0.822 (seeds 0–2). cos(v̂, w_EMA) starts at 0.66–0.92 after epoch 1 and is
  0.92–0.99 afterwards. Final b −0.18 to −0.19, deployed ρ −2.08 to −2.13; per-generator ρ_g −2.02 to −2.15; m_NT 0.067–0.071,
  the largest margin in every seed.
- SHR: shared m −0.075 to −0.079, ρ_s −1.879 to −1.908 (deployed ρ equals ρ_s to 3 decimals); b −0.19 to −0.20. The shared
  temperature e^ρ is about 0.15, against about 0.12 for the per-generator temperatures in LIN.

### Conclusions (EXP-M32)
1. **Pre-registered result: neither the fixed prototype direction nor the per-generator private scalars is shown to be
   necessary for Arch4C's FF++ NT AUC.** Both are reported as design choices with respect to AUC. What all three models
   share (locked loss L0 + PSC + BGTC, LN tuning, round-robin training) is what remains as the candidate source of the NT
   result; EXP-M32 did not test it.
2. **The fixed prototype direction is what produces Arch4C's in-domain calibration.** With a learned direction, FF++ test
   ECE is 18.38, the same level as λ=∞ (17.10), against 10.30 for Arch4C; the CI is far below 0. Removing it also lowers FSh
   (unseen) AUC by 1.53 [0.32, 2.82] and doubles its seed spread. This is a pre-registered secondary metric, so it is
   reported as attribution evidence, not as a decision.
3. Per-generator scalars add a small calibration benefit (ECE −1.34, CI below 0) and nothing measurable on AUC.
4. **Correction to how the NT gain is stated (exploratory, R3).** Earlier documents state the NT gain from seed means
   (89.42 ± 0.19 vs 87.51 ± 0.37 for λ=∞). The seed spread does not include test-set sampling. Under the paired video
   bootstrap, which resamples the 140 real and 140 NT test videos, Arch4C − λ=∞ is +1.91 with a CI that contains 0 [−0.39,
   4.11]; only the gap to Arch1 has a CI above 0 (+2.97 [0.79, 4.94]). This bootstrap was not pre-registered, but it is the
   same procedure used for every pre-registered decision since EXP-M28. The NT claim against λ=∞ should therefore be stated
   as a consistent seed-level gain whose test-set CI includes 0, not as significant. The documents (README, technical report,
   status report, contributions, professor brief, journal methodology and PDFs) still state it without this qualification
   and need a sync once approved.
5. The locked Arch4C is not changed by these results.

---

## EXP-M33 — PEFT Pareto study: Arch4C vs LoRA, adapters and VPT-deep at matched parameter budgets

| Field | Value |
|---|---|
| Experiment ID | EXP-M33 (new baselines; the locked Arch4C is unchanged and not retrained) |
| Notebooks | `M33a.ipynb` (GPU: training + FF++/DFD/UADFV predictions), `M33b.ipynb` (CPU: paired bootstrap, decision, Pareto plot; built after M33a runs). External-dataset scoring of the ~100k runs is optional and would be a separate notebook. |
| Date pre-registered | 2026-12-15 (design answers approved by the user before any notebook was built) |
| Execution status | **Complete.** M33a built 2026-12-15, executed 2026-12-16 (15/15 runs); M33b built and executed 2026-12-16 |
| Feedback point | 5 (Pareto vs LoRA / adapters / VPT) |

### Objective
Place Arch4C (deployed P = 102,402) against the standard parameter-efficient fine-tuning families at matched budgets, on the
two claims that survive EXP-M28–M32: in-domain calibration and seen-generator accuracy.

### Design (fixed before execution)
All PEFT models use the **λ=∞ baseline recipe** (M20 code): frozen CLIP ViT-L/14 visual encoder (`force_quick_gelu`, `proj = None`),
L2-normalised 1024-d CLS feature, linear head (2,050 parameters), loss CE + 0.1·align + 0.5·uniform, custom Adam, cosine LR
3e-4 → 1e-5 with 1 warm-up epoch, 10 epochs, batch 128, round-robin sampler (900 steps), standard fold (train DF/F2F/FS/NT,
FaceShifter unseen). **LayerNorms are frozen** (pure PEFT; LN tuning is already represented by λ=∞). No per-method
learning-rate tuning (same protocol as every model in this project).

| Method | Placement | Initialisation | ~100k (S) | ~400k (M) | ~1.6M (L) |
|---|---|---|---|---|---|
| **LoRA** | q and v projections of all 24 attention blocks (low-rank update of the packed in-projection) | A: Kaiming-uniform, B: 0 (identity at start); scale α/r = 1 | r = 1 | r = 4 | r = 16 |
| **Adapter** | bias-free bottleneck after the MLP of all 24 blocks, h + U·GELU(D·h) | D: Kaiming-uniform, U: 0 (identity at start) | d = 2 | d = 8 | d = 32 |
| **VPT-deep** | n learned prompt tokens inserted after CLS at every one of the 24 blocks (replaced per block, removed before pooling) | uniform ±√(6 / (3·14² + 1024)) | n = 4 | n = 16 | n = 64 |

PEFT parameters are 98,304 / 393,216 / 1,572,864 for every method (exactly matched); with the head, P = **100,354 / 395,266 /
1,574,914**. Reference points: Arch4C 102,402, λ=∞ 104,450, Arch1 104,450.

**Runs (reduced grid):** S budget × 3 methods × seeds 0–2 (9 runs) + M and L budgets × 3 methods × seed 0 (6 runs) = **15 runs**,
about 21 h, resumable. Seeding as M20 (`set_seed_all(seed)` before building the model, sampler seed = run seed). Each run saves
FF++ test, DFD and UADFV frame predictions (prob, logit = l₁ − l₀).

### Pre-registered decision rule (M33b; S budget, seeds averaged, paired video bootstrap B = 1000 on FF++ test)
Comparators: Arch4C (M28a exact-head predictions, M18 checkpoints) vs each S-budget method.
- **C1 (calibration):** "Arch4C is better calibrated than PEFT at a matched budget" only if FF++ test raw video ECE (15 bins,
  all 840 videos, as M28c) of Arch4C is lower than that of **all three** methods and **all three** 95% CIs of
  ECE(Arch4C) − ECE(method) are below 0.
- **C2 (accuracy):** "Arch4C is more accurate on seen generators" only if seen-generator video AUC Δ = Arch4C − method > 0
  with the CI above 0 for **all three** methods. If the CIs contain 0 the result is **parity**; any CI below 0 means Arch4C is
  worse than that method.
- C1 and C2 are decided separately.
- Secondary (reported, not part of the rule): NT, FSh, DFD, UADFV AUC differences with CIs at S; λ=∞ shown for reference.
- Descriptive (not tested): the Pareto plot of seen AUC and ECE against P (S, M, L at seed 0, plus S seed means), and whether
  any method with P ≤ 102,402 dominates Arch4C on both axes.
- Disclosures: Arch4C's loss was selected with FF++ test NT (M15c–M17); the PEFT methods use a softmax linear head and no
  method-specific tuning; the M and L budgets have one seed.

### Implementation notes (M33a, built 2026-12-15)
- Built from the M20 cells (data, loader, loss, schedule, Adam, evaluation); the λ=∞ training step is M20's `train_step_gbla`
  without private deltas. LoRA is a `torch.nn.utils.parametrize` parametrization of each block's packed `in_proj_weight`;
  adapters wrap each block's MLP; VPT-deep uses forward pre-hooks on the 24 blocks and a forward hook on the transformer.
- Checks before training (§4.2), per method at budget S: parameter counts, identity at initialisation (LoRA, adapter),
  token insertion and removal (VPT), only PEFT + head parameters change after one step, LoRA leaves the k rows unchanged.
- Each run saves `last.pt` (flat trainable vector + Adam), `final_theta.pt`, `results.json` and
  `preds_{ffpp_test,dfd,uadfv}.csv` (prob, logit = l₁ − l₀).
- Every cell parses and there are no undefined names. torch and open_clip are not installed locally, so the PEFT modules have
  not been executed before CDAC; the §4.2 checks are the first execution.
- Check revision, 2026-12-15, before any training. In the first CDAC run of §4.2 all LoRA and adapter checks passed (identity at
  initialisation: max |Δfeature| 0.00e+00), and VPT passed every check except "block 0 sees 257 + n tokens". That check
  compared the token count recorded *before* insertion with 257 + n, so it could not pass, and it would not have detected a
  sequence-first layout, where prompts would be inserted along the batch axis and later removed without an error. The hook
  now records (batch, tokens in, tokens after insertion) at block 0 and the check requires exactly (8, 257, 257 + n).

### Results

#### M33a (GPU training), executed 2026-12-16 — descriptive only
- Environment: A100-SXM4-40GB, torch 2.6.0+cu124, open_clip 3.3.0. Data: 115,200 train / 5,600 val / 26,880 test crops,
  900 steps per epoch.
- §4.2 checks (revised version) all passed: PEFT parameters 98,304 and P = 100,354 for each method; only PEFT + head
  parameters change; LoRA and adapter identical to frozen CLIP at initialisation (max |Δfeature| 0.00e+00; VPT 2.89e-02, as
  expected, since prompts are present from the start); LoRA k rows unchanged; VPT block 0 (batch, tokens in, tokens out) =
  (8, 257, 261), batch_first = True. "M33a CHECKS OK".
- §5: all 15 runs present. The executed notebook shows each run as "all outputs exist — skip" (training ran in an earlier
  session, so the per-epoch logs are not in the notebook; M33b §3.2 prints them from each `results.json`).
- §6.1 summary, FF++ test video AUC (%) from each run's `results.json` (mean ± std over seeds 0–2 for S and the references;
  one seed for M and L):

| Model | P | seen | NT | FSh | DFD | UADFV |
|---|---|---|---|---|---|---|
| Arch4C (M18) | 102,402 | 96.85 ± 0.11 | 89.42 ± 0.19 | 92.00 ± 0.96 | 96.65 ± 0.10 | 99.26 ± 0.33 |
| λ=∞ (M20) | 104,450 | 96.31 ± 0.14 | 87.51 ± 0.37 | 90.73 ± 1.77 | 96.36 ± 0.32 | 99.43 ± 0.05 |
| LoRA-S | 100,354 | 97.46 ± 0.12 | 91.79 ± 0.19 | 90.79 ± 0.38 | 95.90 ± 0.45 | 99.42 ± 0.29 |
| Adapter-S | 100,354 | 96.73 ± 0.58 | 88.89 ± 2.03 | 87.90 ± 0.76 | 95.54 ± 0.31 | 99.79 ± 0.07 |
| VPT-deep-S | 100,354 | 97.10 ± 0.28 | 90.43 ± 1.27 | 89.24 ± 2.32 | 94.94 ± 0.17 | 99.38 ± 0.30 |
| LoRA-M | 395,266 | 98.13 | 93.73 | 92.69 | 94.78 | 99.42 |
| Adapter-M | 395,266 | 97.42 | 91.34 | 90.04 | 95.42 | 99.67 |
| VPT-deep-M | 395,266 | 97.61 | 91.63 | 89.84 | 94.77 | 99.58 |
| LoRA-L | 1,574,914 | 98.68 | 95.33 | 90.11 | 95.25 | 98.29 |
| Adapter-L | 1,574,914 | 98.26 | 93.91 | 90.36 | 94.45 | 99.63 |
| VPT-deep-L | 1,574,914 | 96.50 | 88.61 | 88.14 | 93.84 | 99.46 |

Observations from these point estimates (no CIs, no ECE yet; not the pre-registered test, which is M33b):
- At ~100k, **LoRA-S has higher seen AUC (+0.61) and NT AUC (+2.37) than Arch4C** with a small seed spread (0.12, 0.19), so
  the pre-registered C2 claim is unlikely to hold for LoRA. Adapter-S and VPT-S are close to Arch4C on seen AUC with larger
  spreads.
- Arch4C has the highest FSh (unseen) and DFD AUC of all ~100k models; every PEFT run is below it on DFD, at all budgets.
- LoRA and adapters gain seen and NT AUC with budget; VPT-deep-L (one seed) is below VPT-S and VPT-M.
- Calibration (C1) has not been measured yet; it is computed in M33b from the predictions.

#### M33b (CPU decision), executed 2026-12-16
- Inputs: 72 prediction files (12 models, 24 model-seed runs), all present. FF++ test 26,880 frames / 840 videos, DFD
  109,454 frames / 3,431 videos, UADFV 3,136 frames / 98 videos; units, labels and frame counts identical across models.
- **Reproduction OK:** max |Δ| between the recomputed AUCs and each run's `results.json` is 0.005 (FF++) and 0.005 (external).
- Training curves (from `results.json`): every PEFT run has 10 epochs; loss falls from about −0.95…−1.15 to −1.56…−1.62;
  final val video AUC 95.5–97.6; 78–97 min per run (VPT-deep-L the slowest). No run diverged.
- FF++ test video ECE (%), seeds 0–2 mean ± std: Arch4C 10.30 ± 1.54, λ=∞ 17.10 ± 2.64, Arch1 20.05 ± 3.78, LoRA-S
  11.99 ± 3.36, Adapter-S 14.22 ± 2.61, VPT-deep-S 16.64 ± 3.91. One seed: LoRA-M 9.64, LoRA-L 12.13, Adapter-M 11.37,
  Adapter-L 12.99, VPT-deep-M 12.88, VPT-deep-L 16.06. AUCs as in the M33a table (recomputed values agree to ≤ 0.005).

**Pre-registered decision (budget S, seeds averaged, paired video bootstrap B = 1000):**

| Criterion | Comparison | Arch4C | Method | Δ | 95% CI | Outcome |
|---|---|---|---|---|---|---|
| C1 ECE | Arch4C − LoRA-S | 10.30 | 11.99 | −1.69 | [−2.50, −0.33] | Arch4C better calibrated |
| C1 ECE | Arch4C − Adapter-S | 10.30 | 14.22 | −3.93 | [−4.69, −2.52] | Arch4C better calibrated |
| C1 ECE | Arch4C − VPT-deep-S | 10.30 | 16.64 | −6.34 | [−7.08, −4.85] | Arch4C better calibrated |
| C2 seen AUC | Arch4C − LoRA-S | 96.85 | 97.46 | −0.61 | [−1.34, 0.11] | parity |
| C2 seen AUC | Arch4C − Adapter-S | 96.85 | 96.73 | +0.11 | [−0.50, 0.78] | parity |
| C2 seen AUC | Arch4C − VPT-deep-S | 96.85 | 97.09 | −0.25 | [−0.90, 0.37] | parity |

- **C1 SUPPORTED:** Arch4C has the lowest ECE and all three CIs are below 0.
- **C2 NOT SUPPORTED:** parity with all three methods (no CI excludes 0). LoRA-S has the higher point estimate.

**Secondary (pre-registered, not part of the rule), Arch4C − method at S:**

| Metric | LoRA-S | Adapter-S | VPT-deep-S |
|---|---|---|---|
| NT | −2.37 [−4.92, −0.01] | +0.53 [−1.75, 2.74] | −1.01 [−3.24, 1.20] |
| FSh (unseen) | +1.21 [−0.88, 3.30] | **+4.11 [1.98, 6.30]** | **+2.77 [0.59, 5.09]** |
| DFD | **+0.75 [0.34, 1.17]** | **+1.11 [0.63, 1.59]** | **+1.70 [1.17, 2.22]** |
| UADFV | −0.15 [−1.54, 0.78] | −0.53 [−2.17, 0.36] | −0.11 [−0.83, 0.28] |

Reference rows (same replicates): Arch4C − λ=∞: ECE −6.80 [−7.42, −5.49], seen +0.54 [−0.12, 1.13], NT +1.91 [−0.39, 4.11],
FSh +1.28 [−0.73, 3.11], DFD +0.29 [−0.11, 0.70], UADFV −0.17 [−1.35, 0.64]. Arch4C − Arch1: ECE −9.75 [−10.38, −8.42], seen
+0.78 [0.12, 1.36], NT +2.97 [0.79, 4.94], FSh −0.08 [−1.82, 1.71], DFD +0.16 [−0.12, 0.44], UADFV −0.28 [−1.33, 0.25]. These
agree with EXP-M28/M32b.

**Pareto (descriptive, not tested):** no model with P ≤ 102,402 dominates Arch4C on seen AUC and ECE (seed means). LoRA-S is
more accurate but less calibrated. At 4× the parameters, LoRA-M (P = 395,266, one seed) has both higher seen AUC (+1.28) and
lower ECE (−0.66) than the Arch4C seed mean; its ECE lies within the Arch4C seed range (8.71 at seed 0), so this single run is
not evidence of a real calibration gain. Figure: `runs/m33b/pareto.png`.

#### Conclusions (EXP-M33)
1. At a matched ~100k budget, **Arch4C is better calibrated than LoRA, adapters and VPT-deep** (pre-registered C1 supported).
   The margin over LoRA is the smallest (−1.69, CI upper end −0.33), and the PEFT seed spreads are large (ECE std 2.6–3.9).
2. **Seen-generator accuracy is at parity** with the three PEFT methods (C2 not supported); "more accurate than PEFT" must not
   be claimed. LoRA-S is better on NT (CI just excludes 0).
3. Secondary: Arch4C has higher DFD AUC than all three PEFT methods and higher FaceShifter AUC than adapters and VPT-deep
   (CIs exclude 0); UADFV is at parity. These are secondary comparisons without multiplicity correction.
4. Disclosures stand: Arch4C's loss was selected with FF++ test NT (which favours Arch4C on NT, the one metric where LoRA wins);
   the PEFT methods got no method-specific tuning; M and L have one seed.
5. Feedback point 5 (PEFT Pareto part) is answered. Optional, not built: scoring the ~100k PEFT runs on the other external
   datasets (would be a separate GPU notebook).
6. Clarification (2026-12-16, docs sync): the seen-generator advantage over the LN + linear baselines that "excludes 0" is the
   LOGO 5-fold pooled result (EXP-M31 R4: +1.09 [0.53, 1.64] vs λ=∞, +0.90 [0.35, 1.50] vs Arch1). On the standard fold alone
   the M33b reference rows give +0.54 [−0.12, 1.13] vs λ=∞ (CI contains 0) and +0.78 [0.12, 1.36] vs Arch1. Earlier wording
   ("holds on all five LOGO training sets, CIs exclude 0") refers to point estimates per fold and the CI of the pooled mean.

---

## EXP-M34 — CPU clean-up diagnostics: full metrics, FakeAVCeleb breakdown, DF-40 overlap, M0 crop geometry

| Field | Value |
|---|---|
| Experiment ID | EXP-M34 (diagnostics on existing files; no training, no GPU, no model change) |
| Notebook | `M34.ipynb` (CPU) |
| Date built | 2026-12-15 (approved by the user as part of the plan "EXP-M33, then CPU clean-up") |
| Execution status | Built and dry-run 2026-12-15; **executed 2026-12-16** |
| Status-report checklist items | AP/EER export; M25b category/ethnicity fix; DF-40 overlap (limitation g); M0 crop geometry (limitation j) |

### Content (descriptive; no pre-registered decision)
- **A. Full metrics** for Arch4C (exact), λ=∞ and Arch1, seeds 0–2, from the M28a predictions: video and frame AUC, AP, EER,
  and accuracy / balanced accuracy / F1 / precision / recall / specificity at 0.5. FF++ test (seen combined and each generator),
  DFD and UADFV. AUC must reproduce each run's `results.json` within 0.05, otherwise the notebook stops.
- **B. FakeAVCeleb breakdown**, Arch4C from M29 (exact head), baselines from M25b. Fixes the M25b §8 bug: the category loop
  unpacked `(fam, lang)` but wrote the stale variable `cat`, so all rows got one category and the pivot raised
  `ValueError: Index contains duplicate entries`. Per-category AUC is redefined because each category holds one class under
  the visual labels: fake categories are scored against all real videos (plus TPR at 0.5); real categories report FPR at 0.5.
  Per-ethnicity AUC is computed within each ethnicity.
- **C. DF-40 vs FF++ overlap.** 64-bit difference hashes of all DF-40 and all FF++ crops; exact (distance 0) and near-duplicate
  (Hamming distance ≤ 3, fixed before running) matches, by split / class / generator; a search for FF++ fake ids (`ddd_ddd`)
  in DF-40 sample names. If anything is flagged, DF-40 AUC is recomputed without the flagged samples. Limitation: this finds
  re-used frames, not re-used identities.
- **D. M0 crop geometry.** Code reading (2026-12-15) explains the M0 §2.2 table: it called `frame_files(folder)` without the
  video id, so the 1280×720 / 656×480 sizes belong to frames of other videos in the flat folder. The extraction itself filters
  by video id and rescales the target's box when a fake's frame size differs (M0 `crop_manipulated`). M34 measures, for every
  video, frame size vs the target's stored box size, classified as same size / rescaled with the same aspect / aspect changed,
  and repeats the §2.2 example with the video-id filter.

### Results (executed 2026-12-16)

**A. Full metrics.** AUC reproduction OK (72 values, max |Δ| 0.005); metric self-test OK. Video level, seeds 0–2, mean ± std:

| Set | Model | AUC | AP | EER | F1@0.5 | bal-acc@0.5 |
|---|---|---|---|---|---|---|
| FF++ seen | Arch4C | 96.85 ± 0.11 | 99.25 ± 0.03 | 7.62 ± 0.41 | 94.76 ± 0.57 | 92.35 ± 1.00 |
| FF++ seen | λ=∞ | 96.31 ± 0.14 | 99.12 ± 0.04 | 9.70 ± 0.44 | 92.10 ± 1.12 | 90.54 ± 0.15 |
| FF++ seen | Arch1 | 96.07 ± 0.46 | 99.05 ± 0.12 | 9.70 ± 0.44 | 90.97 ± 1.57 | 90.42 ± 0.58 |
| FF++ NT | Arch4C | 89.42 ± 0.19 | 90.97 ± 0.13 | 16.43 ± 0.71 | 80.54 ± 1.80 | 82.62 ± 1.09 |
| FF++ NT | λ=∞ | 87.51 ± 0.37 | 88.69 ± 0.59 | 19.29 ± 0.71 | 68.76 ± 4.61 | 75.00 ± 2.34 |
| FF++ NT | Arch1 | 86.45 ± 1.24 | 87.59 ± 1.36 | 19.76 ± 1.09 | 63.24 ± 6.35 | 72.38 ± 3.08 |
| FF++ FSh | Arch4C | 92.01 ± 0.96 | 92.25 ± 0.69 | 15.24 ± 1.09 | 82.84 ± 3.97 | 84.40 ± 3.08 |
| FF++ FSh | λ=∞ | 90.73 ± 1.77 | 90.87 ± 1.61 | 18.33 ± 1.49 | 71.44 ± 4.46 | 76.67 ± 2.38 |
| FF++ FSh | Arch1 | 92.08 ± 0.76 | 92.23 ± 0.38 | 15.00 ± 0.71 | 70.20 ± 11.16 | 76.79 ± 6.84 |
| DFD | Arch4C | 96.65 ± 0.10 | 99.60 ± 0.01 | 9.36 ± 0.27 | 94.29 ± 0.29 | 90.99 ± 0.80 |
| UADFV | Arch4C | 99.26 ± 0.33 | 99.46 ± 0.19 | 2.04 ± 0.00 | 94.12 ± 0.92 | 93.88 ± 1.02 |

Per-generator DF/F2F/FS rows, frame-level metrics and the DFD/UADFV baseline rows are in `runs/m34/`. Descriptive reading: the
largest differences are at the fixed 0.5 threshold on the hard sets (NT, FSh), where Arch4C's bal-acc is 7.6–10.2 points higher than
both baselines with a smaller seed spread; this is consistent with its lower ECE (EXP-M28c/M33b). No CIs were computed here.

**B. FakeAVCeleb breakdown** (M25b §8 bug fixed; 10,851 FV-FA, 9,709 FV-RA, 500 RV-FA, 500 RV-RA videos). Overall video AUC
Arch4C 95.30, λ=∞ 95.97, Arch1 96.05 (agrees with EXP-M28: Arch4C − λ=∞ −0.75 [−0.98, −0.52]).

| Category | Metric | Arch4C | λ=∞ | Arch1 |
|---|---|---|---|---|
| FakeVideo-FakeAudio | AUC vs all real | 95.76 ± 0.30 | 96.39 ± 0.22 | 96.46 ± 0.08 |
| FakeVideo-FakeAudio | TPR@0.5 | 88.44 ± 2.69 | 86.11 ± 3.87 | 81.44 ± 6.31 |
| FakeVideo-RealAudio | AUC vs all real | 94.79 ± 0.38 | 95.50 ± 0.29 | 95.60 ± 0.03 |
| FakeVideo-RealAudio | TPR@0.5 | 85.59 ± 3.13 | 82.78 ± 4.34 | 77.49 ± 7.54 |
| RealVideo-FakeAudio | FPR@0.5 | 10.27 ± 3.50 | 7.00 ± 5.72 | 4.40 ± 5.02 |
| RealVideo-RealAudio | FPR@0.5 | 7.33 ± 2.80 | 4.80 ± 3.33 | 3.40 ± 4.33 |

Per-ethnicity video AUC (200 real videos per group): African 93.35 / 93.45 / 94.26; Asian (East) 93.35 / 95.05 / 94.85; Asian
(South) 97.32 / 97.74 / 97.88; Caucasian (American) 96.04 / 96.59 / 96.88; Caucasian (European) 96.19 / 96.83 / 96.76
(Arch4C / λ=∞ / Arch1). Arch4C is slightly lower in every group; the largest gap is East Asian (−1.70 vs λ=∞). The spread
across groups (93.35–97.32 for Arch4C) is larger than the spread across models. At 0.5, Arch4C flags more videos as fake
(higher TPR and higher FPR). No CIs; descriptive.

**C. DF-40 vs FF++ overlap** (64-bit dHash; all 192,000 FF++ crops and 7,963 DF-40 crops hashed, none unreadable).
- **Exact matches (distance 0): 441 of 7,963 DF-40 crops (5.5%)**; near-duplicates (≤ 3 bits): **3,987 (50.1%)**, across
  every generator and both classes (real test 1,640 of 2,988; fakes 83–171 of ~330 per generator).
- The nearest FF++ crop of most flagged samples is in the **FF++ train split** (e.g. 1,172 test reals, 67–155 test fakes per
  generator), i.e. frames close to ones the models were trained on.
- Listed examples: DF-40 `real_002_*`, `real_009_*`, `real_015_*` match FF++ `original/002`, `original/009`, `original/015` at
  distance 0–3, which indicates that DF-40's real videos are FF++ original videos with the same ids. Other matches at
  distance 2–3 point to unrelated FF++ videos (e.g. `real_009_037` → `Deepfakes/555_516`), so the ≤ 3-bit threshold also
  produces false positives; the 50% figure is an upper bound on frame re-use, the exact-match figure a lower bound.
- File-name id search: 2 hits (`real_003_000`, `real_964_174`); these are DF-40's own `real_<video>_<frame>` names matching the
  `ddd_ddd` pattern, not FF++ fake ids. The search is uninformative for DF-40's naming scheme.
- **Effect on results:** removing all 3,987 flagged samples changes DF-40 AUC from 92.33 → 92.99 (Arch4C), 92.34 → 93.05
  (λ=∞), 92.11 → 93.06 (Arch1). The three models stay within 0.07 of each other, so the overlap does **not** inflate DF-40
  AUC or change the model comparison.
- **Interpretation:** DF-40 (as used here) shares source videos with FF++, so it tests **new face-swap generators on FF++
  sources** (generator shift), not dataset shift. It should not be reported as an independent cross-dataset benchmark.
  (Whether the DF-40 fakes use FF++ target videos is not verified beyond the hashes.)

**D. M0 crop geometry.**
- D.2 repeats the M0 §2.2 example with the video-id filter: video 000 and 000_003 are 640×480 in all six categories, equal to
  the stored box frame size. **The M0 §2.2 size mismatch was a display bug** (frames of other videos), as found by code reading.
- D.1, every video: original, Deepfakes, FaceSwap, FaceShifter: 1,000 / 1,000 same size. **Face2Face and NeuralTextures:
  718 same size, 3 rescaled with the same aspect, 279 with a different frame width than the target** (e.g. 704 vs 720,
  832 vs 854, 1248 vs 1264; height unchanged). The narrower widths are multiples of 32, consistent with the F2F/NT pipelines
  writing frames at a width rounded to a multiple of 32. The same 279 target videos are affected in both generators.
- M0 rescales the target's box horizontally for these videos (crop_manipulated). If the F2F/NT frames were **cropped** rather
  than resized, the rescaled box is offset by at most about (box_w − frame_w)/2 ≈ 5–12 px; if resized, the box is correct.
  This was not determined. Real/fake crops of these 279 videos may therefore differ slightly in framing (≤ ~4% of the width).
- Implication (not tested): a small framing difference specific to F2F/NT fakes could act as a cue. NT is the hardest
  generator for every model (AUC 86–89), so it is not an easy shortcut, but it has not been measured.

### Conclusions (EXP-M34)
1. Status-report checklist items closed: AP/EER export (A), FakeAVCeleb category/ethnicity breakdown with the M25b bug fixed
   (B), DF-40 overlap measured (C, limitation g), M0 §2.2 discrepancy explained (D, limitation j).
2. Limitation g is **confirmed, not removed**: DF-40 shares source videos with FF++, so it measures generator shift; the
   overlap does not change the AUCs or the comparison.
3. Limitation j is **narrowed**: the M0 table was a display bug; a real, smaller geometry issue exists in 279 F2F/NT
   videos (frame width rounded down); its effect on the crops and on the results is open.
4. FakeAVCeleb: Arch4C is slightly lower than both baselines in every category and ethnicity (consistent with EXP-M28);
   more videos are flagged at 0.5 (higher TPR, higher FPR).

## EXP-M35 — CPU follow-up checks: F2F/NT geometry effect, resize vs crop, DF-40 real ids, external ECE

| Field | Value |
|---|---|
| Experiment ID | EXP-M35 (checks on existing files; no training, no GPU, no model change) |
| Notebook | `M35.ipynb` (CPU) |
| Date built | 2026-12-16 (approved by the user: "Yes, build M35") |
| Execution status | Built and dry-run on a synthetic tree 2026-12-16; **executed 2026-12-16** (results below) |
| Follows | EXP-M34 D (279 F2F/NT videos with a narrower frame), EXP-M34 C (DF-40 shares FF++ sources), EXP-M33 (ECE on FF++ only) |

### Clarification of EXP-M34 D (code reading, 2026-12-16)
M0 `crop_manipulated` scales the target's box by `sx = w / w_target` and `sy = h / h_target = 1`, so for the 279 videos the
fake crop box is **not square**; `save_crop` then resizes it to 224×224. If the fake frame is a **crop** of the original, the
face keeps its pixel size and the saved fake crop is therefore **stretched horizontally by about `w_target / w`
(2–4%)** as well as shifted; the EXP-M34 text mentions only the shift. If the fake frame is a **resize**, the crop is
correct apart from the rounding of the scaled box to integers (a stretch of about 1 px over the box width). The EXP-M34
text is left as it is; this note adds the stretch.

### Content and pre-registered reading (fixed before running)
- **A. Effect on scores.** FF++ test fakes are split by whether their target is one of the 279 affected targets
  (`runs/m34/m0_geometry_per_video.csv`); each subgroup is scored against all 140 real test videos. Models: Arch4C, λ=∞,
  Arch1 (M28a) and the PEFT S runs (M33a), seeds 0–2. Paired bootstrap, B = 1000, BOOT_SEED 0, stratified, seeds averaged.
  **Rule:** a geometry cue is indicated for F2F or NT if Δ = AUC(affected) − AUC(unaffected) has a 95% CI above 0 **and**
  the difference-in-differences against the same split of DF and FS (same targets, no frame-size change) has a CI above 0,
  for each of Arch4C, λ=∞ and Arch1. Otherwise: no evidence of a cue at this sample size (≈ 40 affected test videos per
  generator, so a null result is weak evidence). Arch4C − λ=∞ / − Arch1 / − PEFT-S on F2F and NT within each subgroup is
  also reported (does the NT gain come from the affected videos?).
- **B.1 Resize or crop (raw frames).** For every affected F2F/NT video, two frame keys: grey-level MAE between the fake
  frame and (i) the target original resized to width `w`, (ii) every horizontal crop of width `w`, with the face box
  (+ 8 px) masked. A video is *resize-like* if (i) is lower than every crop, *crop-like* otherwise. Control: 100 unaffected
  F2F videos (identity MAE: noise level and frame alignment).
- **B.2 Saved crops.** Each fake 224 crop is registered to the original crop with the same key: horizontal stretch
  s ∈ [0.94, 1.08] (step 0.0025), integer shift from phase correlation, s chosen by normalised correlation. A pair is
  *resize-consistent* or *crop-consistent* if s is within 0.0075 of the scale expected under that hypothesis, computed per
  pair from M0's integer box. **Validity gate:** B.2 is read only if ≥ 80% of the control pairs (100 unaffected F2F
  videos, DF videos of 100 affected targets) are *unchanged*; otherwise it is reported as inconclusive and B.1 stands
  alone. B.3 cross-tabulates B.1 and B.2 per video.
- **C. DF-40 real ids (descriptive).** The `<id>` in DF-40 `real_<id>_<frame>` is mapped to the FF++ split of the FF++
  original with that id; this is checked against M34's nearest-hash matches. DF-40 AUC (Arch4C from M29, baselines from
  M27b, sample level) is recomputed with reals restricted to each FF++ split, all fakes kept. DF-40 fake names are listed,
  not parsed.
- **D. ECE on DFD and UADFV (exploratory, not part of the EXP-M33 pre-registration).** Video-level ECE (15 bins), Brier
  score and mean P(fake) per class for every EXP-M33 model; FF++ ECE must reproduce M33b within 0.006 (otherwise the
  notebook stops). Paired class-stratified bootstrap of Arch4C − each model. No decision is attached.

### Dry run (synthetic tree, not evidence)
Synthetic 640×480 frames where half of the affected F2F/NT videos were made by cropping the original and half by
resizing it, cropped with M0's own box logic. B.1 and B.2 recovered the construction for all 70 synthetic videos (no
cross-misclassification); the control pairs passed the gate (100%). Two method changes were made during the dry run,
before any real data was seen: (1) the expected scale is computed per pair from the integer box (with a fixed
`w_target / w`, the rounding of small boxes was misread as a stretch); (2) the scale is chosen by normalised correlation
instead of the whitened phase-peak height (the peak height gave many unclassified pairs).

### Results (EXP-M35, executed 2026-12-16; from the notebook outputs)
Inputs: helper self-test passed; FF++ ECE reproduced M33b for all six models (D.1 gate).

**A. Affected vs unaffected videos (FF++ test).** 279 affected targets (F2F and NT identical); width ratio w/w_target
0.9412–0.9888 (median 0.9742). Test split: **43 affected / 97 unaffected** fakes per generator; 43 of 140 real test videos
are affected targets.

| Model | F2F Δ aff − unaff [CI] | F2F DiD vs DF/FS [CI] | NT Δ aff − unaff [CI] | NT DiD vs DF/FS [CI] |
|---|---|---|---|---|
| Arch4C | +1.01 [−0.17, 2.43] | +0.58 [−0.88, 2.11] | −4.78 [−12.05, 2.17] | −5.20 [−12.61, 1.78] |
| λ=∞ | +1.21 [0.03, 2.55] | +0.68 [−0.71, 2.17] | −4.16 [−10.97, 2.72] | −4.69 [−11.62, 2.25] |
| Arch1 | +0.84 [−0.16, 1.94] | +0.41 [−0.73, 1.58] | −3.91 [−12.22, 3.60] | −4.33 [−12.61, 3.07] |

- **Pre-registered reading: geometry cue NOT INDICATED for F2F or NT** (no model has both CIs above 0). The affected F2F
  fakes are slightly easier for every model (+0.8 to +1.2), but DF and FS videos of the same targets are too (+0.35 to
  +0.71), so the DiD is +0.4 to +0.7 with CIs containing 0: a target effect, not a geometry effect. Affected NT fakes are
  *harder* (−3.9 to −4.8, wide CIs). PEFT-S models: same pattern, no cue.
- **Arch4C's NT gain is not driven by the affected videos.** Arch4C − λ=∞ on NT: affected +1.48 [−1.96, 4.80],
  unaffected +2.10 [−0.14, 4.57], all +1.91 [−0.19, 4.17]. Arch4C − Arch1 on NT: affected +2.37 [−1.26, 6.44],
  **unaffected +3.24 [1.29, 5.45]**, all +2.97 [1.07, 5.15]. The NT gain over Arch1 holds on the clean videos.
  (The "all" CI vs λ=∞ differs slightly from EXP-M32's [−0.39, 4.11] because the replicates are drawn per subgroup here.)
- Against PEFT-S on NT: LoRA-S and VPT-S are better on the affected NT videos (−3.84 [−7.84, −0.04], −3.80 [−7.55, −0.34]),
  not on the unaffected ones; F2F differences are ≤ 0.54 in magnitude.

**B.1 Raw frames: the F2F/NT frames are centre crops, not resizes.** 1,316 frame pairs, no unexpected size.
- F2F: 278 of 279 videos crop-like, 0 resize-like, 1 mixed; NT: 278 / 0 / 1.
- Median MAE (grey levels): resize 13.55 vs best crop 4.17 (F2F); resize 12.07 vs best crop 1.82 (NT). Control (unaffected
  F2F, identity): median 1.28, 90th percentile 12.53; frame counts equal for 100% of control pairs.
- Best crop offset / (w_target − w): mean 0.502, median 0.5, i.e. **centred crops**.
- Consequence for M0 (by construction, given the crop): the saved fake crops of these 558 videos are horizontally stretched by
  `s_crop` (median 1.0265 in B.2, i.e. ≈ 2.7%; from the width ratios, 1.1–6.3%) and shifted by `(1 − sx)(cx − w_target/2)`
  frame pixels, which is small for centred faces.

**B.2 Saved crops: INCONCLUSIVE by the pre-registered gate.** Control pairs classified unchanged: **77% (< 80%)** —
DF of affected targets 191/200, unaffected F2F 118/200 (82 "other"; F2F alters the face, which the whole-crop
registration does not mask). Per the rule, B.2 is not used as evidence; B.1 stands alone. Descriptively (not evidence):
affected pairs 799 crop-consistent, 30 resize-consistent, 287 other; median ŝ = 1.0275 for both F2F and NT vs median
s_crop 1.0265 and s_resize 1.0003; no control pair was crop-consistent. B.3: of 556 crop-like videos, 248 are
crop-consistent in B.2, none resize-consistent; the rest are mixed/other.

**C. DF-40 real videos.** All 3,988 real crops have a parsed id; **399 real videos: 286 from FF++ train, 50 val, 63 test**
(DF-40 test: 216 / 37 / 47; DF-40 val: 70 / 13 / 16). Hash check: the nearest FF++ crop is from the same target (any
category) for 87% of exact matches (d = 0), 77% at d 1–3, 55% at d > 3; from `original/<same id>` for 41% / 31% / 19%
(F2F/NT fakes share the original's background, so a fake of the same target is often nearest). DF-40 AUC with reals
restricted by FF++ split (all fakes kept), Arch4C / λ=∞ / Arch1: all 92.33 / 92.34 / 92.11; train-id reals 92.39 / 92.29 /
92.17; val 92.13 / 92.88 / 92.55; **test-id reals (629 crops) 92.22 / 92.17 / 91.48**. Seeing the real videos in training
does not inflate DF-40 AUC, and the model comparison does not change. Observation (not parsed or verified): DF-40 fake names
look like `<generator><target>_<source><frame>`, e.g. `faceswap002_006…`, and 002_006 is an FF++ pair, so DF-40 fakes
appear to be built on FF++ pairs as well.

**D. ECE on DFD and UADFV (exploratory).** Arch4C / λ=∞ / Arch1 reproduce EXP-M28c R3 (DFD 13.01 / 10.74 / 16.07; UADFV
20.38 / 13.19 / 11.10). New: the PEFT runs.
- DFD: Arch4C (13.01) is **higher** than λ=∞ (+2.27 [1.84, 2.67]) and LoRA-S (+2.19 [1.74, 2.66]), equal to Adapter-S
  (+0.02 [−0.46, 0.56]), lower than Arch1, VPT-S and every M/L run (−2.39 to −7.69, CIs below 0).
- UADFV: Arch4C (20.38) is **higher than every model** (+6.97 to +14.19, all CIs above 0).
- Mean P(fake) of real videos: Arch4C 0.29 (FF++), 0.32 (DFD), 0.37 (UADFV) vs 0.10–0.29 for every other model: Arch4C
  scores real videos as more fake, which drives its external ECE on these two datasets (consistent with its higher
  FakeAVCeleb FPR in EXP-M34 B).
- PEFT larger budgets: better FF++ ECE (LoRA-M 9.64) but worse DFD ECE (17.5–20.7) than S.
- Scope: the pre-registered external calibration measure (EXP-M28c) is the mean over 8 external datasets; the PEFT runs were
  scored on DFD and UADFV only, so **the external calibration comparison with PEFT is incomplete** (6 datasets missing).

### Conclusions (EXP-M35)
1. **Limitation j is now characterised:** the 279 F2F/NT videos with a narrower frame are centre crops of the original
   (B.1, 278/279 per generator); M0's width-only box scaling therefore stretched those fake crops horizontally by ≈ 1–6%
   (median ≈ 2.7%). This is a real data-preparation defect affecting 558 of 6,000 FF++ videos (43 of 140 test videos per
   generator for F2F and NT).
2. **No measurable effect on the results:** the pre-registered cue test is negative for F2F and NT and for all models;
   Arch4C's NT gain over Arch1 holds on the unaffected videos (+3.24 [1.29, 5.45]). The test cannot exclude a small cue
   (≈ 40 videos per group); a direct test would re-crop the affected test videos correctly and re-score them (GPU inference).
3. Limitation g is narrowed further: DF-40's real videos are FF++ originals, mostly from FF++ train (286/399), but restricting
   to FF++-test reals leaves DF-40 AUC unchanged (≤ 0.63 change, comparison unchanged).
4. Calibration claim scope: Arch4C's ECE advantage over PEFT is **in-domain (FF++)**; on DFD it is mixed and on UADFV
   Arch4C is the worst-calibrated model, because it scores real videos higher. Any calibration headline must say
   "in-domain", and the 8-dataset external comparison with the PEFT runs has not been made.

## EXP-M36 — External calibration of the PEFT runs (8 datasets) and corrected re-crop test

| Field | Value |
|---|---|
| Experiment ID | EXP-M36 (GPU inference only; no training, no weight change) |
| Notebooks | `M36a.ipynb` (GPU scoring, gates); `M36b.ipynb` (CPU analysis, decisions; built after M36a has run) |
| Date built | M36a 2026-12-16 (approved by the user: "Build M36 first") |
| Execution status | M36a built 2026-12-16; CPU logic unit-tested locally (frame cap, M0 box, corrected box). **M36a executed 2026-12-16 on CDAC, gates G1–G3 passed** (see "M36a execution" below). M36b built 2026-12-16, dry-run on synthetic data; **M36b executed 2026-12-16** (results below) |
| Follows | EXP-M35 D (PEFT external ECE on 2 of 8 datasets only), EXP-M35 B.1 (affected F2F/NT frames are centre crops) |

### Part 1 — PEFT runs on the 6 remaining external datasets
- Models: the 15 EXP-M33 runs (LoRA / adapter / VPT-deep; S × seeds 0–2, M and L × seed 0), rebuilt from `final_theta.pt`.
- Datasets: Celeb-DF (official 518), WildDeepfake, PolyGlotFake, FakeAVCeleb, OpenForensics, DF-40, using the rows of M29's
  Arch4C predictions. **PolyGlotFake and FakeAVCeleb: at most 8 evenly spaced frames per video** (by frame order), the same
  rows for every model including Arch4C, λ=∞ and Arch1 (re-aggregated from their existing frame predictions). Reason:
  ~3 h instead of ~9 h of GPU time. The cap's effect is reported by comparing the baselines' capped and full values.
- Gate G1: every rebuilt run reproduces its own M33a FF++ test and UADFV predictions (|Δ video AUC| ≤ 0.05), else stop.

### Part 2 — corrected re-crop of the affected test videos
- The 86 affected F2F/NT test videos (43 each) are re-cropped from `frames_all` with the target box shifted by the B.1 crop
  offset (same square size; shifted back inside the frame if needed), and scored with Arch4C (exact), λ=∞, Arch1 and the
  PEFT-S runs, together with their existing M0 crops.
- Gate G2: the re-implemented M0 crop reproduces the existing crops (mean |Δ| ≤ 0.5 grey levels per crop). Gate G3: scores
  of the M0 crops reproduce the M28a / M33a FF++ test predictions (max |Δ frame prob| ≤ 0.01).

### Pre-registered decisions (fixed before running; evaluated in M36b)
- **C3 (external calibration vs PEFT at ~100k):** mean video-level ECE (15 bins) over the 8 external datasets (DFD, UADFV,
  Celeb-DF 518, WildDeepfake, PolyGlotFake*, FakeAVCeleb*, OpenForensics, DF-40; * capped rows), seeds averaged.
  **Supported** only if mean ECE(Arch4C) − mean ECE(method) < 0 with the 95% CI below 0 for each of LoRA-S, Adapter-S and
  VPT-deep-S. Bootstrap: per dataset, units resampled with replacement stratified by class, B = 1000, BOOT_SEED 0, same
  replicates for every model and seed; per replicate the 8 dataset ECEs are averaged. Not supported → the calibration
  claim stays "in-domain (FF++)" and the external comparison with PEFT is reported as it comes out.
- Secondary (reported, no decision): per-dataset ECE differences with CIs; mean external AUC difference with CI; Brier;
  M and L budgets (one seed, descriptive); Arch4C − λ=∞ and − Arch1 on the same rows.
- **R (geometry cue, direct test):** for F2F and NT separately, Δ_R = video AUC(corrected affected fakes vs the 140 real
  test videos) − video AUC(M0 affected fakes vs the same reals), seeds averaged, paired bootstrap over videos (reals and
  affected fakes resampled), B = 1000, BOOT_SEED 0. **A cue is indicated** for a generator if Δ_R < 0 with the CI below 0
  for each of Arch4C, λ=∞ and Arch1 (correcting the stretch makes the fakes harder to detect). Mean P(fake) change and the
  PEFT-S runs are reported as secondary. Caveat fixed in advance: the models were trained on stretched F2F/NT fakes, so a
  drop could also reflect a small train/test mismatch; no drop means the stretch is not used.

### M36a execution (2026-12-16, executed notebook committed by the user)
- Environment: A100-SXM4-40GB, torch 2.6.0+cu124, open_clip 3.3.0, OpenCV 5.0.0, pandas 2.3.3.
- §7.1 first failed (`StopIteration`): seed-0 λ=∞ / Arch1 checkpoints exist only in `runs/m4` (M20 reused them from M4).
  Fixed with M28a's lookup order (M20, then M4); the executed run loaded `m4/gbla_{laminf,lam0.01}_ViT-L-14_seed0/last.pt`
  for seed 0 and `m20/…/last.pt` for seeds 1–2, Arch4C from `m18/…/last.pt`. A `print("hello")` line in §4.1 (not in the
  built notebook) is visible in the executed copy; it has no effect on results.
- §5 printed "all predictions exist — skip" for all 6 datasets: the PEFT prediction files were written by the earlier
  session that stopped at §7.1 (same code); the committed notebook therefore shows no timing for Part 1.
- Rows scored per PEFT run: Celeb-DF 16,399 (518 videos), WildDeepfake 5,127 (174), PolyGlotFake 114,933 of 459,687
  (14,367 videos, cap 8), FakeAVCeleb 172,480 of 689,893 (21,560, cap 8), OpenForensics 48,609, DF-40 7,963; no unit dropped.
- **G1 passed:** all 15 rebuilt runs reproduce their M33a FF++ test and UADFV predictions (max |Δ frame prob| 0.0,
  max |Δ video AUC| 0.0).
- **G2 passed:** 2,752 crops of the 86 affected videos (43 F2F, 43 NT); re-implemented M0 crops identical to the existing
  ones in 100%; all offsets from M35 B.1; no corrected box needed shifting inside the frame. Descriptive scale check: median
  horizontal scale vs the original's crop 1.0275 for M0 crops, 1.0 for corrected crops (both generators).
- **G3 passed:** max |Δ frame prob| between M0-crop scores and the M28a / M33a references 2.7e-7.
- Descriptive only (decision in M36b): mean frame P(fake) over the 2,752 affected crops is lower on the corrected crops for
  all 18 model × seed sets (by 0.005–0.012).
- M36b (CPU) built 2026-12-16 to evaluate C3 and R exactly as pre-registered; dry-run end to end on a synthetic tree. Choices
  fixed in M36b before execution (not spelled out above): one bootstrap generator (BOOT_SEED 0) drawn in the dataset order
  DFD, UADFV, Celeb-DF, WildDeepfake, PolyGlotFake, FakeAVCeleb, OpenForensics, DF-40 (reals before fakes); for R one
  generator drawn F2F then NT. Consistency check: M36b must reproduce the M35 D DFD/UADFV ECE of every run exactly.

### Results (EXP-M36, from the executed M36b, committed by the user)
Checks: units and labels identical across all 24 prediction sets in every dataset; M35 D DFD/UADFV ECE reproduced for all
48 runs (max |Δ| 3.6e-15). Units: DFD 3,431 (363 real), UADFV 98 (49), Celeb-DF 518 (178), WildDeepfake 174 (93),
PolyGlotFake 14,367 (762), FakeAVCeleb 21,560 (1,000), OpenForensics 48,609 (24,489), DF-40 7,963 (3,988).

**C3 — NOT SUPPORTED.** Mean video-level ECE over the 8 external datasets (seeds averaged):

| Comparison | Arch4C | Other | Δ | 95% CI | Reading |
|---|---|---|---|---|---|
| Arch4C − LoRA-S (decision) | 14.38 | 14.13 | +0.25 | [−0.35, 0.81] | no difference shown |
| Arch4C − Adapter-S (decision) | 14.38 | 16.17 | −1.78 | [−2.37, −1.20] | Arch4C lower |
| Arch4C − VPT-deep-S (decision) | 14.38 | 17.60 | −3.22 | [−3.98, −2.81] | Arch4C lower |
| Arch4C − λ=∞ | 14.38 | 14.79 | −0.40 | [−0.92, −0.07] | Arch4C lower |
| Arch4C − Arch1 | 14.38 | 16.55 | −2.17 | [−2.73, −1.84] | Arch4C lower |
| Arch4C − LoRA-M / Adapter-M (1 seed) | 14.38 | 13.89 / 14.02 | +0.50 / +0.37 | [−0.27, 1.08] / [−0.30, 1.00] | no difference shown |
| Arch4C − LoRA-L / Adapter-L / VPT-M / VPT-L (1 seed) | 14.38 | 16.42 / 15.30 / 16.67 / 17.81 | −2.04 / −0.92 / −2.29 / −3.42 | all CIs below 0 | Arch4C lower |

The rule needed all three S comparisons below 0; LoRA-S is not (point estimate favours LoRA-S).

Secondary (no decision):
- Per-dataset ECE is heterogeneous. Arch4C is far better on PolyGlotFake (25.06 vs 27.25–41.65 for every other model) and
  OpenForensics (3.89 vs 8.95–24.51), and the worst of all 12 models on UADFV (20.38 vs 6.19–13.41). vs LoRA-S: Arch4C
  lower on WildDeepfake, PolyGlotFake, OpenForensics; higher on DFD, UADFV, FakeAVCeleb, DF-40; Celeb-DF CI includes 0.
- Mean P(fake) on real units: Arch4C 0.36 averaged over the 8 datasets, the highest of the 12 models (others 0.21–0.31).
  Arch4C's probabilities lean towards "fake" on external data, which helps ECE on fake-majority sets and hurts it on
  well-separated balanced sets (UADFV). Mean ECE over datasets of different class balance mixes these effects.
- Mean Brier (8): Arch4C 11.67, lowest point value of the 12 models; lower than λ=∞ (−0.66 [−0.87, −0.47]), Arch1
  (−1.78), LoRA-S (−0.39 [−0.69, −0.08]), Adapter-S (−1.61), VPT-deep-S (−2.94), all CIs below 0; vs LoRA-M −0.30
  [−0.69, 0.08] and Adapter-M −0.07 [−0.43, 0.30] no difference shown.
- Mean AUC (8): Arch4C 91.72; λ=∞ 91.73 (Δ −0.01 [−0.33, 0.32]); Arch1 92.14 (−0.43 [−0.74, −0.11]); LoRA-S 92.17
  (−0.45 [−0.90, −0.05]); Adapter-S 91.07 (+0.65 [0.20, 1.13]); VPT-deep-S 90.56 (+1.16 [0.66, 1.64]); M budgets
  92.03 / 91.99 / 91.24; L budgets 90.63 / 90.50 / 89.61.
- Frame cap (baselines, capped vs all rows): ECE changes ≤ 0.76, AUC ≤ 0.47; the order of Arch4C, λ=∞, Arch1 is unchanged.

**R — NOT INDICATED for F2F or NT.** Δ_R = AUC(corrected) − AUC(M0 crops), affected fakes vs the 140 test reals:

| | Arch4C | λ=∞ | Arch1 | LoRA-S | Adapter-S | VPT-deep-S |
|---|---|---|---|---|---|---|
| F2F (43) | −0.04 [−0.16, 0.02] | −0.08 [−0.20, 0.00] | −0.06 [−0.22, 0.06] | −0.02 [−0.08, 0.00] | −0.01 [−0.07, 0.04] | −0.06 [−0.16, 0.00] |
| NT (43) | −0.73 [−1.93, 0.20] | −0.50 [−1.36, 0.19] | −0.73 [−1.67, 0.24] | −0.55 [−0.93, −0.18] | −0.55 [−1.09, −0.09] | −0.41 [−0.93, 0.11] |

AUC on M0 crops: F2F 99.35–99.83 (near ceiling); NT 83.74–89.96. Mean P(fake) of the affected fakes falls slightly on the
corrected crops for every model (−0.005 to −0.013; CI below 0 for all except λ=∞ on NT).

### Conclusions (EXP-M36)
1. **External calibration vs PEFT is not a headline.** At ~100k parameters Arch4C is better calibrated externally than
   Adapter-S and VPT-deep-S and the two full-LN baselines, but not than LoRA-S (or LoRA-M / Adapter-M). The calibration claim
   stays as pre-registered: **in-domain (FF++)**; externally Arch4C is "among the best-calibrated, not uniquely so".
2. Per-dataset ECE differences are large and of both signs; they track Arch4C's higher P(fake) on real data (a bias/prior
   effect), not a uniform calibration advantage. This should be stated whenever external ECE is reported.
3. Mean Brier favours Arch4C against every S-budget model and both baselines; this is a secondary, not pre-registered
   result and may be reported only as such.
4. **The M0 crop stretch is not a usable cue** at the pre-registered level. Correcting it lowers fake scores slightly and
   consistently (and lowers NT AUC by ~0.5–0.7 with CIs including 0 for the decision models), so a weak dependency cannot
   be excluded; by the pre-registered caveat it could also be the train/test mismatch. Because the NT change is similar for
   Arch4C and Arch1 (−0.73 each), it does not explain the Arch4C − Arch1 NT gain (EXP-M35 A). Disclose the defect and this
   test in the paper.
