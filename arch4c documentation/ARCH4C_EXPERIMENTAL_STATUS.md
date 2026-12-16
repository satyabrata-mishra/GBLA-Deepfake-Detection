# Arch4C — Experimental Status Report

**Rule:** Only metrics present in repository artifacts or notebook outputs are listed. Nothing is imputed.

Artifacts: `runs/paper_tables/*.csv|json`, `M18`/`M19`/`M20`/`M21` lineage, `M22a`/`M22b`/`M22c` notebook outputs (Celeb-DF),
`M23b`–`M27b` (external datasets), `M28a`/`M28b`/`M28c`/`M29` (post-lock evaluation), `M30a`–`M30c` (label smoothing),
`M31a`–`M31c` (LOGO), `M32a`–`M32b` (component ablations), `M33a`–`M33b` (PEFT Pareto), `M34` (CPU diagnostics), `M35` (CPU follow-up checks), `M36a`–`M36b` (PEFT external
calibration, corrected re-crop test); see `ARCH4C_EXPERIMENT_LOG.md`.

> **Amendment 2026-12-11.** Every reported Arch4C number now uses the **exact** training-set prototypes (EXP-M29).
> M18 reports FF++/DFD/UADFV with exact prototypes, but `last.pt` keeps the EMA prototypes, so M22b–M27b had scored the
> external datasets with the EMA head. Section 6 below is kept unchanged as the historical EMA record. The reported external
> numbers are in §6b, calibration is in §6c and the mechanism results are in §6d. Sections 1–5 (FF++/DFD/UADFV, M18) were
> already exact-head and are unchanged (reproduced to ≤ 0.005 AUC in M28a).

> **Amendment 2026-12-14 (EXP-M30, EXP-M31).** New sections: §6e covers the label-smoothing baseline and §6f covers
> leave-one-generator-out. Summary:
> 1. **Label smoothing (EXP-M30; λ=∞ with ε = 0.1 / 0.2, 3 seeds):**
>    - Raw label smoothing makes external calibration worse: mean ECE is 16.60 / 19.01, against 14.80 for λ=∞ and 14.42 for Arch4C.
>    - In-domain, Arch4C's FF++ test ECE is 8.7–9.7 points lower, and the CIs exclude 0.
>    - The pre-registered claim failed narrowly: LS ε = 0.2 followed by video temperature scaling reaches an external ECE of 14.20, against 14.42 for raw Arch4C.
>    - Wording: Arch4C's external calibration is *better than raw LS and comparable to LS + post-hoc TS*.
> 2. **Leave-one-generator-out (EXP-M31; 5 folds × 3 seeds × 3 models):**
>    - Held-out video AUC (mean over folds): Arch4C 87.29±0.68, λ=∞ 87.39±0.29, Arch1 87.94±0.14.
>    - Paired bootstrap Δ: −0.10 [−1.24, 1.02] vs λ=∞ and −0.65 [−1.73, 0.50] vs Arch1. This is **parity**, so the pre-registered claim is not supported.
>    - Held-out NT: 61.29, against 63.79 and 62.90 (not significant).
>    - Seen-generator AUC is higher on all five training sets: +1.09 [0.53, 1.64] and +0.90 [0.35, 1.50].
> 3. **Exploratory (EXP-M31, not pre-registered):**
>    - Held-out ECE is 16.0, against 18.8 / 19.4. The result depends on the fold: it is worse on FS and DF.
>    - An unseen NT lands near the real side of the score direction for all three models (relative position ≈ 0.1). LOGO behaviour is therefore set by the shared LN-tuned CLIP feature space, not by the Arch4C head or loss.
>
> **Resulting framing:** Arch4C's supported contributions are in-domain accuracy (robust across training sets) and calibration.
> Claims of cross-generator or cross-dataset superiority are not supported.

> **Amendment 2026-12-15 (new §6g; EXP-M32 component ablations; architecture and locked recipe unchanged. New training runs: two
> ablation variants of the locked recipe × 3 seeds, standard fold).**
> 1. **Pre-registered (FF++ test NT video AUC, paired video bootstrap, B = 1000, seeds averaged):**
>    - Fixed prototype direction replaced by a learned unit direction (M32-LIN): Arch4C − LIN = −0.18 [−1.55, 1.13].
>    - Per-generator (m_g, ρ_g) replaced by one shared pair (M32-SHR): Arch4C − SHR = +0.26 [−0.11, 0.70].
>    - **Neither component is shown to be necessary for the NT AUC**; both are design choices with respect to AUC.
> 2. **Secondary (pre-registered, not part of the rule):**
>    - **The fixed prototype direction produces Arch4C's in-domain calibration.** FF++ test ECE is 10.30 for Arch4C and 18.38
>      with a learned direction (Δ −8.08 [−8.56, −6.87]), the level of λ=∞ (17.10). LIN also loses FSh AUC (Δ +1.53 [0.32, 2.82]).
>    - The shared pair costs a little calibration (ECE 11.64; Δ −1.34 [−1.80, −0.62]) and nothing measurable on AUC.
> 3. **Correction to the NT-gain statement (exploratory; same video bootstrap, not pre-registered for this comparison):**
>    - Arch4C − λ=∞ on NT = +1.91 [−0.39, 4.11]; the CI contains 0. Arch4C − Arch1 = +2.97 [0.79, 4.94].
>    - The seed-level figures (89.42 ± 0.19 vs 87.51 ± 0.37) do not include test-set sampling. The NT gain over λ=∞ is
>      therefore stated as *consistent across seeds, with a test-set CI that includes 0*; it is significant only against Arch1.
>
> **Resulting framing:** the supported contributions are calibration (now attributed to the fixed prototype direction) and
> seen-generator accuracy (higher on all five LOGO training sets, CIs exclude 0). The NT gain is significant against Arch1 only.

> **Amendment 2026-12-16 (new §6h–§6i; EXP-M33 PEFT Pareto and EXP-M34 CPU diagnostics; architecture and locked recipe
> unchanged. New training runs: 15 PEFT baselines — LoRA, adapters, VPT-deep — none of Arch4C).**
> 1. **PEFT at a matched budget (EXP-M33, pre-registered; ~100k parameters: PEFT P = 100,354, Arch4C 102,402; paired video
>    bootstrap, B = 1000, seeds averaged).** All PEFT models use the λ=∞ recipe with frozen LayerNorms and no per-method tuning.
>    - **C1 calibration — supported.** FF++ test video ECE: Arch4C 10.30, LoRA 11.99, adapters 14.22, VPT-deep 16.64;
>      Δ = −1.69 [−2.50, −0.33], −3.93 [−4.69, −2.52], −6.34 [−7.08, −4.85].
>    - **C2 seen-generator accuracy — not supported (parity).** Δ seen AUC = −0.61 [−1.34, 0.11] (LoRA), +0.11 [−0.50, 0.78]
>      (adapters), −0.25 [−0.90, 0.37] (VPT-deep). LoRA has the higher point estimate.
>    - Secondary (no multiplicity correction): Arch4C is higher on DFD than all three (+0.75 to +1.70, CIs exclude 0) and on
>      FaceShifter than adapters (+4.11 [1.98, 6.30]) and VPT-deep (+2.77 [0.59, 5.09]); LoRA is higher on NT
>      (Δ −2.37 [−4.92, −0.01]). No model with P ≤ 102,402 is better than Arch4C on both seen AUC and ECE; LoRA at
>      4× the parameters (one seed) is.
>    - Clarification of the seen-generator claim: the CI that excludes 0 is the **LOGO 5-fold pooled** one (+1.09 [0.53, 1.64]
>      vs λ=∞, EXP-M31). On the standard fold alone, Arch4C − λ=∞ = +0.54 [−0.12, 1.13] (CI contains 0) and Arch4C − Arch1 =
>      +0.78 [0.12, 1.36] (EXP-M33 reference rows).
> 2. **Diagnostics (EXP-M34, descriptive).**
>    - **DF-40 shares source videos with FF++** (limitation g confirmed): 441 exact and up to 3,987 near-duplicate crops of
>      7,963, mostly matching FF++ *train* frames; DF-40 real videos match FF++ originals with the same id. Removing all flagged
>      samples moves DF-40 AUC from ≈92.3 to ≈93.0 for every model, without changing the comparison. DF-40 is therefore
>      reported as *new generators on FF++ sources* (generator shift), not as an independent dataset.
>    - **M0 crop geometry** (limitation j narrowed): the M0 example table was a display bug (all six example frames are 640×480).
>      A real but smaller issue: in 279 Face2Face and NeuralTextures videos the frames are up to ~4% narrower than the
>      target's and the boxes were rescaled; whether this affects the crops or the results is not measured.
>    - **FakeAVCeleb breakdown** (limitation e resolved): Arch4C is slightly lower than both baselines in every category and
>      ethnicity (largest gap East Asian, 93.35 vs 95.05 for λ=∞); at 0.5 it flags more videos as fake (TPR 85–88% vs 77–86%,
>      FPR on real videos 7–10% vs 3–7%).
>    - **AP / EER / threshold metrics** exported for FF++, DFD and UADFV. At 0.5, Arch4C's balanced accuracy on NT and FSh is
>      7.6–10.2 points above both baselines with a smaller seed spread (descriptive, no CIs).
>
> **Resulting framing:** the best-supported contribution is **in-domain calibration at ~100k parameters** — better than the LN +
> linear baselines, LoRA, adapters and VPT-deep at a matched budget (comparable to label smoothing + post-hoc TS), and attributed
> to the fixed prototype direction. Seen-generator accuracy is above the LN + linear baselines on the LOGO pooled test but at
> parity with PEFT. Cross-generator and cross-dataset superiority are not claimed.

> **Amendment 2026-12-16 (b) (new §6j–§6k; EXP-M35 CPU follow-up checks and EXP-M36 PEFT external calibration + corrected
> re-crop test; no training, architecture and locked recipe unchanged).**
> 1. **External calibration vs PEFT (EXP-M36, pre-registered C3) — not supported.** Mean video ECE over the 8 external
>    datasets (PolyGlotFake and FakeAVCeleb capped at 8 frames per video for every model; seeds averaged): Arch4C 14.38,
>    LoRA-S 14.13, Adapter-S 16.17, VPT-deep-S 17.60, λ=∞ 14.79, Arch1 16.55. Arch4C − LoRA-S +0.25 [−0.35, 0.81] (no
>    difference); − Adapter-S −1.78 [−2.37, −1.20]; − VPT-deep-S −3.22 [−3.98, −2.81]. LoRA-M (13.89) and Adapter-M (14.02),
>    one seed, are also level with Arch4C.
>    - Per-dataset ECE differences are large and of both signs: Arch4C is the best of 12 models on PolyGlotFake (25.06) and
>      OpenForensics (3.89) and the worst on UADFV (20.38). Arch4C gives real videos the highest mean P(fake) of all models
>      (0.36 averaged over the 8 datasets vs 0.21–0.31), which lowers ECE on fake-majority datasets and raises it on balanced,
>      well-separated ones. External ECE must be reported with this caveat.
>    - Secondary (not pre-registered): mean Brier (8) Arch4C 11.67, the lowest point value of the 12 models, CIs below 0 vs
>      every S-budget model and both baselines (vs LoRA-S −0.39 [−0.69, −0.08]); mean AUC (8) 91.72, level with λ=∞ (91.73),
>      below Arch1 (−0.43 [−0.74, −0.11]) and LoRA-S (−0.45 [−0.90, −0.05]), above Adapter-S (+0.65) and VPT-deep-S (+1.16).
> 2. **M0 crop defect (EXP-M35 B.1, EXP-M36 R).** The 279 narrower F2F/NT frames are **centre crops** of the original (278/279
>    videos per generator), so M0's width-only box scaling stretched those fake crops horizontally by ≈ 1–6% (median ≈ 2.7%):
>    558 of 6,000 FF++ videos, 43 of 140 test videos per generator. Re-cropping them correctly and re-scoring (EXP-M36 R)
>    changes AUC vs the 140 test reals by −0.04 to −0.08 (F2F) and −0.50 to −0.73 (NT) for Arch4C, λ=∞ and Arch1, all CIs
>    containing 0: **no geometry cue** (pre-registered). Fake scores fall slightly on the corrected crops (−0.005 to −0.013), so
>    a weak dependency cannot be excluded. Arch4C's NT gain over Arch1 holds on the unaffected videos (+3.24 [1.29, 5.45],
>    EXP-M35 A) and the NT change is the same for both (−0.73), so the defect does not explain it.
> 3. **DF-40 real videos (EXP-M35 C):** 399 real videos = FF++ originals (286 train, 50 val, 63 test). Restricting the reals to
>    FF++-test ids leaves DF-40 AUC at 92.22 / 92.17 / 91.48 (Arch4C / λ=∞ / Arch1) vs 92.33 / 92.34 / 92.11 with all reals.
>
> **Resulting framing:** in-domain (FF++) calibration at ~100k parameters remains the best-supported contribution. Externally
> Arch4C is among the best-calibrated models (better than adapters, VPT-deep and the LN + linear baselines, level with LoRA),
> not uniquely so; accuracy is at parity. The M0 crop defect must be disclosed together with the EXP-M36 re-crop test.

---

## 1. Locked configuration (frozen)

From `locked_recipe.json` / `M18.ipynb`:

| Item | Value |
|---|---|
| Architecture | Arch4C |
| Loss | `PSC_BGTC`: \(\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathrm{PSC}+\kappa_{\mathrm{BGTC}}\mathrm{BGTC}\) |
| \(\kappa_{\mathrm{PSC}},\kappa_{\mathrm{BGTC}}\) | 0.1, 0.5 |
| \(\alpha,\gamma,\varepsilon\) | 0.5, 0.0, 0.1 |
| \(\lambda,\beta,w_a,w_u\) | 0.01, 1.0, 0.1, 0.5 |
| Deployed trainable \(P\) | **102402** |
| Backbone | OpenCLIP `ViT-L-14` / `openai` |
| Epochs / batch / LR | 10 / 128 / cosine \(3\times10^{-4}\to10^{-5}\), warmup 1 ep |
| Seeds | 0, 1, 2 (seed0 results may be sourced from M17) |
| Train generators | DF, F2F, FS, NT (FaceShifter unseen in-domain) |

Gate: NT ≥ 81.21 (A0), DFD ≥ 95.5.

---

## 2. Parameter efficiency (verified)

| Model | Deployed trainable | Notes |
|---|---:|---|
| A0 SB-LN + linear | 36418 | Gate reference (seed0) |
| Arch1 GBLA λ=0.01 | 104450 | LN + linear |
| full LN λ=∞ | 104450 | LN + linear |
| **Arch4C PSC_BGTC** | **102402** | LN + \(b,\rho\); private discarded |

Train-time Arch4C also stores 8 private scalars ⇒ 102410 optimized slots; not shipped at deploy.

---

## 3. Main comparison — video AUC (mean±std)

Source: `runs/paper_tables/main_comparison.csv`

| Model | \(P\) | Seen | NT | FSh | DFD | UADFV | n |
|---|---:|---|---|---|---|---|---:|
| A0 SB-LN+linear | 36418 | 94.54 | 81.21 | 92.25 | 95.15 | — | 1 |
| full LN λ=∞ | 104450 | 96.31±0.14 | 87.51±0.37 | 90.73±1.77 | 96.36±0.32 | 99.43±0.05 | 3 |
| Arch1 GBLA λ=0.01 | 104450 | 96.07±0.46 | 86.45±1.24 | 92.08±0.76 | 96.48±0.20 | 99.54±0.18 | 3 |
| **Arch4C PSC_BGTC** | **102402** | **96.85±0.11** | **89.42±0.19** | 92.00±0.96 | **96.65±0.10** | 99.26±0.33 | 3 |

**Reading:** Arch4C leads **seen** and **NT** with tight variance; **DFD** slightly above Arch1 mean; **FSh** statistically tied/noisy vs Arch1; **UADFV** slightly below Arch1/λ=∞ (all saturated ~99).

---

## 4. Loss ablation — Arch4C (mean±std, n=3)

Source: `loss_ablation.csv`

| loss_id | Seen | NT | FSh | DFD | UADFV | Locked? |
|---|---|---|---|---|---|---|
| L0 | 96.21±0.10 | 86.65±0.64 | 92.77±0.09 | 96.40±0.11 | 99.44±0.21 | no |
| PSC | 96.37±0.19 | 87.34±0.94 | 92.64±0.38 | 96.52±0.01 | 99.25±0.30 | no |
| BGTC | 96.82±0.18 | 89.20±0.49 | 91.99±1.26 | 96.46±0.23 | 99.33±0.37 | no |
| **PSC_BGTC** | **96.85±0.11** | **89.42±0.19** | 92.00±0.96 | **96.65±0.10** | 99.26±0.33 | **yes** |

Lock rule outcome: PSC_BGTC passes gate and improves (NT, DFD) vs singles.

---

## 5. Per-seed locked Arch4C (video AUC)

Source: `per_seed_all.csv` rows `Arch4C_ablation,PSC_BGTC,*`

| Seed | Seen | DF | F2F | FS | NT | FSh | DFD | UADFV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96.72 | 99.55 | 98.59 | 99.47 | 89.27 | 92.59 | 96.54 | 99.58 |
| 1 | 96.88 | 99.56 | 98.87 | 99.74 | 89.36 | 90.89 | 96.66 | 98.92 |
| 2 | 96.94 | 99.63 | 98.84 | 99.65 | 89.64 | 92.53 | 96.74 | 99.29 |

Checkpoints (cluster): `runs/m18/m18_PSC_BGTC_ViT-L-14_seed{s}/` (`last.pt`, `results.json`). Seed0 may be marked `sourced_from_m17`.

---

## 6. Celeb-DF-v2 (M22a / M22b notebook outputs) — *historical: Arch4C rows use the EMA head*

> Superseded for reporting by §6b (exact head). Arch4C Celeb-DF full AUC: EMA 93.27±0.82 → exact 92.82±0.93;
> official 518: EMA 91.26±1.35 → exact 90.58±1.42. The Arch1 and λ=∞ rows are unaffected.

### Data
- `faces_celebdf/real` = **888** folders; `fake` = **5645** folders.
- Index crops: **208,040** (real 28,133 / fake 179,907).
- Protocol (M22b): **full video set** (6533 videos).
- Protocol (M22c): official `List_of_testing_videos.txt` (**518** videos) rescored from M22b preds (no GPU).

### Checkpoint coverage caveat
M22b (latest run): Arch4C seeds **0–2** present after M17→M18 seed0 restore; Arch1 and λ=∞ seeds 0–2 present.

### Video-level mean±std (from M22b cell outputs)

| Family | n | AUC | AP | EER↓ | Acc@0.5 | Bal-Acc@0.5 | F1@0.5 | P@0.5 | R@0.5 |
|---|---:|---|---|---|---|---|---|---|---|
| λ=∞ | 3 | 94.27±0.58 | 99.01±0.10 | 13.33±0.90 | 91.39±0.90 | 81.45±3.38 | 95.02±0.61 | 94.97±1.23 | 95.10±2.49 |
| Arch1 | 3 | 93.94±0.63 | 98.94±0.11 | 13.37±0.91 | 88.04±3.88 | 83.56±5.00 | 92.75±2.65 | 96.34±2.29 | 89.71±6.92 |
| Arch4C | **3** | 93.27±0.82 | 98.84±0.14 | 14.34±0.90 | 83.11±4.99 | 85.07±0.73 | 89.30±3.49 | 97.76±0.74 | 82.37±6.60 |

Frame-level (same run): Arch4C AUC 86.73±1.26; Arch1 87.83±1.02; λ=∞ 88.42±0.82.

**Do not** compare these AUCs to GenD ≈89.4 without matching the official test list.

Cluster outputs written: `runs/m22b/summary.json`, `runs/paper_tables/celebdf_*.csv`; after **M22c** also `runs/m22c/summary.json`, `celebdf_official_*.csv`.

---

## 6b. External datasets — reported numbers (EXP-M29, Arch4C exact head)

Source: `M29.ipynb` outputs, `runs/paper_tables/arch4c_exact_external_*.csv`. DFD and UADFV come from M28a (identical to M18/M20).
M29's EMA head reproduces every M22b–M27b and M22c file exactly (max |Δ video AUC| = 4.9e-6), so only the head differs.
Unit: video (OpenForensics: image; DF-40: sample). n = 3 seeds for every cell.

| Dataset | units | Arch4C (exact) | Arch1 | λ=∞ | Arch4C EMA (historical) |
|---|---:|---|---|---|---|
| DFD | 3,431 | 96.65±0.10 | 96.48±0.20 | 96.36±0.32 | 96.46±0.08 |
| UADFV | 98 | 99.26±0.33 | 99.54±0.18 | 99.43±0.05 | 99.60±0.19 |
| Celeb-DF (official 518) | 518 | 90.58±1.42 | 92.34±0.60 | 92.62±0.78 | 91.26±1.35 |
| WildDeepfake (test) | 174 | 93.62±0.80 | 93.89±0.70 | 92.90±1.52 | 93.34±1.14 |
| PolyGlotFake | 14,367 | 90.15±0.43 | 88.02±1.23 | 87.74±1.77 | 89.40±0.57 |
| FakeAVCeleb (visual labels) | 21,560 | 95.30±0.34 | 96.05±0.05 | 95.97±0.25 | 95.84±0.03 |
| OpenForensics (image) | 48,609 | 76.16±1.53 | 78.96±1.48 | 76.84±1.71 | 75.38±1.63 |
| DF-40 (9 generators) | 7,963 | 92.33±0.40 | 92.11±0.32 | 92.34±0.92 | 92.09±0.52 |
| **Mean of 8 external** | | **91.76±0.25** | **92.17±0.21** | 91.78±0.82 | 91.67±0.31 |
| Celeb-DF full (suppl.) | 6,533 | 92.82±0.93 | 93.94±0.63 | 94.27±0.58 | 93.27±0.82 |

Paired bootstrap (B = 1000), Arch4C − baseline video AUC: **better** on PolyGlotFake (+2.13 vs Arch1, +2.41 vs λ=∞); **worse** on
Celeb-DF-518 (−1.76 / −2.05), FakeAVCeleb (−0.75 / −0.67) and OpenForensics (−2.80 / −0.68); n.s. on DFD, UADFV, WildDeepfake and DF-40.
**Reading:** Arch4C is **on par** cross-dataset, not better.

## 6c. Calibration (EXP-M28 → EXP-M28c, Arch4C exact head)

Source: `M28c.ipynb`, `runs/paper_tables/calibration_exact_*.csv`. ECE uses 15 bins on video-level P(fake); metrics are ×100.

| | FF++ test ECE | FF++ test Brier | 8-external ECE | 8-external Brier | 8-external NLL |
|---|---|---|---|---|---|
| Arch4C (exact) | **10.30±1.54** | **7.82±0.67** | **14.42±0.33** | **11.68±0.38** | **0.37±0.01** |
| Arch1 | 20.05±3.78 | 13.56±2.72 | 16.64±2.36 | 13.50±1.59 | 0.43±0.05 |
| λ=∞ | 17.10±2.64 | 11.50±1.63 | 14.80±0.81 | 12.31±0.59 | 0.39±0.02 |

- Frame-level temperature fitted on FF++ val: Arch4C 0.85–0.96, Arch1 1.51–1.79, λ=∞ 1.24–1.35.
- Raw Arch4C beats every post-hoc-calibrated baseline on mean external ECE and Brier (best baseline: λ=∞ with video TS, 14.71 / 12.28).
- Per-dataset ECE vs Arch1: lower on 4 of 8 (DFD, FakeAVCeleb, OpenForensics, PolyGlotFake); higher on UADFV and WildDeepfake.
- **Pre-registered headline rule (EXP-M28) fails: C1d is 4 of 8, where ≥ 5 is required.** Calibration is reported as a qualified
  analysis result, not as a headline contribution.
- With the EMA head (EXP-M28/M28b) the result had been negative (mean external ECE 18.28).
- *Update 2026-12-16 (EXP-M36, §6k):* with the PEFT runs scored on all 8 datasets, Arch4C's mean external ECE (14.38, capped
  rows) is level with LoRA-S (14.13; Δ +0.25 [−0.35, 0.81]) and lower than Adapter-S and VPT-deep-S. External ECE differences
  track Arch4C's higher P(fake) on real videos (0.36 vs 0.21–0.31).

## 6d. Mechanism and geometry (EXP-M28)

- The analytic gradients ∂L/∂z = (σ(ℓ)−y)e^(−ρ_g)w and ∂L/∂ρ_g = −(σ(ℓ)−y)ℓ are verified by autograd.
- ρ_NT is the largest private log-temperature in all 3 seeds. But the spread of ρ_g is ≤ 0.09, so the gains e^(−ρ_g) differ by ≤ ~10%.
  Changing the deployment temperature alters ECE by ≤ 1.2 points. **ρ_g acts as a near-uniform training-time gradient gain, not as a
  deploy-time calibration device.**
- Geometry on FF++ val: in frozen CLIP the NT forgery direction is nearly orthogonal to DF/FS (cos −0.03 / −0.09). After LN tuning,
  the shared train direction has cos 0.96–0.97 with NT. The Arch4C prototype direction aligns better with NT/FSh (exact w:
  0.87–0.91 / 0.85–0.90) than the linear heads do (0.73–0.78). Caveat: w is a class-mean difference by construction.

## 6e. Label-smoothing baseline (EXP-M30)

Source: `M30a`/`M30b`/`M30c.ipynb`. λ=∞ recipe with smoothed CE, ε ∈ {0.1, 0.2}, seeds 0–2. Metrics ×100, mean over 8 external datasets.

| | FF++ seen AUC | FF++ NT AUC | 8-external AUC | 8-external ECE | 8-external Brier | ECE after video TS |
|---|---|---|---|---|---|---|
| Arch4C (exact) | 96.85±0.11 | 89.42±0.19 | 91.76±0.25 | **14.42** | **11.68** | 11.85 |
| λ=∞ | 96.31±0.14 | 87.51±0.37 | 91.78±0.82 | 14.80 | 12.31 | 14.71 |
| LS ε=0.1 | 95.94±0.29 | 85.92±0.99 | 91.75±0.69 | 16.60 | 12.74 | 14.63 |
| LS ε=0.2 | 96.01±0.25 | 86.25±1.14 | 91.65±0.72 | 19.01 | 13.30 | 14.20 |

- FF++ test ΔECE (Arch4C − LS): −8.67 [−9.46, −7.38] vs ε=0.1 and −9.69 [−10.49, −8.40] vs ε=0.2.
- **Pre-registered claim not supported:** criterion 1b fails for ε=0.2 (LS + video TS reaches 14.20, against 14.42 for raw Arch4C).
- The Arch4C + video-TS row was not pre-registered and is supporting analysis only.

## 6f. Leave-one-generator-out (EXP-M31)

Source: `M31a` (Arch4C), `M31b` (λ=∞, Arch1, seeds 1–2; seed 0 = M5, re-scored), `M31c` (analysis). Each fold trains on
real + the other four FF++ generators; the FaceShifter fold is the standard setting (M18 / M20). FF++ test video AUC, mean ±
std over seeds 0–2, Arch4C exact head.

| held out | Arch4C | λ=∞ | Arch1 |
|---|---|---|---|
| NT | 61.29±1.19 | **63.79±0.56** | 62.90±0.57 |
| FS | 98.30±0.28 | 97.69±0.43 | **98.43±0.11** |
| DF | 99.20±0.18 | 99.12±0.17 | **99.27±0.07** |
| F2F | 85.63±1.85 | 85.61±0.76 | **87.00±0.35** |
| FSh | 92.01±0.96 | 90.73±1.77 | **92.08±0.76** |
| **held-out, 5-fold mean** | 87.29±0.68 | 87.39±0.29 | **87.94±0.13** |
| seen, 5-fold mean | **96.37±0.26** | 95.28±0.14 | 95.47±0.17 |

- **Pre-registered rule:** paired video bootstrap, B = 1000, folds pooled, seeds averaged. Arch4C − λ=∞ = −0.10 [−1.24, 1.02];
  Arch4C − Arch1 = −0.65 [−1.73, 0.50]. **The claim is not supported, and the result is parity.** No single fold's CI excludes 0.
- Seen generators: +1.09 [0.53, 1.64] vs λ=∞ and +0.90 [0.35, 1.50] vs Arch1. The in-domain advantage holds on all five training sets.
- Exploratory (not pre-registered):
  - Held-out video ECE: 16.01 / 18.83 / 19.36 (Arch4C / λ=∞ / Arch1). Arch4C is worse on the FS and DF folds.
  - Relative position of the unseen generator along w (0 = real, 1 = trained fakes): NT ≈ 0.1, F2F/FSh ≈ 0.55–0.6 and FS/DF ≥ 1, nearly identical for all three models.
  - A seed-2 rise in real-video false positives at threshold 0.5 also occurs in λ=∞, so it is a seed effect.

---

## 6g. Component ablations (EXP-M32)

Source: `M32a` (training, 2 variants × seeds 0–2, standard fold), `M32b` (analysis). M32-LIN replaces the fixed prototype
direction w = norm(c_f − c_r) by a learned unit direction (deployed P = 103,426); M32-SHR replaces the four (m_g, ρ_g) by one
shared pair (P = 102,402). Arch4C, λ=∞ and Arch1 predictions from M28a. FF++ test video AUC (DFD, UADFV: video AUC), mean ±
std over seeds 0–2; ECE = raw video ECE on FF++ test, 15 bins, seed mean.

| model | seen | NT | FSh | DFD | UADFV | ECE |
|---|---|---|---|---|---|---|
| Arch4C | 96.85±0.11 | 89.42±0.19 | 92.01±0.96 | 96.65±0.10 | 99.26±0.33 | **10.30** |
| M32-LIN | 96.92±0.22 | 89.60±0.84 | 90.47±1.95 | 96.82±0.36 | 99.78±0.10 | 18.38 |
| M32-SHR | 96.81±0.11 | 89.16±0.51 | 91.99±1.22 | 96.60±0.27 | 99.18±0.32 | 11.64 |
| λ=∞ | 96.31±0.14 | 87.51±0.37 | 90.73±1.77 | 96.36±0.32 | 99.43±0.05 | 17.10 |
| Arch1 | 96.07±0.46 | 86.45±1.24 | 92.08±0.76 | 96.48±0.20 | 99.54±0.18 | 20.05 |

- **Pre-registered rule** (NT, paired video bootstrap, B = 1000): Arch4C − LIN = −0.18 [−1.55, 1.13]; Arch4C − SHR = +0.26
  [−0.11, 0.70]. **Neither component is shown to be necessary.**
- Secondary: ECE Δ (Arch4C − variant) −8.08 [−8.56, −6.87] vs LIN and −1.34 [−1.80, −0.62] vs SHR; FSh Δ +1.53 [0.32, 2.82]
  vs LIN. Seen, DFD and UADFV CIs contain 0 (SHR UADFV lower bound 0.00).
- Exploratory, NT vs baselines: Arch4C − λ=∞ +1.91 [−0.39, 4.11]; Arch4C − Arch1 +2.97 [0.79, 4.94]; LIN − λ=∞ +2.09
  [0.22, 4.19]; SHR − λ=∞ +1.66 [−0.66, 3.87].
- LIN's learned direction ends at cos(v̂, w_exact) = 0.80–0.87. SHR's shared pair ends at m ≈ −0.077, ρ_s ≈ −1.89.

---

## 6h. PEFT Pareto study (EXP-M33)

Source: `M33a` (training: LoRA on q/v, bottleneck adapters after the MLP, VPT-deep; all 24 blocks; λ=∞ recipe, frozen
LayerNorms; budgets S/M/L = 98,304 / 393,216 / 1,572,864 PEFT parameters + 2,050 head), `M33b` (analysis). FF++ test video AUC
(DFD, UADFV: video AUC), mean ± std over seeds 0–2 (M and L: seed 0 only); ECE = raw video ECE on FF++ test, 15 bins.

| model | P | seen | NT | FSh | DFD | UADFV | ECE |
|---|---:|---|---|---|---|---|---|
| Arch4C | 102,402 | 96.85±0.11 | 89.42±0.19 | 92.01±0.96 | 96.65±0.10 | 99.26±0.33 | **10.30±1.54** |
| LoRA-S | 100,354 | 97.46±0.12 | 91.80±0.19 | 90.80±0.38 | 95.90±0.45 | 99.42±0.29 | 11.99±3.36 |
| Adapter-S | 100,354 | 96.73±0.58 | 88.89±2.03 | 87.89±0.76 | 95.54±0.31 | 99.79±0.07 | 14.22±2.61 |
| VPT-deep-S | 100,354 | 97.09±0.28 | 90.44±1.27 | 89.24±2.32 | 94.94±0.17 | 99.38±0.30 | 16.64±3.91 |
| LoRA-M | 395,266 | 98.13 | 93.73 | 92.69 | 94.78 | 99.42 | 9.64 |
| Adapter-M | 395,266 | 97.42 | 91.34 | 90.04 | 95.42 | 99.67 | 11.37 |
| VPT-deep-M | 395,266 | 97.61 | 91.63 | 89.84 | 94.77 | 99.58 | 12.88 |
| LoRA-L | 1,574,914 | 98.68 | 95.33 | 90.11 | 95.25 | 98.29 | 12.13 |
| Adapter-L | 1,574,914 | 98.26 | 93.91 | 90.36 | 94.45 | 99.63 | 12.99 |
| VPT-deep-L | 1,574,914 | 96.50 | 88.61 | 88.14 | 93.84 | 99.46 | 16.06 |
| λ=∞ | 104,450 | 96.31±0.14 | 87.51±0.37 | 90.73±1.77 | 96.36±0.32 | 99.43±0.05 | 17.10±2.64 |
| Arch1 | 104,450 | 96.07±0.46 | 86.45±1.24 | 92.08±0.76 | 96.48±0.20 | 99.54±0.18 | 20.05±3.78 |

- **Pre-registered rule** (budget S, paired video bootstrap, B = 1000, seeds averaged). C1, ECE Δ (Arch4C − method):
  −1.69 [−2.50, −0.33] LoRA, −3.93 [−4.69, −2.52] adapters, −6.34 [−7.08, −4.85] VPT-deep → **supported**. C2, seen AUC Δ:
  −0.61 [−1.34, 0.11], +0.11 [−0.50, 0.78], −0.25 [−0.90, 0.37] → **parity, not supported**.
- Secondary: NT −2.37 [−4.92, −0.01] / +0.53 [−1.75, 2.74] / −1.01 [−3.24, 1.20]; FSh +1.21 [−0.88, 3.30] / +4.11 [1.98, 6.30] /
  +2.77 [0.59, 5.09]; DFD +0.75 [0.34, 1.17] / +1.11 [0.63, 1.59] / +1.70 [1.17, 2.22]; UADFV CIs contain 0 (LoRA / adapters /
  VPT-deep).
- Reference rows, same replicates: Arch4C − λ=∞ seen +0.54 [−0.12, 1.13], ECE −6.80 [−7.42, −5.49]; Arch4C − Arch1 seen
  +0.78 [0.12, 1.36], ECE −9.75 [−10.38, −8.42].
- Pareto (descriptive): no model with P ≤ 102,402 is better than Arch4C on both seen AUC and ECE. LoRA-M (4× P, one seed) is;
  its ECE (9.64) is within Arch4C's seed range (seed 0: 8.71). Disclosures: Arch4C's loss was selected with FF++ test NT; the PEFT
  methods use a softmax linear head and no method-specific tuning.

---

## 6i. CPU diagnostics (EXP-M34)

Source: `M34` (no training). Arch4C exact head, λ=∞ and Arch1, seeds 0–2, from the M28a / M29 / M25b / M27b predictions.

**Full metrics (video level, mean ± std):**

| set | model | AUC | AP | EER | bal-acc@0.5 |
|---|---|---|---|---|---|
| FF++ seen | Arch4C | 96.85±0.11 | 99.25±0.03 | 7.62±0.41 | 92.35±1.00 |
| FF++ seen | λ=∞ / Arch1 | 96.31 / 96.07 | 99.12 / 99.05 | 9.70 / 9.70 | 90.54 / 90.42 |
| FF++ NT | Arch4C | 89.42±0.19 | 90.97±0.13 | 16.43±0.71 | 82.62±1.09 |
| FF++ NT | λ=∞ / Arch1 | 87.51 / 86.45 | 88.69 / 87.59 | 19.29 / 19.76 | 75.00 / 72.38 |
| FF++ FSh | Arch4C | 92.01±0.96 | 92.25±0.69 | 15.24±1.09 | 84.40±3.08 |
| FF++ FSh | λ=∞ / Arch1 | 90.73 / 92.08 | 90.87 / 92.23 | 18.33 / 15.00 | 76.67 / 76.79 |
| DFD | Arch4C | 96.65±0.10 | 99.60±0.01 | 9.36±0.27 | 90.99±0.80 |
| UADFV | Arch4C | 99.26±0.33 | 99.46±0.19 | 2.04±0.00 | 93.88±1.02 |

Full tables (per generator, frame level, F1/precision/recall/specificity, baselines on DFD/UADFV): `runs/m34/`.

**FakeAVCeleb breakdown** (Arch4C / λ=∞ / Arch1): fake-category AUC vs all real videos FV-FA 95.76 / 96.39 / 96.46, FV-RA
94.79 / 95.50 / 95.60; TPR@0.5 FV-FA 88.4 / 86.1 / 81.4, FV-RA 85.6 / 82.8 / 77.5; real-video FPR@0.5 RV-FA 10.3 / 7.0 / 4.4,
RV-RA 7.3 / 4.8 / 3.4. Per-ethnicity AUC: African 93.35 / 93.45 / 94.26; East Asian 93.35 / 95.05 / 94.85; South Asian
97.32 / 97.74 / 97.88; Caucasian (American) 96.04 / 96.59 / 96.88; Caucasian (European) 96.19 / 96.83 / 96.76.

**DF-40 vs FF++ overlap** (64-bit dHash, all crops): 441 exact (5.5%) and 3,987 near-duplicate (≤ 3 bits, 50.1%; includes
false positives) DF-40 crops, mostly nearest to FF++ train frames; DF-40 reals match FF++ originals with the same id. DF-40 AUC
without flagged samples: Arch4C 92.33 → 92.99, λ=∞ 92.34 → 93.05, Arch1 92.11 → 93.06.

**M0 crop geometry:** original, Deepfakes, FaceSwap, FaceShifter frames have the target's size in all 1,000 videos. Face2Face and
NeuralTextures: 718 same size, 3 rescaled with the same aspect, 279 with a narrower frame (width rounded to a multiple of 32,
e.g. 704 vs 720), the same 279 target videos in both. The M0 §2.2 table was a display bug (frames of other videos).

---

## 6j. CPU follow-up checks (EXP-M35)

Source: `M35` (no training, no GPU). Inputs: M34 geometry table, raw frames (`frames_all`), `faces/_boxes`, M28a / M33a / M29 /
M27b predictions.

- **A. Geometry cue (pre-registered): not indicated** for F2F or NT. Affected test fakes (43 per generator) vs unaffected (97),
  each vs all 140 test reals: F2F Δ +0.84 to +1.21, but the same targets' DF/FS videos rise too (difference-in-differences
  +0.41 to +0.68, CIs contain 0); NT Δ −3.91 to −4.78 (wide CIs). Arch4C − Arch1 on NT: unaffected **+3.24 [1.29, 5.45]**, all
  +2.97 [1.07, 5.15]; Arch4C − λ=∞ on NT: all +1.91 [−0.19, 4.17].
- **B.1 Raw frames:** 278/279 affected videos per generator are crop-like, 0 resize-like (median MAE: resize 13.55 vs crop 4.17
  for F2F, 12.07 vs 1.82 for NT); crop offset / (w_target − w) median 0.5, i.e. centre crops. Width ratio 0.9412–0.9888
  (median 0.9742). **B.2** (saved crops) is inconclusive by its gate (77% of controls unchanged, < 80%); descriptively the
  affected crops are stretched by a median 1.0275.
- **C. DF-40 reals:** 399 real videos — 286 FF++ train, 50 val, 63 test ids. DF-40 AUC with reals restricted to FF++-test ids:
  92.22 / 92.17 / 91.48 (Arch4C / λ=∞ / Arch1) vs 92.33 / 92.34 / 92.11 with all reals.
- **D. ECE on DFD / UADFV vs PEFT (exploratory):** superseded by the 8-dataset comparison in §6k.

---

## 6k. External calibration of the PEFT runs and corrected re-crop test (EXP-M36)

Source: `M36a` (GPU inference only; gates G1–G3 passed: PEFT runs reproduce M33a exactly, re-implemented M0 crops identical,
scores reproduce M28a / M33a to 2.7e-7), `M36b` (CPU analysis). PolyGlotFake and FakeAVCeleb: ≤ 8 evenly spaced frames per
video for every model (cap effect on the baselines ≤ 0.76 ECE, ≤ 0.47 AUC, order unchanged). Video-level ECE (15 bins), ×100;
seeds averaged (M and L budgets: seed 0).

| model | DFD | UADFV | Celeb-DF | WildDF | PolyGlot* | FakeAVC* | OpenFor. | DF-40 | mean ECE | mean AUC | mean Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Arch4C | 13.01 | 20.38 | 9.58 | 18.58 | **25.06** | 17.54 | **3.89** | 7.01 | 14.38 | 91.72 | **11.67** |
| λ=∞ | 10.74 | 13.19 | 10.21 | 15.85 | 36.76 | 19.05 | 8.95 | 3.56 | 14.79 | 91.73 | 12.33 |
| Arch1 | 16.07 | 11.10 | 10.88 | 12.39 | 41.65 | 21.71 | 10.48 | 8.13 | 16.55 | 92.14 | 13.45 |
| LoRA-S | 10.82 | 13.41 | 8.45 | 22.25 | 27.25 | 12.24 | 13.54 | 5.06 | 14.13 | 92.17 | 12.06 |
| Adapter-S | 12.99 | 11.64 | 13.10 | 19.20 | 34.86 | 15.44 | 15.34 | 6.77 | 16.17 | 91.07 | 13.27 |
| VPT-deep-S | 19.10 | 8.40 | 16.49 | 12.98 | 38.81 | 20.91 | 16.82 | 7.28 | 17.60 | 90.56 | 14.61 |
| LoRA-M | 18.34 | 11.97 | 7.89 | 15.69 | 28.53 | 10.30 | 13.24 | 5.12 | **13.89** | 92.03 | 11.97 |
| Adapter-M | 15.40 | 9.53 | 8.00 | 16.78 | 29.85 | 10.64 | 17.12 | 4.81 | 14.02 | 91.99 | 11.73 |
| VPT-deep-M | 20.26 | 7.82 | 11.87 | 13.69 | 39.51 | 16.17 | 17.17 | 6.87 | 16.67 | 91.24 | 13.81 |
| LoRA-L | 17.51 | 12.02 | 8.49 | 19.24 | 31.19 | 13.97 | 18.24 | 10.71 | 16.42 | 90.63 | 13.94 |
| Adapter-L | 17.07 | 11.57 | 8.21 | 14.90 | 29.64 | 11.70 | 19.60 | 9.69 | 15.30 | 90.50 | 13.01 |
| VPT-deep-L | 20.70 | 6.19 | 9.41 | 15.66 | 38.80 | 16.15 | 24.51 | 11.03 | 17.81 | 89.61 | 14.92 |

\* capped rows. Arch4C's mean ECE on all rows is 14.42 (§6c); 14.38 here is on the capped rows.

- **C3 (pre-registered): not supported.** Arch4C − LoRA-S +0.25 [−0.35, 0.81]; − Adapter-S −1.78 [−2.37, −1.20]; − VPT-deep-S
  −3.22 [−3.98, −2.81]; − λ=∞ −0.40 [−0.92, −0.07]; − Arch1 −2.17 [−2.73, −1.84] (class-stratified bootstrap per dataset,
  B = 1000, replicates averaged over the 8 datasets).
- Mean P(fake) on real videos (8-dataset mean): Arch4C 0.36, λ=∞ 0.28, Arch1 0.22, PEFT 0.21–0.31.
- Secondary: mean Brier Arch4C − LoRA-S −0.39 [−0.69, −0.08], − Adapter-S −1.61, − VPT-deep-S −2.94, − λ=∞ −0.66, − Arch1 −1.78
  (all CIs below 0); vs LoRA-M / Adapter-M CIs contain 0. Mean AUC Arch4C − LoRA-S −0.45 [−0.90, −0.05], − Arch1 −0.43
  [−0.74, −0.11], − λ=∞ −0.01 [−0.33, 0.32], − Adapter-S +0.65 [0.20, 1.13], − VPT-deep-S +1.16 [0.66, 1.64].

**R (pre-registered): no geometry cue.** 86 affected test videos (43 F2F, 43 NT) re-cropped with the original's box shifted by
the crop offset (scale vs the original's crop: M0 1.0275, corrected 1.0). Δ_R = AUC(corrected) − AUC(M0 crops) vs the 140
test reals, seeds averaged:

| | Arch4C | λ=∞ | Arch1 | LoRA-S | Adapter-S | VPT-deep-S |
|---|---|---|---|---|---|---|
| F2F | −0.04 [−0.16, 0.02] | −0.08 [−0.20, 0.00] | −0.06 [−0.22, 0.06] | −0.02 [−0.08, 0.00] | −0.01 [−0.07, 0.04] | −0.06 [−0.16, 0.00] |
| NT | −0.73 [−1.93, 0.20] | −0.50 [−1.36, 0.19] | −0.73 [−1.67, 0.24] | −0.55 [−0.93, −0.18] | −0.55 [−1.09, −0.09] | −0.41 [−0.93, 0.11] |

Mean P(fake) of the affected fakes is slightly lower on the corrected crops for every model (−0.005 to −0.013).

---

## 7. Metrics availability matrix

| Metric | FF++ / DFD / UADFV (M18–M21) | Celeb-DF (M22b) |
|---|---|---|
| Video AUC | yes (primary) | yes |
| Per-generator AUC | yes (DF/F2F/FS/NT/FSh) | N/A (single fake family) |
| AP, EER, F1, P/R, TPR@FPR, HTER, Youden | not in paper_tables CSVs | **yes** (114 metrics/seed) |
| Confusion counts | no | yes (@0.5/EER/Youden) |
| Train loss curves | in run `history` (cluster) | N/A |
| Wall-clock train time | not exported to paper_tables | N/A |
| Confusion matrices plots | not required exports | not in M22b export |

---

## 8. Best checkpoint selection criterion

As implemented: train fixed **10 epochs**; report **final** `predict_probs` video AUCs in `results.json`. No early-stopping on val NT in the locked M18 loop description used for paper_tables. Model selection = end-of-training state (+ exact prototype refresh in training notebook).

---

## 9. Limitations of current evidence (before more cross-dataset work)

> **Amendment 2026-12-11 (after M22c–M29).** Items 1 and 6 below are resolved: M22c gives the official Celeb-DF list and there are now
> 8 external datasets (§6b). Current limitations, verified from notebook code and outputs:
> - **a. Cross-dataset:** Arch4C is on par, not superior (§6b); it is significantly worse on Celeb-DF, FakeAVCeleb and OpenForensics.
> - **b. Model selection touched test data:** the M15c/M16/M17 loss-selection gates used FF++ **test** NT and DFD.
> - **c. NT is a seen generator:** the NT gain is in-domain. *Update 2026-12-14:* under LOGO (EXP-M31) Arch4C has parity with the
>   baselines, and held-out NT (61.3) is not better than λ=∞ (63.8) or Arch1 (62.9). See §6f. *Update 2026-12-15:* even in-domain,
  the NT gain over λ=∞ has a test-set CI that contains 0 (+1.91 [−0.39, 4.11], EXP-M32, §6g); against Arch1 it excludes 0.
> - **d. M18 has no training logs in the notebook** (it shows "results exist — skip"); per-epoch history is in `last.pt`.
> - **e. M25b bug:** the per-category / per-ethnicity FakeAVCeleb export failed (`ValueError: Index contains duplicate entries`), so those tables don't exist. *Update 2026-12-16:* fixed and re-run in EXP-M34 (§6i).
> - **f. OpenForensics:** images where no face was found (1,724) are excluded (largest-face protocol).
> - **g. DF-40:** possible source overlap with FF++ has not been checked. *Update 2026-12-16:* confirmed (EXP-M34, §6i): DF-40 shares
>   source videos with FF++ (441 exact, up to 3,987 near-duplicate crops); AUC and the comparison are unchanged without them. DF-40
>   measures generator shift on FF++ sources, not dataset shift. *Update 2026-12-16 (b):* DF-40's 399 real videos are FF++ originals
>   (286 train / 50 val / 63 test ids); with FF++-test-id reals only, AUC is unchanged (EXP-M35 C, §6j).
> - **h. Perturbations** are crop-level (JPEG / blur / downscale on 224 px crops), not FF++ c40; c40 and DFDC are not on CDAC.
> - **i. PEFT (LoRA / adapter / VPT) baselines** have not been run. *(Label smoothing: done, EXP-M30, §6e.)* *Update 2026-12-16:* done
>   (EXP-M33, §6h): better calibrated at ~100k parameters, parity on seen AUC; one seed at the M and L budgets. *Update 2026-12-16 (b):*
>   the calibration advantage over PEFT is in-domain only; on the 8 external datasets Arch4C is level with LoRA-S (EXP-M36, §6k).
> - **j. M0 crop geometry:** in the M0 example video, reals are 1280×720 and fakes 656×480, and fakes reuse the original's boxes (`full frames=False`); not yet verified. *Update 2026-12-16:* the example was a display bug
>   (EXP-M34, §6i). Remaining issue: 279 F2F/NT videos have frames up to ~4% narrower than the target's and rescaled boxes; effect not measured.
>   *Update 2026-12-16 (b):* those frames are centre crops (EXP-M35 B.1), so M0 stretched 558 fake videos' crops by ≈ 1–6% (median ≈ 2.7%);
>   a corrected re-crop of the 86 affected test videos shows no geometry cue (EXP-M36 R, §6k). Disclose as a data-preparation defect.

1. **Celeb-DF:** ranking flips (λ=∞ ≥ Arch1 > Arch4C on AUC on full set); run **M22c** for paper-protocol numbers on the official test list.
2. **FSh:** no clear Arch4C win vs Arch1.
3. **UADFV:** saturated; small absolute gaps.
4. **Paper tables** emphasize video AUC — journal may need EER/AP on FF++/DFD as well (extend eval export).
5. **Literature baselines** beyond in-repo models not yet tabulated under identical crops.
6. **Official multi-dataset suite (≥5 external)** still incomplete if counting only DFD, UADFV, Celeb-DF (full).

---

## 10. Remaining validation checklist

- [x] Restore Arch4C `m18` seed0 checkpoint into M22b; refresh Celeb-DF mean±std with n=3. *(M22b patched; seed0 restored from M17; full-set n=3 confirmed in latest run.)*
- [x] **M22c ready:** official `List_of_testing_videos.txt` rescoring from `runs/m22b/preds_*.csv` — run on cluster; writes `runs/m22c/` and `runs/paper_tables/celebdf_official_*.csv`.
- [x] Export FF++/DFD/UADFV AP/EER/F1 for Arch4C vs Arch1 (parity with M22b metric set). *(EXP-M34 §A, with λ=∞.)*
- [x] M23a/M23b WildDeepfake test-only cross-dataset (notebooks ready; run on cluster).
- [x] M24a/M24b PolyGlotFake full-set cross-dataset (notebooks ready; run on cluster).
- [x] M25a/M25b FakeAVCeleb notebooks ready (`faces_fakeavceleb`, visual-only labels, full metrics + category/ethnicity).
- [x] Finish remaining external datasets under the same face-crop protocol. *(M26b OpenForensics, M27b DF-40; 8 external datasets in total.)*
- [x] Resolve the EMA vs exact prototype inconsistency. *(EXP-M29: exact head everywhere; EMA results kept as historical.)*
- [x] Calibration / threshold-transfer analysis with CIs. *(EXP-M28, EXP-M28c.)*
- [x] Fix the M25b category/ethnicity export and re-run it on CPU from the existing (exact-head) predictions. *(EXP-M34 §B.)*
- [x] Label-smoothing baseline (feedback point 3). *(EXP-M30: pre-registered claim not supported, so Arch4C is comparable to LS + post-hoc TS.)*
- [x] LOGO for Arch4C (feedback point 5). *(EXP-M31: parity with λ=∞ / Arch1; claim not supported.)*
- [x] Component attribution (prototype head, per-generator scalars). *(EXP-M32: neither necessary for NT AUC; the prototype direction gives the calibration.)*
- [x] PEFT Pareto study (LoRA / adapter / VPT) — needs training. *(EXP-M33: C1 calibration supported, C2 accuracy parity.)*
- [x] DF-40 overlap with FF++ (limitation g). *(EXP-M34 §C: overlap confirmed; AUCs unchanged without it.)*
- [x] M0 crop geometry (limitation j). *(EXP-M34 §D: display bug; 279 F2F/NT videos narrower.)*
- [x] Optional: effect of the 279 narrower F2F/NT videos on AUC; DF-40 real ids vs FF++ splits; ECE on DFD/UADFV vs PEFT (CPU, existing predictions). *(EXP-M35: no cue; DF-40 AUC unchanged with test-id reals.)*
- [x] External calibration of the PEFT runs on all 8 datasets; corrected re-crop of the affected test videos. *(EXP-M36: C3 not supported, level with LoRA-S; R: no geometry cue.)*
- [ ] Literature comparison table with verified citations and matched protocols.
- [ ] Confirm local sync of `runs/m22b/` and `celebdf_*.csv` into the working tree for archival.
