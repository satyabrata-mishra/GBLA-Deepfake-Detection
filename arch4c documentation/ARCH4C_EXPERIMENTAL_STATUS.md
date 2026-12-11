# Arch4C — Experimental Status Report

**Rule:** Only metrics present in repository artifacts or notebook outputs are listed. Nothing is imputed.

Artifacts: `runs/paper_tables/*.csv|json`, `M18`/`M19`/`M20`/`M21` lineage, `M22a`/`M22b`/`M22c` notebook outputs (Celeb-DF),
`M23b`–`M27b` (external datasets), `M28a`/`M28b`/`M28c`/`M29` (post-lock evaluation; see `ARCH4C_EXPERIMENT_LOG.md`).

> **Amendment 2026-12-11.** Every reported Arch4C number now uses the **exact** training-set prototypes (EXP-M29).
> M18 reports FF++/DFD/UADFV with exact prototypes, but `last.pt` keeps the EMA prototypes, so M22b–M27b had scored the
> external datasets with the EMA head. Section 6 below is kept unchanged as the historical EMA record. The reported external
> numbers are in §6b, calibration is in §6c and the mechanism results are in §6d. Sections 1–5 (FF++/DFD/UADFV, M18) were
> already exact-head and are unchanged (reproduced to ≤ 0.005 AUC in M28a).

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

## 6d. Mechanism and geometry (EXP-M28)

- The analytic gradients ∂L/∂z = (σ(ℓ)−y)e^(−ρ_g)w and ∂L/∂ρ_g = −(σ(ℓ)−y)ℓ are verified by autograd.
- ρ_NT is the largest private log-temperature in all 3 seeds. But the spread of ρ_g is ≤ 0.09, so the gains e^(−ρ_g) differ by ≤ ~10%.
  Changing the deployment temperature alters ECE by ≤ 1.2 points. **ρ_g acts as a near-uniform training-time gradient gain, not as a
  deploy-time calibration device.**
- Geometry on FF++ val: in frozen CLIP the NT forgery direction is nearly orthogonal to DF/FS (cos −0.03 / −0.09). After LN tuning,
  the shared train direction has cos 0.96–0.97 with NT. The Arch4C prototype direction aligns better with NT/FSh (exact w:
  0.87–0.91 / 0.85–0.90) than the linear heads do (0.73–0.78). Caveat: w is a class-mean difference by construction.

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
> - **c. NT is a seen generator:** the NT gain is in-domain; LOGO for Arch4C has not been run (M5 LOGO exists only for Arch1/λ=∞, seed 0).
> - **d. M18 has no training logs in the notebook** (it shows "results exist — skip"); per-epoch history is in `last.pt`.
> - **e. M25b bug:** the per-category / per-ethnicity FakeAVCeleb export failed (`ValueError: Index contains duplicate entries`), so those tables don't exist.
> - **f. OpenForensics:** images where no face was found (1,724) are excluded (largest-face protocol).
> - **g. DF-40:** possible source overlap with FF++ has not been checked.
> - **h. Perturbations** are crop-level (JPEG / blur / downscale on 224 px crops), not FF++ c40; c40 and DFDC are not on CDAC.
> - **i. Label-smoothing and PEFT (LoRA / adapter / VPT) baselines** have not been run.
> - **j. M0 crop geometry:** in the M0 example video, reals are 1280×720 and fakes 656×480, and fakes reuse the original's boxes (`full frames=False`); not yet verified.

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
- [ ] Export FF++/DFD/UADFV AP/EER/F1 for Arch4C vs Arch1 (parity with M22b metric set).
- [x] M23a/M23b WildDeepfake test-only cross-dataset (notebooks ready; run on cluster).
- [x] M24a/M24b PolyGlotFake full-set cross-dataset (notebooks ready; run on cluster).
- [x] M25a/M25b FakeAVCeleb notebooks ready (`faces_fakeavceleb`, visual-only labels, full metrics + category/ethnicity).
- [x] Finish remaining external datasets under the same face-crop protocol. *(M26b OpenForensics, M27b DF-40; 8 external datasets in total.)*
- [x] Resolve the EMA vs exact prototype inconsistency. *(EXP-M29: exact head everywhere; EMA results kept as historical.)*
- [x] Calibration / threshold-transfer analysis with CIs. *(EXP-M28, EXP-M28c.)*
- [ ] Fix the M25b category/ethnicity export and re-run it on CPU from the existing (exact-head) predictions.
- [ ] Label-smoothing baseline (feedback point 3) — needs training.
- [ ] LOGO for Arch4C (feedback point 5) — needs training.
- [ ] PEFT Pareto study (LoRA / adapter / VPT) — needs training.
- [ ] Literature comparison table with verified citations and matched protocols.
- [ ] Confirm local sync of `runs/m22b/` and `celebdf_*.csv` into the working tree for archival.
