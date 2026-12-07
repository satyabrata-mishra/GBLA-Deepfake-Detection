# Arch4C — Experimental Status Report

**Rule:** Only metrics present in repository artifacts or notebook outputs are listed. Nothing is imputed.

Artifacts: `runs/paper_tables/*.csv|json`, `M18`/`M19`/`M20`/`M21` lineage, `M22a`/`M22b`/`M22c` notebook outputs (Celeb-DF).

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

## 6. Celeb-DF-v2 (M22a / M22b notebook outputs)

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
- [ ] Finish remaining external datasets under the same face-crop protocol.
- [ ] Literature comparison table with verified citations and matched protocols.
- [ ] Confirm local sync of `runs/m22b/` and `celebdf_*.csv` into the working tree for archival.
