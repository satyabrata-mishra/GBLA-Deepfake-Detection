# GBLA Deepfake Detection

Parameter-efficient face-forgery detection on a frozen CLIP ViT-L/14 encoder.

This repository holds the notebook lineage, the locked detector, the experiment record, and the PolarCLIP manuscript. The workspace-level index is [`../README.md`](../README.md).

**Truth order.** Executed notebook outputs and [`runs/paper_tables/`](runs/paper_tables/README.md) outrank Markdown. Markdown outranks narrative PDFs. When documents disagree, the implementation and the executed outputs win.

**Locked model.** Architecture and loss stay frozen (`runs/paper_tables/locked_recipe.json`). Training is done on the CDAC cluster.

Two names refer to the same locked detector: **Arch4C** in notebooks and technical reports, **PolarCLIP** in the manuscript.

---

## Locked method

| Item | Value |
|---|---|
| Backbone | Frozen OpenCLIP `ViT-L-14` / `openai`; CLIP projection removed; CLS after `ln_post`; L2-normalised |
| Adapted weights | Full LayerNorm tuning |
| Head | Two-pole prototype head. Score is the projection onto the fixed axis between mean real and mean fake training features, then a shared bias and temperature |
| Train-only private scalars | Per-generator \((m_g, \rho_g)\), discarded at deployment |
| Loss | \(\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathrm{PSC}+\kappa_{\mathrm{BGTC}}\mathrm{BGTC}\) |
| Locked weights | \(\kappa_{\mathrm{PSC}}=0.1\), \(\kappa_{\mathrm{BGTC}}=0.5\), \(\alpha=0.5\), \(\gamma=0\), \(\varepsilon=0.1\), \(\lambda=0.01\), \(\beta=1.0\), \(w_a=0.1\), \(w_u=0.5\) |
| Deployed trainable parameters | **102,402** (LayerNorms + \(b,\rho\)) |
| Train-time slots | 102,410, including 8 private scalars |
| Optimiser / schedule | Adam, 10 epochs, batch 128, cosine \(3\times10^{-4}\to10^{-5}\), 1-epoch warmup |
| Seeds | 0, 1, 2 |
| Train generators | DF, F2F, FS, NT on FF++ c23; FaceShifter held out in-domain |

Reported Arch4C numbers use the **exact** training-set prototypes (EXP-M29). `last.pt` keeps the EMA prototypes, so the first external notebooks (`M22b`–`M27b`) scored the EMA head. Those EMA numbers are historical only.

Baselines used throughout:

| Model | Deployed \(P\) | Role |
|---|---:|---|
| A0 SB-LN + linear | 36,418 | Gate floor (seed 0) |
| LN-Linear / \(\lambda=\infty\) | 104,450 | Full LN + linear head; GenD-style recipe |
| Arch1 / GBLA \(\lambda=0.01\) | 104,450 | Earlier main model |
| LoRA-S, Adapter-S, VPT-deep-S | 100,354 | Matched-budget PEFT |
| **PolarCLIP / Arch4C** | **102,402** | Locked reported model |

---

## Claim boundary (status through 2026-12-16)

Supported, and only in this form:

- **In-domain calibration** on FF++ at about 100k parameters. FF++ test ECE: PolarCLIP **10.30**, LN-Linear **17.10**, Arch1 **20.05**. Better than LoRA (11.99), adapters (14.22) and VPT-deep (16.64) at a matched budget. Comparable to label smoothing plus post-hoc temperature scaling. Attributed to the **fixed prototype direction**: replacing it with a learned direction raises ECE to **18.38**.
- **Seen-generator accuracy** is higher than the LN + linear baselines on the LOGO pooled test (+1.09 vs LN-Linear, +0.90 vs Arch1; CIs exclude 0). On the standard fold, and against PEFT, it is at parity.

Lock-time video AUC (n=3), from [`runs/paper_tables/main_comparison.csv`](runs/paper_tables/main_comparison.csv):

| Model | Seen | NT | FSh | DFD | UADFV |
|---|---|---|---|---|---|
| LN-Linear | 96.31±0.14 | 87.51±0.37 | 90.73±1.77 | 96.36±0.32 | 99.43±0.05 |
| Arch1 | 96.07±0.46 | 86.45±1.24 | 92.08±0.76 | 96.48±0.20 | 99.54±0.18 |
| **Arch4C** | **96.85±0.11** | **89.42±0.19** | 92.00±0.96 | **96.65±0.10** | 99.26±0.33 |

The NT gain over LN-Linear is consistent across seeds; the paired video-bootstrap CI includes 0 (+1.91 [−0.39, 4.11]). It is significant against Arch1.

Cross-dataset and cross-generator results, reported with their limits:

| Protocol | PolarCLIP | LN-Linear | Arch1 |
|---|---|---|---|
| Mean video AUC, 8 external sets | 91.76±0.25 | 91.78±0.82 | 92.17±0.21 |
| Mean ECE, 8 external sets (EXP-M36) | 14.38 | 14.79 | 16.55 |
| LOGO held-out AUC, 5-fold mean | 87.29±0.68 | 87.39±0.29 | 87.94±0.14 |

PolarCLIP is better on PolyGlotFake and lower on Celeb-DF (official 518), FakeAVCeleb and OpenForensics. External ECE is level with LoRA-S (14.13). External ECE also tracks PolarCLIP’s higher mean P(fake) on real videos.

Disclose with the results:

- DF-40 shares source videos with FF++ (441 exact and up to 3,987 near-duplicate crops of 7,963). Report it as generator shift on FF++ sources.
- M0 stretched 558 Face2Face / NeuralTextures crops by about 1–6%. The corrected re-crop test found no geometry cue (EXP-M36 R).
- Loss selection used FF++ test NT and DFD.
- DFDC and FF++ c40 were not evaluated.
- PEFT M and L budgets have one seed.

The four original design aims are recorded in [`runs/paper_tables/aims_checklist.json`](runs/paper_tables/aims_checklist.json). Later experiments narrowed the paper story to in-domain calibration.

---

## Datasets

| Set | Role |
|---|---|
| FF++ c23 | Train / val / test. M0 crops: 32 frames/video, MTCNN, 1.3× box, 224 px |
| DFD, UADFV | External |
| Celeb-DF-v2 | External. Official 518-video list is the reported protocol; the full set is supplementary |
| WildDeepfake | External |
| PolyGlotFake | External |
| FakeAVCeleb | External, visual-only labels |
| OpenForensics | External, image-level. Images with no detected face are excluded |
| DF-40 | Generator shift on FF++ sources |

Local [`data/`](data/) currently holds `celebdf/List_of_testing_videos.txt`. Crops, checkpoints and prediction CSVs live on the cluster.

---

## Repository layout

```
GBLA-Deepfake-Detection/
  README.md                      this file
  M0.ipynb … M37d.ipynb          executed experiment notebooks
  runs/paper_tables/             lock-time tables and the frozen recipe
  arch4c documentation/          current technical record for Arch4C / PolarCLIP
  research_documentation/        journal-facing novelty memo and pipeline figures
  PolarCLIP/                     complete report and IEEE manuscript
  docs1/                         GBLA record through M9b (5 Nov 2026)
  docs2/                         proposed SB-LN architecture diagrams
  docs3/                         Arch3 specification (rejected)
  docs4/                         Arch4A / 4B / 4C candidate diagrams
  data/                          local dataset lists
  index/                         empty placeholder
  _nb_dump/                      text dumps of selected notebooks
```

---

## Notebook index

| Notebooks | Content |
|---|---|
| `M0` | FF++ c23 face crops |
| `M1` | LN-tuning baseline; LNCLIP-DF / GenD-style reproduction |
| `M2`, `M2b`, `M3` | Latent re-parameterisation (failed); generator-dominance check |
| `M4`, `M5`, `M6` | Arch1 / GBLA and \(\lambda=\infty\) seed-0 baselines; LOGO seed 0 |
| `M7`, `M7b` | Effective-number law (negative) |
| `M8a`/`M8b`, `M9a`/`M9b`, `M9d` | DFD, UADFV, Celeb-DF crops and first tests |
| `M9c`, `M10a`/`M10b`, `M11a`/`M11b`, `M12` | Arch2 path; later scratched |
| `M13`, `M14` | Arch3 checks and rejected pilot |
| `M15a`, `M15b`, `M15c` | Arch4A reject, Arch4B reject, Arch4C keep |
| `M16`, `M17` | Loss sweep and lock (seed 0) |
| `M18` | Locked recipe, 3 seeds |
| `M19` | Loss ablation, 3 seeds |
| `M20` | \(\lambda=\infty\) and Arch1 baselines, 3 seeds |
| `M21` | Export of `runs/paper_tables/` |
| `M22a`–`M27a` | External-dataset preprocessing |
| `M22b`–`M27b`, `M22c` | Historical EMA-head external evaluation; `M22c` is the official Celeb-DF 518 list |
| `M28a`, `M28b`, `M28c` | Calibration, threshold transfer, \(\rho\) mechanism, geometry |
| `M29` | Exact-prototype head on all external sets |
| `M30a`–`M30c` | Label-smoothing baselines |
| `M31a`–`M31c` | Leave-one-generator-out |
| `M32a`, `M32b` | Head ablations: learned direction, shared private pair |
| `M33a`, `M33b` | PEFT Pareto: LoRA, adapters, VPT-deep |
| `M34`, `M35` | CPU diagnostics: DF-40 overlap, crop geometry, FakeAVCeleb breakdown |
| `M36a`, `M36b` | PEFT external calibration and corrected re-crop |
| `M37a`, `M37b`, `M37c1`–`M37c3`, `M37d` | Pole-refit confound, training-time pole drift, seed-aware intervals |

**EXP-M37 (prepared 2026-12-17).** Locked Arch4C is unchanged and stays the reported model. The experiment log records the pre-registered decisions and says no real result existed at build time. Treat M37 as incomplete until `M37d` outputs are written into the log.

---

## Documentation map

### Current technical record — [`arch4c documentation/`](arch4c%20documentation/README.md)

| File | Contents |
|---|---|
| [`ARCH4C_EXPERIMENTAL_STATUS.md`](arch4c%20documentation/ARCH4C_EXPERIMENTAL_STATUS.md) | Verified metrics, amendments through 2026-12-16, limitations |
| [`ARCH4C_EXPERIMENT_LOG.md`](arch4c%20documentation/ARCH4C_EXPERIMENT_LOG.md) | Post-lock experiments EXP-M28 → EXP-M37 and the feedback tracker |
| [`ARCH4C_MATHEMATICAL_FORMULATION.md`](arch4c%20documentation/ARCH4C_MATHEMATICAL_FORMULATION.md) | Equations, gradients, parameter counts |
| [`ARCH4C_ARCHITECTURE_DIAGRAM.md`](arch4c%20documentation/ARCH4C_ARCHITECTURE_DIAGRAM.md) | Mermaid diagrams |
| [`ARCH4C_COMPLETE_TECHNICAL_REPORT.md`](arch4c%20documentation/ARCH4C_COMPLETE_TECHNICAL_REPORT.md) | Investigation write-up |
| [`arch4c_complete_technical_report.pdf`](arch4c%20documentation/arch4c_complete_technical_report.pdf) | Full report PDF |
| [`ARCH4C_COMPLETE_VISUAL_PIPELINE.pdf`](arch4c%20documentation/ARCH4C_COMPLETE_VISUAL_PIPELINE.pdf) | Visual pipeline |
| [`ARCH4C_RESEARCH_CONTRIBUTIONS.md`](arch4c%20documentation/ARCH4C_RESEARCH_CONTRIBUTIONS.md) | Novelty triage with dated amendments |
| [`ARCH4C_JOURNAL_METHODOLOGY.md`](arch4c%20documentation/ARCH4C_JOURNAL_METHODOLOGY.md) | Manuscript methodology draft |
| [`ARCH4C_LITERATURE_NOVELTY_CHECK.md`](arch4c%20documentation/ARCH4C_LITERATURE_NOVELTY_CHECK.md) | First-pass literature check (2026-12-16) |
| [`ARCH4C_GENUINE_RESEARCH_NOVELTIES.md`](arch4c%20documentation/ARCH4C_GENUINE_RESEARCH_NOVELTIES.md) | Defensible contribution claims |
| [`ARCH4C_NOVELTIES_PROFESSOR_BRIEF.md`](arch4c%20documentation/ARCH4C_NOVELTIES_PROFESSOR_BRIEF.md) | Short brief of planned claims |

PDFs in that folder were last regenerated with the 2026-12-16 amendments. Later notebook work is recorded in the experiment log.

### Journal working copies — [`research_documentation/`](research_documentation/README.md)

Copies of the visual pipeline, novelty memo and professor brief. The novelty memo predates the post-lock narrowing of claims. Use the status report and literature check before adapting any claim into the manuscript.

### Manuscript — [`PolarCLIP/`](PolarCLIP/)

| File | Contents |
|---|---|
| [`PolarCLIP_Complete_Report.pdf`](PolarCLIP/PolarCLIP_Complete_Report.pdf) | End-to-end report of the architecture, results and review notes |
| [`journal_paper/main.tex`](PolarCLIP/journal_paper/main.tex) | IEEE SPS conference draft (`ieeeconf`, 9pt) |
| [`journal_paper/main.pdf`](PolarCLIP/journal_paper/main.pdf) | Compiled draft |
| [`journal_paper/PAPER_PLAN.md`](PolarCLIP/journal_paper/PAPER_PLAN.md) | Outline, evidence inventory, open issues |
| [`journal_paper/NUMBER_TRACE.md`](PolarCLIP/journal_paper/NUMBER_TRACE.md) | Trace of manuscript numbers to notebook outputs |
| [`journal_paper/refs.bib`](PolarCLIP/journal_paper/refs.bib) | Bibliography |

Build the paper from `PolarCLIP/journal_paper/`:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### Earlier architecture folders

| Folder | Contents |
|---|---|
| [`docs1/`](docs1/) | GBLA progress through M9b, pipeline diagrams, figures |
| [`docs2/`](docs2/) | Proposed SB-LN architecture diagrams |
| [`docs3/`](docs3/README.md) | Arch3 specification, equations, keep/reject rule |
| [`docs4/`](docs4/README.md) | Arch4A / 4B / 4C candidate diagrams and the M15 decision |

Compile a diagram with `tectonic <file>.tex` from that folder. A local tectonic binary is in `research_documentation/tools/`.

### Lock-time tables — [`runs/paper_tables/`](runs/paper_tables/README.md)

| File | Contents |
|---|---|
| `main_comparison.csv` | A0 / LN-Linear / Arch1 / Arch4C locked (mean±std) |
| `loss_ablation.csv` | L0 / PSC / BGTC / PSC_BGTC (mean±std) |
| `per_seed_all.csv` | Every seed row |
| `aims_checklist.json` | Four aims and evidence map |
| `locked_recipe.json` | Frozen architecture and loss hyperparameters |

These lock-time numbers are the M18 headline. They are not the final paper claim. Re-run `M21.ipynb` on the cluster to refresh them from `runs/m18|m19|m20`.

---

## Research lineage

| Stage | Outcome |
|---|---|
| GBLA / Arch1 | Full LN + linear head, 104,450 parameters. Seed-0 FaceShifter video AUC 92.91 at \(\lambda=0.01\) |
| Compact latent \(\theta=\theta_0+\alpha Wz\) | Failed; dropped |
| Arch2 (SB-LN + LN-value offsets) | Scratched after M12 |
| Arch3 | Rejected: NT 78.2 vs A0 81.2 |
| Arch4A angular centres, Arch4B frozen bottleneck | Rejected at the M15 gate |
| Arch4C score-space private latent | Kept; later locked as `PSC_BGTC` |
| PolarCLIP manuscript | IEEE SPS conference draft of the locked model |

The LN-tuning backbone recipe is prior art (GenD / LNCLIP-DF). Prototype heads, real-centred margins and batch calibration losses also have prior work. The literature check treats calibration of CLIP face-forgery detectors as the least-occupied area found in the first pass.

---

## Supervisor feedback (2026-12-10)

Source: [`../Feedback_Satyabrata_Working.docx`](../Feedback_Satyabrata_Working.docx). Decision recorded in the experiment log: Arch4C stays locked. Feedback is answered with analysis and evaluation.

| # | Point | Status |
|---|---|---|
| 1 | Meta-learn \((m_g,\rho_g)\) under LOGO / IRM / V-REx / GroupDRO | Not pursued; future work |
| 2a | Gradient analysis of \(\rho_g\) | Done (EXP-M28). \(\rho_g\) spread ≤ 0.09; training-time gradient gain |
| 2b | Derive PSC or drop it | Kept as an empirical term; weak ablation disclosed |
| 2c | Geometry study | Done (EXP-M28) |
| 2d | Component attribution | Done (EXP-M32). Fixed direction produces the calibration |
| 3 | Calibration headline vs TS and label smoothing | Analysed (EXP-M28, EXP-M30). In-domain result; comparable to LS + post-hoc TS |
| 4 | Test-time feature \(\to(m,\rho)\) map | Not pursued; future work |
| 5 | Stronger evaluation | LOGO (EXP-M31) and PEFT Pareto (EXP-M33) done. DFDC and c40 not on the cluster |

---

## How to use this repository

1. Read this file for the locked method and the claim boundary.
2. Use [`arch4c documentation/ARCH4C_EXPERIMENTAL_STATUS.md`](arch4c%20documentation/ARCH4C_EXPERIMENTAL_STATUS.md) for every reported number after the lock.
3. Use [`arch4c documentation/ARCH4C_EXPERIMENT_LOG.md`](arch4c%20documentation/ARCH4C_EXPERIMENT_LOG.md) for pre-registered decisions and M37 status.
4. Use executed notebook outputs when a Markdown table and a notebook disagree.
5. Do not retrain or retune the locked recipe from this machine. Cluster notebooks write under `runs/`.

---

## Open items

- EXP-M37 is prepared. No completed M37 result is recorded in the experiment log.
- PolarCLIP draft open items: [`PolarCLIP/journal_paper/PAPER_PLAN.md`](PolarCLIP/journal_paper/PAPER_PLAN.md).
- Local `runs/paper_tables/` holds the five lock-time files. Later CSVs named in the status report live with the cluster exports.
