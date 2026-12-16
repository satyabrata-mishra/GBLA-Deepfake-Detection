# Arch4C — Complete Technical and Research Documentation Report

**Document role:** Primary technical reference for journal preparation.  
**Implementation truth:** repository notebooks and `runs/paper_tables/` supersede narrative docs when they disagree.  
**Companion files:** `ARCH4C_MATHEMATICAL_FORMULATION.md`, `ARCH4C_ARCHITECTURE_DIAGRAM.md`, `ARCH4C_RESEARCH_CONTRIBUTIONS.md`, `ARCH4C_JOURNAL_METHODOLOGY.md`, `ARCH4C_EXPERIMENTAL_STATUS.md`.  
**Scope freeze:** No new architecture, loss terms, or training runs were performed for this documentation task.

> **Amendment 2026-12-11 (post-lock evaluation, EXP-M28 → EXP-M29; no training, architecture unchanged).**
> 1. **Reported head:** every Arch4C number now uses the exact training-set prototypes. External datasets were re-scored in M29;
>    M22b–M27b had used the EMA prototypes saved in `last.pt`. FF++/DFD/UADFV (M18) were already exact and are unchanged.
> 2. **Cross-dataset (8 external datasets):** Arch4C 91.76±0.25 vs Arch1 92.17±0.21 vs λ=∞ 91.78±0.82, i.e. on par, not superior.
> 3. **Calibration:** Arch4C (exact) has the best in-domain calibration (FF++ test ECE 10.3 vs 20.1 / 17.1) and the lowest mean
>    external ECE/Brier/NLL. The pre-registered headline rule failed (4 of 8 datasets), so calibration is reported as qualified analysis.
> 4. **Mechanism:** ρ_g is near-uniform (spread ≤ 0.09) and has a negligible effect at deployment. The geometry analysis (LN tuning
>    aligns the NT direction) is the stronger mechanistic result.
>
> Sections 9 and 12 carry inline notes where statements are superseded. Full tables: `ARCH4C_EXPERIMENTAL_STATUS.md` §6b–§6d;
> records: `ARCH4C_EXPERIMENT_LOG.md`.

> **Amendment 2026-12-14 (EXP-M30 → EXP-M31; architecture and locked recipe unchanged. The new training runs were the
> label-smoothing baselines and LOGO re-training of the locked recipe and the two baselines).**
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
>
> Full tables: `ARCH4C_EXPERIMENTAL_STATUS.md` §6e–§6f; records: `ARCH4C_EXPERIMENT_LOG.md` (EXP-M30, EXP-M31).

> **Amendment 2026-12-15 (EXP-M32 component ablations; architecture and locked recipe unchanged. New training runs: two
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
>
> Full tables: `ARCH4C_EXPERIMENTAL_STATUS.md` §6g; record: `ARCH4C_EXPERIMENT_LOG.md` (EXP-M32).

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
>
> Full tables: `ARCH4C_EXPERIMENTAL_STATUS.md` §6h–§6i; records: `ARCH4C_EXPERIMENT_LOG.md` (EXP-M33, EXP-M34).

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
>
> Full tables: `ARCH4C_EXPERIMENTAL_STATUS.md` §6j–§6k; records: `ARCH4C_EXPERIMENT_LOG.md` (EXP-M35, EXP-M36).

---

## 0. Repository investigation summary

### 0.1 Project layout (relevant)

| Path | Role |
|---|---|
| `M0.ipynb` | FF++ face-crop pipeline + CLIP param audit |
| `M1`–`M4` | LNCLIP / GBLA Arch1 lineage |
| `M8a/b`, `M9a/b` | DFD / UADFV crops + eval |
| `M9d`, `M22a/b` | Celeb-DF crops + extended metrics |
| `M15c` | Arch4C KEEP (architecture + \(\mathcal{L}_0\)) |
| `M16` | Loss sweep (L0, PSC, BGTC, CGSS, ARSD, …) |
| `M17` | Lock `PSC_BGTC` |
| `M18` | **Locked multi-seed Arch4C training** |
| `M19`/`M20`/`M21` | Ablations, baselines, table export |
| `docs4/arch4c_score_space.tex` | Diagrammatic / equation narrative |
| `runs/paper_tables/*` | Frozen metrics + `locked_recipe.json` |

There is **no separate `models/*.py` package** for Arch4C: the executable specification lives in Jupyter notebooks (especially `M18.ipynb`).

### 0.2 End-to-end pipeline (actual)

```
videos/frames → MTCNN face crops (224) → index CSV
    → FaceDataset (+ train aug) → CLIP ViT-L/14 (LN tune)
    → L2 CLS z → prototype score → (train: private temp/margin + locked loss)
    → deploy: shared (b,ρ), drop private → σ(ℓ) → video mean → metrics
```

### 0.3 Doc ↔ code discrepancies (explicit)

| Topic | Documentation / tex | Code (`M18`) | Resolution for this report |
|---|---|---|---|
| Shared \(\rho\) update | Grouped with Adam head params | **EMA only** after each step | Follow **code** |
| `enable_ln` helper | — | Named helper in `M22b`; M18 inlines same logic | Equivalent |
| `m_real`, `score_ema` | Absent from locked tex equations | Present in `Arch4CState` but **unused** in locked loss; not essential to deploy | **Not part of locked Arch4C** |
| CGSS / ARSD | Dropped in lock narrative | Exist in M16 only | **Not in locked model** |
| Mapping / projection MLP | Sometimes discussed in exploratory docs | **Not implemented** in Arch4C | Do not describe as existing |
| Celeb-DF protocol | Often “test list” in literature | M9d/M22 use **full** 888+5645 set unless filtered | State protocol explicitly |

---

## 1. Architecture overview: Arch4C

### 1.1 What Arch4C is designed to achieve

Arch4C is a **parameter-efficient** deepfake detector that:

1. Reuses a strong frozen CLIP representation,
2. Adapts via **full LayerNorm** fine-tuning (not SB-LN alone),
3. Classifies with a **prototype geometry head** (not a deployed linear layer),
4. Uses a **train-only generator-private score-space latent** \((m_g,\rho_g)\),
5. Optimizes a **locked multi-term loss** \(\mathcal{L}_0+\mathrm{PSC}+\mathrm{BGTC}\),
6. Deploys with \(P=102\,402<104\,450\) (Arch1 budget).

### 1.2 Problem addressed

Deepfake detectors that fully fine-tune large backbones are costly and may overfit compression/method cues. Pure “LN + linear” CLIP adapters are strong baselines but (in this project’s aims) were judged insufficient as the sole story for a journal contribution. Generator-specific adaptation (Arch1 GBLA LN-δ) helps but spends the linear head budget and places privacy in LN-offset space. Arch4C relocates privacy to **score space** and changes the head/loss.

### 1.3 High-level pipeline

See Mermaid diagrams in `ARCH4C_ARCHITECTURE_DIAGRAM.md` (overall, component, deploy). Stages S0–S14 match `docs4/arch4c_score_space.tex` and `M18` code paths.

### 1.4 Final classification

Deployed fake probability:

\[
\hat p=\sigma\!\left(\frac{(z-\bar m)^\top w-b}{e^{\rho}}\right),\quad z=\mathrm{norm}(E_{\theta}(x)).
\]

Video decision score = mean \(\hat p\) over crops. Thresholded metrics use 0.5 / EER / Youden thresholds in extended eval (`M22b`).

### 1.5 Why not conventional full fine-tuning

Full ViT-L fine-tuning updates \(\sim 10^8\) weights, increasing compute and overfitting risk on FF++-scale face crops. Arch4C keeps non-LN CLIP frozen (M0/M18), matching the project’s PEFT lineage (M1/M4) while differentiating the head, private latent, and loss from Arch1.

---

## 2. Dataset preprocessing and input pipeline

### 2.1 Datasets used

| Dataset | Role | Crop notebook | Index |
|---|---|---|---|
| FaceForensics++ c23 | Train / val / in-domain test | `M0` | `index/ffpp_c23.csv` |
| DFD | External | `M8a` | `index/dfd_c23.csv` |
| UADFV | External | `M9a` | `index/uadfv.csv` |
| Celeb-DF-v2 | External (extended) | `M9d` (+ `M22a` index refresh) | `index/celebdf_v2.csv` |

Manipulation categories on FF++: Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter (+ original). **Train generators:** first four only.

### 2.2 Split methodology and leakage

- Labels and splits are **video-level** in indices; frame rows inherit `video_id`.
- Metrics aggregate by video (mean probability) before AUC.
- FaceShifter excluded from training generators.
- Round-robin sampler forms batches from one fake generator + reals (`M18`), reducing generator imbalance.

### 2.3 Video / frame handling

| Operation | Implemented? | Parameters | Notes |
|---|---|---|---|
| Decode video / use `frames_all` | Yes (M0); CDF uses pre-extracted frames (M9d) | — | |
| Frames per video | Yes | **32** | Uniform linspace indices |
| Variable length | Yes | `min(k,n_frames)` style sampling | |
| Corrupted videos | Yes | `_failed` markers / skip | Soft in cross-set notebooks |
| Temporal models (RNN/TimeSformer) | **No** | — | Frame-independent CLIP |

### 2.4 Image / face preprocessing

| Step | Params | Why | IO dims |
|---|---|---|---|
| MTCNN detect | `min_face_prob=0.9`, `keep_all=True` | Focus on face region | frame → box |
| Square crop | scale **1.3×** | Context around face | box → crop |
| Resize | **224×224** | CLIP input | → \(224^2\) RGB |
| Store | PNG | Lossless crops | uint8 |
| JPEG round-trip (DFD/UADFV/CDF prep) | quality/subsampling from M8a `pipeline.json` | Match FF++ JPEG stats | RGB↔JPEG |
| Train aug | flip, affine, blur, jitter, **JPEG 40–100** | Robustness | tensor |
| Normalize | CLIP mean/std (OpenAI) | Match pretraining | float \(B\times3\times224\times224\) |

**Not implemented as model input:** learned face alignment networks beyond MTCNN boxes; frequency-domain preprocessing branches; audio.

### 2.5 Preprocessing flow diagram

See `ARCH4C_ARCHITECTURE_DIAGRAM.md` §4.

---

## 3. Backbone architecture and feature extraction

### 3.1 Exact variant

- Library: **OpenCLIP**
- Arch string: `"ViT-L-14"`
- Weights: `"openai"`
- `force_quick_gelu=True`
- `visual.proj = None` (width-d CLS retained)

### 3.2 Dimensions verified in-repo (`M0.ipynb`)

| Quantity | ViT-L/14 |
|---|---:|
| `transformer.width` | **1024** |
| LayerNorm modules | **50** |
| LayerNorm parameters | **102400** |
| Linear head if trained | \(2\cdot 1024+2=2050\) |
| Arch1 adapted \(P\) | \(104450\) |

### 3.3 Standard OpenCLIP ViT-L/14 structure (config-level)

The following are the standard OpenAI CLIP ViT-L/14 design parameters consumed via OpenCLIP (patch/depth/heads are **not re-printed as custom code** but define the frozen tower):

| Item | Standard ViT-L/14 |
|---|---|
| Input resolution | 224 |
| Patch size | 14 |
| Tokens | \(16\times16+1\) CLS |
| Depth | 24 |
| Heads | 16 |
| Width / MLP | 1024 / 4096 |

**Status:** width & LN counts are **code-verified**; patch/depth/heads follow the loaded OpenCLIP model definition. If a camera-ready paper needs a primary citation for these, cite the CLIP/OpenCLIP model card [CITATION NEEDED] rather than inventing measurements.

### 3.4 Feature used

Only the **CLS embedding after the visual transformer**, L2-normalized. No multi-layer fusion, no patch-token pooling beyond CLS, no text tower.

### 3.5 Frozen vs trainable

- **Frozen:** all non-`nn.LayerNorm` encoder weights; `model.head` linear layer.
- **Trainable:** all LN \(\gamma,\beta\) packed as \(\theta\); plus head scalars \(b\) (Adam) and private/deploy temperatures as specified in §5–7.
- **Gradients** do not update frozen weights (`requires_grad_(False)` then LN enable).

---

## 4. Complete Arch4C components

### 4.1 Component inventory (verified)

| Component | Exists? | Trainable params | Deployed? |
|---|---|---:|---|
| Frozen CLIP ViT-L/14 | yes | 0 | yes (weights) |
| Full LayerNorm tuning | yes | 102400 | yes |
| Prototype buffers \(c_r,c_f\) | yes | 0 (buffers) | yes (stored) |
| Shared \(b,\rho\) | yes | 2 | yes |
| Private \((m_g,\rho_g)\) | yes | 8 train-only | **no** |
| Linear classifier | present in `Detector` | 0 (frozen) | unused |
| Mapping / projection MLP to private space | **no** | — | — |
| LN-δ / GBLA δ | **no** (Arch1 only) | — | — |
| SB-LN bottleneck | **no** (A0 / rejected paths) | — | — |

### 4.2 Private latent space — detailed

**What it is:** For each \(g\in\mathcal{G}_{\mathrm{train}}\), two scalars \((m_g,\rho_g)\). Total dimensionality **8**, not a high-dim embedding space.

**Construction / init:** `m_g=MARGIN0=0.1`, \(\rho_g=\log(\mathtt{TAU\_INIT})=\log 0.1\).

**How features map into it:** Features \(z\) are **not projected** into a private subspace. Instead, private scalars modulate:

- temperature of \(\ell\) via \(\rho_g\),
- margin penalty vs \(c_r\) via \(m_g\),
- PSC coupling,
- \(\lambda(m_g^2+\rho_g^2)\),
- BGTC through \(\hat p=\sigma(\ell(\cdot;\rho_g))\).

**Difference from CLIP space:** CLIP space remains shared (\(z\in\mathbb{S}^{1023}\)). Privacy is **policy on scores**, not a second feature encoder.

**Train vs deploy:** Train uses \(\rho_g\); deploy uses EMA-tracked \(\rho\); all \((m_g,\rho_g)\) discarded (`predict_probs`).

**If removed:** Model reduces toward shared-temperature prototype classifier with \(\mathcal{L}_0\) terms that reference \(m_g\) needing replacement/removal; aims 3 and part of loss novelty vanish. Empirically, loss ablations without PSC/BGTC (still with private in \(\mathcal{L}_0\)) are weaker on NT (`loss_ablation.csv`).

**Claims support:** Implementation supports “private linked to loss” (aim 3). It does **not** support claims of a learned high-dimensional private manifold or a mapping network.

### 4.3 Prototype head

Purpose: replace linear \(W\in\mathbb{R}^{2\times d}\) with geometry from class centroids + scalars \((b,\rho)\).  
Necessity for aims: satisfies “not LN+linear alone.”  
Removal effect: would revert toward Arch1-style linear head (and typically +2050 params if trained).

### 4.4 LayerNorm modifications

**No architectural LN rewrite.** Standard CLIP LNs; training enables `requires_grad` on all of them (full LN, not SB-LN, not LN-δ).

---

## 5. Loss function

Full derivation: `ARCH4C_MATHEMATICAL_FORMULATION.md` §6.

**Locked total:**

\[
\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathcal{L}_{\mathrm{PSC}}+\kappa_{\mathrm{BGTC}}\mathcal{L}_{\mathrm{BGTC}}
\]

implemented as `arch4c_loss_locked` in `M18.ipynb`.

| Term | Class | Role |
|---|---|---|
| CE on \([0,\ell]\) | Standard | Classification |
| Align / uniform | Adopted | Hypersphere structure |
| Margin + \(\lambda\) pen | Modified / design | Private-aware |
| PSC | Designed in-project | Couple \(m_g,\rho_g\) |
| BGTC | Designed in-project | Calibrate batch probs via temp |

**Gradient recipients:** \(\theta\), \(b\), active \(m_g,\rho_g\). Prototypes stop-grad EMA. Shared \(\rho\) EMA-only.

**Not in locked loss:** CGSS, ARSD (M16 only).

---

## 6. Training strategy and optimization

| Item | Value | Source |
|---|---|---|
| Optimizer | Custom Adam slots, no WD | `adam_step` / `AdamSlots` |
| LR | cosine \(3\mathrm{e}{-4}\to1\mathrm{e}{-5}\), warmup 1 ep | `lr_at` |
| Epochs | 10 | `EPOCHS` |
| Batch | 128 | `BATCH_SIZE` |
| Steps/epoch | 900 | assert in `M18` |
| AMP | bf16 in `encode` | `autocast` |
| Grad clip | not in locked train_step | — |
| Seeds | 0/1/2; seed0 may reuse M17 | `REUSE_SEED0_FROM_M17` |
| Augment | on | `AUGMENT=True` |
| Checkpoint | `last.pt`, `epoch_XX.pt` | `save_atomic` |
| Early stop | not used for locked export | fixed 10 ep |
| Selection | final epoch eval AUCs | `results.json` |

### 6.1 Parameter table (from implementation)

| Component | Total | Trainable | Frozen |
|---|---:|---:|---:|
| Backbone non-LN | ~304M−102.4k (order \(10^8\)) | 0 | all |
| LayerNorms | 102400 | 102400 | 0 |
| Private latent scalars | 8 | 8 (train) | discarded deploy |
| Mapping network | 0 | 0 | — |
| Linear head | 2050 | 0 | 2050 |
| Shared \(b,\rho\) | 2 | 2* | 0 |
| Prototypes | 2048 floats | 0 (buffers) | n/a |
| **Deployed trainable** | | **102402** | |
| **Train optimized** | | **102410** | |

\*Shared \(\rho\) is trainable in the sense of being updated (EMA), not Adam.

**Vs full fine-tuning:** trainable fraction \(\approx 102402 / \sim3\times10^8 \approx 0.03\%\) (order-of-magnitude; exact tower total from M0 table when exported).  
**Vs Arch1:** \(102402/104450\) deployed ≈ **98.04%** of Arch1’s deployed count (absolute reduction 2048).

---

## 7. Complete forward pass

### 7.1 Execution order (deploy)

1. Load face crop uint8 \(224\times224\times3\).  
2. `x ← x/255`; subtract CLIP mean; divide CLIP std → \((1,3,224,224)\).  
3. `h ← encoder(x)` (LN uses trained \(\theta\)).  
4. `z ← h/\|h\|_2`.  
5. Build \(w,\bar m\) from stored prototypes.  
6. `s ← (z-\bar m)\cdot w`; `\ell ← (s-b)/e^{ρ}`.  
7. `\hat p ← σ(ℓ)`.  
8. Average `\hat p` over frames of a video.  
9. Metrics from scores vs labels.

### 7.2 Pseudocode (matches M18 / M22b)

```text
# deploy
set_flat(theta)
z = normalize(encoder(x))
cr, cf = normalize(proto.real), normalize(proto.fake)
w, mbar = normalize(cf - cr), 0.5 * (cr + cf)
logit = ((z - mbar) @ w - b) / exp(rho)
p = sigmoid(logit)
```

```text
# train step (generator g)
set_flat(theta)
z = normalize(encoder(x))
loss = arch4c_loss_locked(z, y, g, state, b, rho_g, m_g)
loss.backward(); adam(theta,b,m_g,rho_g)
EMA update proto; rho <- 0.99*rho + 0.01*rho_g
```

### 7.3 Compact math

\[
\hat y = f_{\theta,b,\rho,c_r,c_f}(x)
=\sigma\!\left(\frac{(\mathrm{norm}(E_\theta(x))-\bar m)^\top w - b}{e^\rho}\right).
\]

---

## 8. Research contributions and novelty

See full triage in `ARCH4C_RESEARCH_CONTRIBUTIONS.md`.

**Short verdict:**

- **Solid engineering aims met** (4/4 in `aims_checklist.json`).  
- **Strongest differentiators vs Arch1:** prototype head; score-space private; PSC+BGTC lock; \(P=102402\).  
- **Must not over-claim:** CLIP, LN tuning, CE, align/uniform, deploy-discard pattern.  
- **Lit. search still required** before “first to propose PSC/BGTC” language.

---

## 9. Experimental results and current evidence

See `ARCH4C_EXPERIMENTAL_STATUS.md` for full tables.

**Headline (n=3, video AUC):** Arch4C seen **96.85±0.11**, NT **89.42±0.19**, FSh **92.00±0.96**, DFD **96.65±0.10**, UADFV **99.26±0.33**.

> *Amendment 2026-12-15 (EXP-M32):* with a paired video bootstrap the NT difference is +1.91 [−0.39, 4.11] vs λ=∞ (CI contains 0)
> and +2.97 [0.79, 4.94] vs Arch1. Neither the fixed prototype direction nor the per-generator scalars is necessary for NT AUC.

> *Amendment 2026-12-16 (EXP-M33):* at ~100k parameters LoRA-S reaches seen 97.46±0.12 and NT 91.80±0.19, so the headline AUCs
> are at parity with PEFT (seen Δ −0.61 [−1.34, 0.11]); Arch4C's FF++ test ECE (10.30) is lower than LoRA (11.99), adapters (14.22)
> and VPT-deep (16.64), all CIs below 0. DF-40 shares source videos with FF++ (EXP-M34) and is reported as generator shift.

> *Amendment 2026-12-16 (b) (EXP-M35, EXP-M36):* on the 8 external datasets Arch4C's mean ECE (14.38) is level with LoRA-S (14.13,
> Δ +0.25 [−0.35, 0.81]) and below Adapter-S and VPT-deep-S; mean AUC 91.72 vs 92.17 for LoRA-S. In 558 F2F/NT videos the fake crops
> are stretched by ≈ 2.7% (M0 defect); re-cropping the affected test videos changes no result significantly (no geometry cue).

**Loss ablation:** PSC_BGTC best on NT/DFD among L0/PSC/BGTC/joint.

**Celeb-DF (M22b, full set):** Arch4C trails λ=∞/Arch1 on AUC with n=2 seeds; high precision / lower recall@0.5 — calibration story. **Not** yet a locked paper number without seed0 + protocol note.

> *Superseded 2026-12-11:* seed 0 was restored (n = 3) and the official 518-video list was evaluated (M22c). With the exact head (M29),
> Arch4C reaches Celeb-DF-518 90.58±1.42 vs Arch1 92.34±0.60 vs λ=∞ 92.62±0.78, which is significantly lower. Results for all 8 external
> datasets are in `ARCH4C_EXPERIMENTAL_STATUS.md` §6b.

**Unavailable locally unless synced:** raw `runs/m18/*/history`, cluster-only `celebdf_*.csv` copies.

---

## 10. Comparison with existing research

### 10.1 In-repository lineage

| Prior | Relation |
|---|---|
| LNCLIP-style LN tuning (M1) | Backbone PEFT adopted |
| Arch1 GBLA (M4) | Main in-repo baseline; private δ on LN; linear head; \(P=104450\) |
| Arch3 PFAL (docs3) | Rejected (NT gate fail) |
| Arch4A/4B (docs4) | Alternative private loci; 4C selected after M15c KEEP |

### 10.2 External literature

Repository **does not** contain a curated BibTeX of GenD / other SOTA detectors sufficient to auto-write a related-work section.  
**Required before submission:** verified citations for CLIP, OpenCLIP, FaceForensics++, Celeb-DF, DFD, UADFV, LNCLIP-DF / GenD-style CLIP detectors, hypersphere align-uniform, prototype classifiers, temperature scaling.  
**Do not fabricate.**

---

## 11. Ablation study requirements

### 11.1 Already executed (artifacts exist)

| Ablation | Artifact |
|---|---|
| L0 vs PSC vs BGTC vs PSC_BGTC | `loss_ablation.csv`, M16/M17/M19 |
| Arch4C vs Arch1 vs λ=∞ vs A0 | `main_comparison.csv`, M18/M20 |
| Multi-seed | M18/M19/M20 |

### 11.2 Recommended additional

| Experiment | Hypothesis | Metric |
|---|---|---|
| Prototype vs linear under identical LN+L0 | Head choice drives NT | NT/DFD AUC |
| Shared \((m,\rho)\) vs per-gen private | Private locality matters | NT |
| Official CDF test list | Protocol-matched generalization | video AUC/EER |
| ≥5 externals same crops | Broad OOD claim | mean±std |
| Thresholded metrics on FF++/DFD | Journal completeness | AP/EER/F1 |

Do **not** claim ablations completed unless rows exist in artifacts.

---

## 12. Limitations and potential improvements

**Architectural**

- Private latent is extremely low-dimensional (scalars); may under-express hard generators.  
- Prototype EMA can lag under distribution shift; final exact refresh mitigates but is train-set based.  
- Shared deploy \(\rho\) via EMA may miscalibrate on external sets (visible in Celeb-DF Acc@0.5 vs bal-acc pattern).
  *Amendment 2026-12-11:* M28b/M28c show that the deployment temperature has a negligible effect (≤ 1.2 ECE points across all ρ_g
  choices). The large miscalibration seen with `last.pt` came from the EMA prototypes; with exact prototypes Arch4C is the best
  calibrated model on average (§6c of the status report).

**Data / generalization**

- Heavy reliance on FF++ face-crop artifacts; JPEG aug helps but does not guarantee cross-dataset invariance.  
- Celeb-DF full-set eval ≠ community test-list protocol.  *(Resolved: M22c official 518-video list; M29 exact head.)*  
- FSh gains not robustly better than Arch1.
  *Amendment 2026-12-14:* LOGO over all five generators (EXP-M31) puts Arch4C at parity with λ=∞ and Arch1 on unseen
  generators. Cross-generator generalisation is not a contribution.
- *Amendment 2026-12-15:* the NT gain over λ=∞ is not significant at the test-set level (+1.91 [−0.39, 4.11], EXP-M32).
- *Amendment 2026-12-16:* PEFT baselines at a matched budget (EXP-M33) match Arch4C's seen-generator AUC (LoRA is higher on NT);
  Arch4C keeps the calibration advantage. DF-40 overlaps FF++ sources (EXP-M34), so it is not an independent cross-dataset test.
  279 Face2Face/NeuralTextures videos have narrower frames than their targets; the effect on their crops is not measured.
- *Amendment 2026-12-16 (b):* external calibration is not better than LoRA at the same budget (EXP-M36 C3 not supported); Arch4C
  scores real videos as more fake than every other model on external data. The narrower F2F/NT frames are centre crops, so M0
  stretched 558 fake videos' crops (≈ 2.7%); the corrected re-crop test (EXP-M36 R) shows no geometry cue. To be disclosed.

**Optimization**

- Fixed 10 epochs, no systematic early stopping.  
- Custom Adam without WD — atypical vs AdamW; sensitivity unreported.  
- Seed0 reuse from M17 is convenient but must be disclosed.

**Loss**

- Align/uniform add several hyperparameters.  
- BGTC targets \((\varepsilon,1-\varepsilon)\) assume batch class presence.  
- PSC quadratic coupling is heuristic.

**Improvements (documentation only; not implemented here)**

- Official-split re-evals; richer metrics on all sets; lit-backed positioning of PSC/BGTC; optional learned calibration layer **only if** a future study justifies changing the locked recipe.

---

## 13. Journal methodology section

A polished draft suitable for manuscript refinement is provided separately:

**`ARCH4C_JOURNAL_METHODOLOGY.md`**

It covers problem formulation through parameter efficiency using formal language and the locked equations only.

---

## 14. Answers to the steering questions

| Question | Answer (implementation-grounded) |
|---|---|
| What is Arch4C? | Full-LN CLIP adapter + prototype head + train-only score-space private \((m_g,\rho_g)\) + locked \(\mathcal{L}_0+PSC+BGTC\). |
| How does every component work? | §§3–7 and math companion. |
| Why introduced? | Meet four aims; improve NT vs Arch1 without exceeding 104450 deploy params. |
| Math inside? | Math companion; `arch4c_loss_locked`. |
| Loss ↔ private? | \(\rho_g\) in CE temp; \(m_g\) in margin & PSC; both in \(\lambda\) pen; BGTC via \(\hat p(\rho_g)\). |
| Which params trainable? | LN θ + \(b\) + private (train) + EMA \(\rho\); linear head frozen. |
| PEFT? | Deploy 102402 ≪ full FT; slightly under Arch1. |
| Own contributions? | See contributions doc — cautious novelty grading. |
| Diff vs priors? | Vs Arch1: no LN-δ, no linear head, new private locus & losses. |
| Evidence? | `paper_tables` + M22b outputs. |
| Still needed? | CDF protocol/seed fixes; more externals; lit. review; richer metrics on FF++/DFD. |

---

## Appendix A — Critical code anchors

| Symbol / behavior | Anchor |
|---|---|
| Settings / κ | `M18.ipynb` cell “1.1 Settings” |
| `Arch4CState` | `M18.ipynb` “3.2 Arch4C state” |
| `arch4c_loss_locked` | `M18.ipynb` “4.1 Helpers” |
| Train loop | `M18.ipynb` “5.1 Train locked…” |
| Deploy predict | `M18.predict_probs`, `M22b.predict_arch4c` |
| Locked JSON | `runs/paper_tables/locked_recipe.json` |
| Aims | `runs/paper_tables/aims_checklist.json` |

## Appendix B — Integrity statement

All numerical results quoted in companion experimental status files are copied from repository CSVs or notebook outputs. Parameter counts match runtime asserts (`P == 102_400`, deploy `P+2`). No architectural component was invented for narrative completeness; absences (mapping nets, SB-LN, LN-δ in Arch4C) are stated explicitly.
