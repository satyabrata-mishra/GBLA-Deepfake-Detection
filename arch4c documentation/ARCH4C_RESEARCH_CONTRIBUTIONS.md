# Arch4C — Research Contributions and Novelty Analysis

**Integrity rule:** Implemented ≠ novel. Claims below are graded by (i) code evidence, (ii) distinction from Arch1/GBLA and standard PEFT/CLIP practice, (iii) required external validation.

Primary evidence: `M15c`–`M21`, `docs4/arch4c_score_space.tex`, `runs/paper_tables/aims_checklist.json`.

> **Amendment 2026-12-11 — claim status after EXP-M28 → EXP-M29** (see `ARCH4C_EXPERIMENT_LOG.md`):
>
> | Claim | Status |
> |---|---|
> | In-domain hard-generator gain (FF++ NT 89.42±0.19 vs 86.45 / 87.51) | Supported (in-domain; NT is a seen generator; selection gates used FF++ test) |
> | Cross-dataset superiority | **Not supported.** On par over 8 external datasets (91.76 vs 92.17 / 91.78); significantly worse on Celeb-DF, FakeAVCeleb, OpenForensics |
> | Calibration | Qualified finding: best in-domain ECE and lowest mean external ECE/Brier/NLL; pre-registered headline rule failed (4 of 8) |
> | ρ_g as a per-generator calibration mechanism | **Not supported.** ρ_g is near-uniform (spread ≤ 0.09); deployment temperature has a negligible effect; describe it as a training-time gradient gain |
> | PSC derived from first principles | **Not supported.** Keep it as an empirical term and disclose the weak ablation (decision 2026-12-10) |
> | Geometry: LN tuning aligns generator directions; prototype direction closer to NT/FSh | Supported descriptively (EXP-M28 R8; caveat: w is a mean difference by construction) |
>
> **Amendment 2026-12-14 — after EXP-M30 → EXP-M31:**
>
> | Claim | Status |
> |---|---|
> | Cross-generator generalisation (LOGO, 5 folds × 3 seeds) | **Not supported, parity.** Held-out mean 87.29 vs 87.39 (λ=∞) / 87.94 (Arch1); bootstrap CIs contain 0 |
> | In-domain advantage | **Strengthened:** seen-generator AUC is higher on all five LOGO training sets (+1.09 / +0.90, CIs exclude 0) |
> | Calibration vs label smoothing | Qualified: better than raw LS; comparable to LS + post-hoc TS (pre-registered rule failed narrowly, 14.42 vs 14.20) |
> | Held-out calibration under LOGO | Exploratory only: lower mean ECE (16.0 vs 18.8 / 19.4) but fold-dependent |
> | Unseen-generator behaviour explained by the head/loss | **No.** An unseen NT lands on the real side for all three models (t ≈ 0.1); the pattern comes from the feature space |
>
> **Amendment 2026-12-15 — after EXP-M32 (component ablations):**
>
> | Claim | Status |
> |---|---|
> | In-domain NT gain (row 1 of the 2026-12-11 table) | **Qualified.** Paired video bootstrap: +1.91 [−0.39, 4.11] vs λ=∞ (CI contains 0), +2.97 [0.79, 4.94] vs Arch1. Consistent across seeds, significant vs Arch1 only |
> | The prototype head produces the NT gain | **Not shown.** A learned direction gives the same NT AUC (Δ −0.18 [−1.55, 1.13]) |
> | Per-generator private scalars produce the NT gain | **Not shown.** One shared pair gives the same NT AUC (Δ +0.26 [−0.11, 0.70]) |
> | The prototype head produces the calibration | **Supported (pre-registered secondary metric).** Learned direction: FF++ test ECE 18.38 vs 10.30 (Δ −8.08 [−8.56, −6.87]) |
> | Per-generator scalars help calibration | Small: ECE 11.64 vs 10.30 (Δ −1.34 [−1.80, −0.62]); no AUC effect |
>
> **Amendment 2026-12-16 — after EXP-M33 (PEFT Pareto) and EXP-M34 (CPU diagnostics):**
>
> | Claim | Status |
> |---|---|
> | Better calibrated than PEFT at a matched budget (~100k) | **Supported (pre-registered C1).** ECE 10.30 vs LoRA 11.99, adapters 14.22, VPT-deep 16.64; all CIs below 0 (LoRA: −1.69 [−2.50, −0.33]) |
> | More accurate on seen generators than PEFT at a matched budget | **Not supported (pre-registered C2): parity.** LoRA −0.61 [−1.34, 0.11], adapters +0.11 [−0.50, 0.78], VPT-deep −0.25 [−0.90, 0.37] |
> | Seen-generator accuracy above the LN + linear baselines | **Qualified.** Significant on the LOGO pooled test (+1.09 [0.53, 1.64] vs λ=∞); on the standard fold +0.54 [−0.12, 1.13] vs λ=∞, +0.78 [0.12, 1.36] vs Arch1 |
> | Pareto efficiency at ~100k | Descriptive: no model with P ≤ 102,402 is better on both seen AUC and ECE; LoRA at 4× P (one seed) is |
> | DF-40 as an independent cross-dataset result | **No.** DF-40 shares source videos with FF++ (EXP-M34); report it as generator shift |
> | Fairness across ethnicities (FakeAVCeleb) | Not claimed. Arch4C is slightly lower than both baselines in every group |
>
> **Amendment 2026-12-16 (b) — after EXP-M35 (CPU follow-up checks) and EXP-M36 (PEFT external calibration, re-crop test):**
>
> | Claim | Status |
> |---|---|
> | Better calibrated than PEFT on the 8 external datasets (~100k) | **Not supported (pre-registered C3).** Mean ECE 14.38 vs LoRA-S 14.13 (+0.25 [−0.35, 0.81]); lower than Adapter-S (−1.78) and VPT-deep-S (−3.22), CIs below 0 |
> | Calibration advantage over PEFT | **In-domain (FF++) only.** Externally: among the best-calibrated, not uniquely so; per-dataset ECE follows Arch4C's higher P(fake) on reals (0.36 vs 0.21–0.31) |
> | Lowest external Brier score | Secondary, not pre-registered: 11.67, CIs below 0 vs every S-budget model and both baselines; level with LoRA-M / Adapter-M |
> | Results free of the M0 crop defect | **Tested (pre-registered R): no geometry cue.** 558 F2F/NT fake videos have crops stretched by ≈ 2.7%; correcting the affected test crops changes AUC by ≤ 0.08 (F2F) and ≤ 0.73 (NT), CIs contain 0. Must be disclosed |
> | DF-40 AUC inflated by FF++ reals seen in training | **No.** With FF++-test-id reals only: 92.22 vs 92.33 (Arch4C); comparison unchanged |

---

## 1. Four project aims (as coded)

From `aims_checklist.json`:

| Aim | Statement | How Arch4C meets it (implementation) | Met? |
|---|---|---|---|
| 1 | Not LN + linear alone | Full LNs + **prototype/cosine head**; linear head frozen/unused | Yes |
| 2 | New loss | Locked \(\mathcal{L}_0+\mathrm{PSC}+\mathrm{BGTC}\) | Yes (as *project* aim; novelty ≠ automatic) |
| 3 | Private linked to loss | \((m_g,\rho_g)\) enter CE temp, margin, PSC, BGTC, \(\lambda\) penalty; discarded at deploy | Yes |
| 4 | \(P<104450\) | Deployed **102402** | Yes |

These aims are **engineering success criteria**, not a peer-review novelty certificate.

---

## 2. Contribution triage table

| Contribution | Existing approach | Our approach | Actual difference | Evidence in code | Novelty confidence |
|---|---|---|---|---|---|
| Frozen CLIP + tune LayerNorms | LNCLIP-DF / PEFT LN tuning | Same backbone policy | **None** (adopted) | `M18` LN `requires_grad`; `M0` param report | **Low** — established |
| Linear real/fake head on CLS | Standard | **Not used** at deploy | We **remove** linear head | `model.head.requires_grad_(False)` | N/A (absence) |
| Generator-balanced training / GBLA δ | Arch1 / M4 | Not used in Arch4C | Private locus moved off LN-δ | `M4` vs `M18` | Arch1 is prior in-repo |
| Prototype / centroid classifier | Metric learning, ProtoNets, cosine classifiers | EMA \(c_r,c_f\) define \(w,\bar m\); only \(b,\rho\) scalar head params | Adaptation to CLIP deepfake setting | `Arch4CState.head_parts` | **Medium-low** — adaptation |
| Align + uniform regularizers | Wang et al.–style hypersphere losses (literature) | Weighted into \(\mathcal{L}_0\) | Adoption + coefficients | `arch4c_loss_locked` | **Low** — adopted |
| Score-space private \((m_g,\rho_g)\) | Arch1: high-dim LN-δ; Arch3: feature δ (rejected) | **2 scalars/generator** on margin & log-temp | New *locus* vs prior arches in this project | `state.m`, `state.rho_g` | **Medium** — project-novel; needs lit. check vs other “generator adapters” |
| Private in CE temperature | Temperature scaling (known) | Per-generator \(\rho_g\) inside train CE | Generator-conditioned temp + deploy EMA \(\rho\) | `head_logit(..., rho_g)` | **Medium-low** |
| Private margin vs \(c_r\) | Soft margins / prototype margins | \(\mathrm{ReLU}(z\cdot c_r-m_g)\) on fakes | Tied to private \(m_g\) | `l_margin` in loss | **Medium-low** |
| PSC \((m_g-\alpha\rho_g-\gamma)^2\) | Unclear prior with this exact coupling | Locked coupling of private axes | Explicit quadratic coupling | `extra_psc` | **Medium** — claim only after lit. search |
| BGTC batch probability targets | Calibration / logit adjustment literature | Batch-mean \(\hat p\) targets \(\varepsilon\), \(1-\varepsilon\) via private temp | Calibration pressure on \(\rho_g\) | `extra_bgtc` | **Medium** — claim only after lit. search |
| Joint lock \(\mathcal{L}_0+PSC+BGTC\) | Ablation-selected combo (M16→M17) | Frozen recipe | Empirical recipe, not a theorem | `locked_recipe.json`, M17/M18 | **Medium** as *system*; components need separate credit |
| Deploy discard of private | GBLA deploy \(\theta_s\) only | Discard \((m_g,\rho_g)\); keep LN+\(b,\rho\)+protos | Same *pattern*, different state | `predict_probs` | **Low** as pattern; **medium** as instantiated |
| Param cut 104450→102402 | Arch1 budget | Drop linear 2050; add 2 scalars | −2048 net vs Arch1 deploy | asserts in M18 | **Low** as PEFT idea; **factual** as count |
| Full-LN without LN-δ | Full LN baselines (M4 λ=∞) | Full LN + new head/loss/private | Differs from Arch1’s LN-δ | M15c KEEP vs Arch1 | Architectural choice |

---

## 3. Category summary

### A. Architectural
- **Potentially claimable:** prototype head replacing linear head on full LNs; score-space private latent \((m_g,\rho_g)\); train/deploy split for that latent.
- **Not claimable as novel alone:** CLIP ViT-L/14, LayerNorm fine-tuning, L2-normalized CLS.

### B. Optimization
- **Factual efficiency:** deployed \(102402<104450\).
- **Not novel PEFT theory:** selective LN tuning is prior art; custom `AdamSlots` is an implementation detail.

### C. Loss
- **Potentially claimable (with lit. diligence):** PSC, BGTC, and their joint lock with private-aware \(\mathcal{L}_0\).
- **Not claimable:** CE, align, uniform, plain \(\lambda\) weight decay on adapters (standard forms).

### D. Methodological
- Video-level crops, 32-frame protocol, generator round-robin — **pipeline engineering**, largely shared with M0/M8a/Arch1 experiments.
- Gate NT≥81.21, DFD≥95.5 — **experimental policy**, not a scientific contribution.

---

## 4. Adopted / modified / new (checklist)

| Item | Class |
|---|---|
| OpenAI CLIP ViT-L/14 via OpenCLIP | Adopted |
| Full LayerNorm fine-tuning | Adopted |
| Align / uniform | Adopted |
| Prototype geometry | Modified / adapted |
| Generator-private training signal | Modified (locus changed from GBLA δ) |
| PSC | Designed here (verify literature) |
| BGTC | Designed here (verify literature) |
| Locked PSC_BGTC recipe + κ | Empirical contribution of this project |

---

## 5. Evidence required to substantiate novelty claims

For each **Medium** item:

1. **Literature search memo** covering: temperature scaling, generator-conditioned adapters, prototype CLIP deepfake detectors, batch calibration losses, margin–temperature coupling.
2. **Ablations already partially available:** `loss_ablation.csv` (L0 / PSC / BGTC / PSC_BGTC). Keep citing mean±std, not single seeds.
3. **Baselines already available:** Arch1 GBLA λ=0.01, full LN λ=∞, A0 SB-LN (`main_comparison.csv`).
4. **Still needed for strong claims:**
   - Official Celeb-DF **test-list** protocol (current M22b uses full 6533-video set). *(Done: M22c; exact head in M29.)*
   - Arch4C seed parity on every external set when comparing to 3-seed baselines. *(Done: n = 3 on all 8 external datasets.)*
   - Explicit “prototype head only” vs “+private” vs “+PSC/BGTC” narrative tied to M19.
   - Comparison to published SOTA numbers **only under matched protocols**.

---

## 6. Recommended experiments to validate each claim

| Claim | Experiment | Hold fixed | Success signal |
|---|---|---|---|
| Prototype head helps | Full LN + linear vs Full LN + prototype (\(\mathcal{L}_0\) only) | Data, seeds, LR | NT/DFD uplift |
| Private \((m_g,\rho_g)\) helps | Prototype + shared \((m,\rho)\) only vs per-gen private | Head, L0 | NT uplift + stable DFD |
| PSC helps | L0 vs L0+PSC (exists in M19) | Arch4C | NT/DFD vs L0 |
| BGTC helps | L0 vs L0+BGTC (exists) | Arch4C | calibration-sensitive metrics + NT |
| Joint lock | vs singles (exists) | — | Beats both singles on (NT, DFD) — **already used as lock rule** |
| Generalization | Official CDF test list; ≥5 external sets | Locked recipe | Mean±std vs Arch1/λ=∞ — *done (M29): on par, not better* |
| Cross-generator | LOGO, 5 folds × 3 seeds, paired bootstrap | Locked recipe + baselines | *Done (M31): parity, not better* |
| Calibration vs regularisation | Label-smoothing baseline ε 0.1 / 0.2 | λ=∞ recipe | *Done (M30): better than raw LS; comparable to LS + TS* |

---

## 7. Overlap risk with prior work (incomplete lit. review)

**Verified in-repo priors:** Arch1 GBLA (M4), LNCLIP-style LN tuning (M1), Arch3 rejected PFAL path (docs3), Arch4A/4B alternatives (docs4).

**Not verified in repository:** exhaustive related-work list for PSC/BGTC analogues, GenD and other CLIP deepfake detectors’ exact heads, proprietary PEFT variants.

**Action before journal submission:** complete Section 11 literature pass; do **not** invent citations. Until then, phrase claims as: *“Within our experimental lineage, Arch4C relocates the private latent from LN-offsets to score-space scalars and introduces PSC/BGTC…”* rather than *“We are the first to…”*.

---

## 8. What not to claim

- That Arch4C invents CLIP or LayerNorm tuning.
- That deployed \(P=102402\) is a breakthrough PEFT method (it is a consequence of dropping the linear head).
- That Celeb-DF M22b numbers beat GenD ~89.4 under the same protocol (protocols differ; see experimental status).
- That FSh gains are strong (M18 FSh **92.00±0.96**, tied/noisy vs Arch1 **92.08±0.76**).
- That Arch4C generalises better to unseen generators (EXP-M31 LOGO: parity), or that its calibration beats label smoothing followed by post-hoc temperature scaling (EXP-M30).
- That unused stubs (`m_real`, `score_ema`, CGSS, ARSD) are part of the locked contribution.
