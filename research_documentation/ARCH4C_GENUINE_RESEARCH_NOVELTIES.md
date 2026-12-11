# Arch4C — Genuine Research Novelties (Journal Integrity Memo)

> **Amendment 2026-12-11 (EXP-M28 → EXP-M29; see `arch4c documentation/ARCH4C_EXPERIMENT_LOG.md`).** Evidence gathered after this document:
> - Score-space private latent: ρ_g ends near-uniform (spread ≤ 0.09; ρ_NT largest in all seeds), and the deployment temperature has a negligible effect.
>   Describe (m_g, ρ_g) as training-time gain/margin scalars, not as per-generator calibration.
> - PSC: it is not derivable from the equal-logit-margin condition (which gives m·e^(−ρ) = const). Keep it as an empirical term;
>   its ablation gain is within ~1 std.
> - BGTC: the NT ablation gain stands (86.65 → 89.20), but "calibration through ρ_g" is not supported as the mechanism.
>   With exact prototypes, Arch4C has the best in-domain calibration and the lowest mean external ECE/Brier/NLL, but the
>   pre-registered headline rule failed (4 of 8 external datasets).
> - Cross-dataset (8 external datasets, exact head): Arch4C 91.76 vs Arch1 92.17 vs λ=∞ 91.78, i.e. on par, not superior.

**Purpose.** Identify only contributions that can be scientifically and defensibly claimed for a journal submission.  
**Rule.** Implemented ≠ novel. Experimentally observed ≠ universally proven. Renamed prior art ≠ originality.  
**Implementation truth.** `M18.ipynb` (`Arch4CState`, `head_logit`, `arch4c_loss_locked`, `train_step`, `predict_probs`), `runs/paper_tables/locked_recipe.json`, `ARCH4C_MATHEMATICAL_FORMULATION.md`.  
**Status labels.** *Confirmed (project-original)* = designed and implemented here, distinct from our prior arches, with code evidence. *Potential novelty* = project-original formulation, but absolute “first in literature” requires an external related-work pass before strong wording.

---

## 1. Research direction (brief)

Arch4C is a **parameter-efficient CLIP deepfake detector** trained on FaceForensics++ (c23) and evaluated cross-dataset. Relative to our Arch1 (GBLA) baseline—full LayerNorm tuning, linear head, and high-dimensional private LayerNorm offsets—Arch4C keeps frozen CLIP ViT-L/14 + full LayerNorm adaptation, but relocates generator-private adaptation into a **compact score-space latent**, replaces the deployed linear classifier with a **prototype (centroid) head**, and optimizes a **locked private-aware objective** \(\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathcal{L}_{\mathrm{PSC}}+\kappa_{\mathrm{BGTC}}\mathcal{L}_{\mathrm{BGTC}}\). At deployment, private variables are discarded (\(P=102\,402\)).

The scientific question Arch4C asks is not “can CLIP detect deepfakes?” (already established), but whether **generator-conditioned score-space adaptation + coupling/calibration losses** can improve discrimination and in-domain generalization while remaining deployable without generator identity.

---

## 2. Genuine / potential novel contributions

### Novelty 1: Score-space generator-private latent \((m_g,\rho_g)\)

**What is novel?**  
For each training generator \(g\), Arch4C maintains two train-only scalars—a private margin \(m_g\) and a private log-temperature \(\rho_g\)—that modulate **decision-score geometry**, not encoder weights. Training logits use \(\rho_g\); the margin term uses \(m_g\); both enter \(\lambda\)-penalties and the locked extras. At inference, all \((m_g,\rho_g)\) are discarded and a shared EMA temperature \(\rho\) is used.

**What is our contribution?**  
We designed this private locus as the Arch4C successor to (i) Arch1’s high-dimensional LN-offset private \(\delta_g\) and (ii) Arch3’s rejected feature-space private \(\delta_g\). The private state is explicitly linked to the loss (CE temperature, ReLU margin vs \(c_r\), PSC, BGTC), satisfying the project’s “private linked to loss” aim with **eight** train-only numbers rather than \(P\)-dimensional offsets.

**Advantage of this novelty:**  
- *Expected (design):* generator-specific hardness is absorbed in score space, reducing pressure to encode method-specific cues into shared LayerNorms; deploy remains generator-agnostic.  
- *Demonstrated (experiments):* locked Arch4C improves **seen** and **NT** video AUC vs Arch1 / full-LN \(\lambda=\infty\) on the locked FF++ protocol (`main_comparison.csv`). Cross-dataset behavior is **mixed** (e.g., Celeb-DF full-set AUC does not lead), so generalization must not be overclaimed as universal.

**Why is it important?**  
Deepfake training data are mixture distributions over generators. A private mechanism that conditions training without shipping generator-specific parameters is valuable for realistic deployment. Relocating privacy out of the backbone also clarifies what must generalize: the shared LN + prototype geometry.

**Evidence:** `Arch4CState.m` / `rho_g`; `head_logit(..., rho_g)`; `l_margin` in `arch4c_loss_locked`; `predict_probs` uses only `(b, ρ)`; formulation §4–6 in `ARCH4C_MATHEMATICAL_FORMULATION.md`.  
**Claim strength:** *Confirmed (project-original locus)*; phrase as “we propose … within PEFT CLIP deepfake detection” after a literature check against other generator-conditioned adapters / temperature banks. Mark absolute priority claims as *potential* until that pass.

---

### Novelty 2: Private Scale Coupling (PSC)

**What is novel?**  
PSC is the quadratic coupling
\[
\mathcal{L}_{\mathrm{PSC}}=(m_g-\alpha\rho_g-\gamma)^2,
\]
with locked \((\alpha,\gamma,\kappa_{\mathrm{PSC}})=(0.5,0.0,0.1)\). It prevents the two private axes from drifting independently under \(\mathcal{L}_0\).

**What is our contribution?**  
We introduced PSC during the M16→M17 loss lock as an explicit regularizer on the *joint* private state, not as a renamed weight-decay or soft-margin term. It is original to this codebase’s locked recipe.

**Advantage of this novelty:**  
- *Expected:* coupled \((m_g,\rho_g)\) yield a more stable private manifold and better-conditioned temperature–margin trade-off.  
- *Demonstrated:* vs \(\mathcal{L}_0\) alone, PSC improves mean NT (\(86.65\to 87.34\)) and DFD slightly; joint PSC_BGTC further improves NT/DFD (`loss_ablation.csv`). PSC alone is **not** sufficient for the lock gate.

**Why is it important?**  
Without coupling, private margin and temperature can compensate each other arbitrarily, weakening interpretability and potentially harming the EMA deploy temperature. PSC is a minimal inductive bias that makes the private state a single coordinated adaptation.

**Evidence:** `extra_psc` in `arch4c_loss_locked` (`M18.ipynb`); `locked_recipe.json`; ablation rows in `loss_ablation.csv`.  
**Claim strength:** *Potential novelty* — defend the **formula + role** as ours; do **not** claim “first coupling loss in ML” without a related-work search for margin–temperature coupling analogues.

---

### Novelty 3: Batch Gate Temperature Calibration (BGTC)

**What is novel?**  
BGTC applies batch-level squared targets on mean predicted fake probabilities under the private temperature:
\[
\mathcal{L}_{\mathrm{BGTC}}=(\overline{\hat p}_{\mathrm{real}}-\varepsilon)^2+(\overline{\hat p}_{\mathrm{fake}}-(1-\varepsilon))^2,
\]
with \(\varepsilon=0.1\), \(\kappa_{\mathrm{BGTC}}=0.5\), and \(\hat p=\sigma(\ell(\cdot;b,\rho_g))\).

**What is our contribution?**  
We designed BGTC as a **private-temperature-aware** batch calibration pressure inside the Arch4C train loop (M16/M17), distinct from post-hoc temperature scaling on a frozen model. It acts during learning through \(\rho_g\).

**Advantage of this novelty:**  
- *Expected:* discourages collapsed or overconfident batch probability mass; steers \(\rho_g\) toward usable deploy temperatures via EMA.  
- *Demonstrated:* BGTC alone yields the largest single-term NT jump among ablations (\(86.65\to 89.20\)); joint lock reaches \(89.42\pm 0.19\) NT and best DFD among Arch4C loss variants.

**Why is it important?**  
In multi-generator PEFT training, logit scale drift is a practical failure mode. A lightweight batch objective that calibrates through the same private temperature used in CE is a concrete training-time remedy aligned with the private-latent design.

**Evidence:** `extra_bgtc` in `arch4c_loss_locked`; ablation `loss_ablation.csv`; deploy EMA \(\rho\) in `train_step`.  
**Claim strength:** *Potential novelty* — related to calibration / logit-adjustment literature; claim **our specific batch-gated form tied to private \(\rho_g\)**, not calibration in general.

---

### Novelty 4: Locked private-aware objective \(\mathcal{L}_0+\mathrm{PSC}+\mathrm{BGTC}\)

**What is novel?**  
The scientific unit of Arch4C is not an isolated layer, but the **locked joint objective** that binds CE, hypersphere regularizers, private margin/penalty, PSC, and BGTC under fixed \(\kappa\) values selected by a pre-registered gate (NT ≥ 81.21, DFD ≥ 95.5).

**What is our contribution?**  
We designed, ablated (M16), locked (M17), and multi-seed validated (M18) the recipe `loss_id=PSC_BGTC`. This is an **empirical methodological contribution**: an evidence-selected training objective for the score-space private model.

**Advantage of this novelty:**  
- *Demonstrated:* joint lock beats L0 / PSC-only / BGTC-only on the (NT, DFD) criteria used for locking; main table leads Arch1 on Seen/NT/DFD under the locked FF++ protocol.  
- *Not demonstrated as universal SOTA:* Celeb-DF (and some externals) do not show Arch4C dominance; FSh is tied/noisy vs Arch1.

**Why is it important?**  
Journal reviewers evaluate methods as reproducible recipes. A frozen loss with ablations and multi-seed tables is more defensible than an unablated multipartite loss.

**Evidence:** `LOCKED_LOSS_ID`, `arch4c_loss_locked`, `locked_recipe.json`, `main_comparison.csv`, `loss_ablation.csv`.  
**Claim strength:** *Confirmed as project method*; originality is **system-level**, not a new fundamental loss theorem.

---

### Novelty 5: Prototype head replacing the deployed linear classifier (adaptation)

**What is novel?**  
Class EMA prototypes \(c_r,c_f\) define
\[
w=\mathrm{norm}(c_f-c_r),\quad \bar m=\tfrac12(c_r+c_f),\quad
\ell=\frac{(z-\bar m)^\top w-b}{e^{r}}.
\]
The \(1024\to 2\) linear head is frozen/unused; deployed head parameters are essentially \(b\) and \(\rho\) plus stored prototypes.

**What is our contribution?**  
We **adapted** prototype / cosine-classifier geometry to the locked Arch4C CLIP deepfake setting and paired it with score-space privacy. Prototype classification itself is **not** invented here (ProtoNets / metric learning / cosine heads are prior art).

**Advantage of this novelty:**  
- *Expected / factual:* removes 2 050 linear parameters; yields deploy \(P=102\,402<104\,450\); provides a geometric reading of real/fake separation compatible with private margins.  
- *Demonstrated jointly with the full system:* gains in the main table are for **full Arch4C**, not an isolated “prototype vs linear” ablation under identical private/loss settings (that isolation is only partially available via lineage notebooks).

**Why is it important?**  
For PEFT detectors, the head choice determines both capacity and the interface to private score-space variables. A prototype head makes margin/temperature private states meaningful.

**Evidence:** `head_parts`, `head_logit`, `update_prototypes`, `predict_probs`; param asserts in `M18`.  
**Claim strength:** *Modified / adapted* — emphasize as an **enabling design choice**, not a primary “we invent prototype learning” claim.

---

## 3. Existing versus original component comparison

| Component | Classification | Can we claim it as our contribution? | Reason |
|---|---|---|---|
| Pretrained CLIP ViT-L/14 (OpenCLIP) | Existing | **No** | Adopted backbone |
| Full LayerNorm fine-tuning | Existing | **No** | Established PEFT / LNCLIP-style practice; also used in Arch1 |
| L2-normalized CLS | Existing | **No** | Standard representation choice |
| Align / uniform regularizers | Existing (adopted) | **No** as invention | Hypersphere losses from prior literature; we set coefficients |
| Linear real/fake head | Existing (unused) | **No** | Present but frozen; not part of deploy |
| Prototype / centroid head | Modified / adapted | **Only as adaptation** | Known classifier family; our pairing with score-space private is the project-specific use |
| Arch1 GBLA LN-δ private | Prior in-repo | **No for Arch4C** | Predecessor; Arch4C deliberately replaces this locus |
| Score-space private \((m_g,\rho_g)\) | Designed here | **Yes (locus)** | Distinct from Arch1/Arch3; lit. check before “first ever” |
| Private-aware CE temperature / margin | Designed here (composition) | **Yes as composition** | Temperature scaling & margins exist; generator-private use in this head is ours |
| PSC | Designed here | **Yes, as potential novelty** | Exact coupling term in locked loss; verify analogues |
| BGTC | Designed here | **Yes, as potential novelty** | Exact batch targets via private temp; verify calibration literature overlap |
| Locked \(\mathcal{L}_0+\mathrm{PSC}+\mathrm{BGTC}\) | Empirical system | **Yes as method recipe** | Ablation-locked; not a theorem |
| Train/deploy discard of private | Pattern (modified locus) | **Weak alone** | Pattern shared with GBLA-style methods; claim the *instantiation*, not the pattern |
| Deployed \(P=102\,402\) | Design consequence | **Factual, not PEFT theory** | Result of dropping linear head + not shipping private |
| Custom `AdamSlots` / cosine LR | Implementation | **No** | Standard optimization mechanics |
| Unused stubs (`m_real`, `score_ema`, CGSS, ARSD) | Experimental debris | **No** | Not in locked model |

---

## 4. Ranking of contributions

Criteria: originality, technical significance, impact on deepfake detection, implementation evidence, journal defensibility.

| Rank | Contribution | Originality | Significance | Impact potential | Evidence | Defendability |
|---:|---|---|---|---|---|---|
| **1** | Score-space private latent \((m_g,\rho_g)\) | High (vs our priors); *potential* vs global lit. | High | High (train adaptation without deploy cost) | Code + main table | Strong if framed as proposed locus |
| **2** | BGTC (+ role of private temperature) | Medium–high (*potential*) | High (largest ablation NT gain) | Medium–high | Code + ablation | Strong with lit. diligence |
| **3** | PSC | Medium (*potential*) | Medium | Medium (stabilizer; weaker alone) | Code + ablation | Strong as coupling term |
| **4** | Locked joint objective (system) | Medium (recipe) | High for reproducibility | Medium | M16–M18 lock | Strong as empirical method |
| **5** | Prototype head adaptation | Low–medium | Medium (enabler) | Medium | Code + param count | Moderate; do not overclaim |

**Strongest 2–3 for paper emphasis:** (1) score-space private latent, (2) private-aware locked losses with emphasis on **BGTC** and supporting **PSC**, (3) the integrated Arch4C training/deploy recipe as the method package. Treat the prototype head as supporting architecture, not the headline invention.

---

## 5. Recommended novelty claims for the journal paper

Use language of this form (adaptable to Contributions):

1. **We propose Arch4C**, a CLIP LayerNorm-adapted deepfake detector that replaces high-dimensional private encoder offsets with a **compact generator-private score-space latent** \((m_g,\rho_g)\) used only during training.  
2. **We introduce two private-aware training terms**, Private Scale Coupling (PSC) and Batch Gate Temperature Calibration (BGTC), and lock them with a private-aware baseline loss \(\mathcal{L}_0\) under a fixed recipe validated by ablation.  
3. **We instantiate a prototype score head** that removes the deployed linear classifier, yielding \(P=102\,402\) trainable deploy parameters while remaining compatible with score-space privacy.  
4. **Empirically**, under our locked FF++ protocol, Arch4C improves Seen and NeuralTextures video AUC relative to Arch1 GBLA and full-LN baselines, with supporting DFD gains; we report mixed external results transparently.

Preferred framing until the literature memo is complete:  
*“Within parameter-efficient CLIP deepfake detection, we relocate generator-private adaptation to score space and couple it with PSC/BGTC…”*  
Avoid: *“We are the first to propose temperature scaling / prototype classification / LayerNorm tuning.”*

---

## 6. Claims that should be avoided or require further validation

| Claim | Status | Action |
|---|---|---|
| Inventing CLIP, LN tuning, align/uniform, or prototype learning | **Avoid** | Cite as prior; describe our use |
| \(P=102\,402\) as a new PEFT algorithm | **Avoid** | Report as budget outcome |
| Universal cross-dataset superiority | **Avoid / qualify** | Celeb-DF full-set AUC: λ=∞ ≥ Arch1 > Arch4C; FSh tied; report dataset-wise |
| Matching GenD / SOTA numbers without matched protocols | **Avoid** | Protocol must match before comparison |
| PSC/BGTC as unprecedented in all of ML | **Requires lit. validation** | Search calibration, margin–temp coupling, generator adapters; then tighten wording |
| Unused M16 terms (CGSS, ARSD) or `m_real` / `score_ema` as contributions | **Avoid** | Not in locked Arch4C |
| Isolated causal credit to prototype head alone | **Requires dedicated ablation** | Current main gains are system-level |
| Shared vs per-generator private necessity | **Partially open** | Recommended controlled ablation before strong locality claims |

---

## 7. Honest assessment

Arch4C has **fewer absolute foundational inventions** than a casual reading of the architecture diagram might suggest: the backbone and several loss ingredients are adopted. What is genuinely *ours* as a research contribution is the **relocation of generator-private adaptation into a two-scalar score-space latent**, the **PSC and BGTC terms that make that latent trainable and stable**, and the **locked end-to-end recipe** that improves key in-domain / hard-generator metrics under a strict parameter budget.

That is a coherent, defensible journal story if phrased as a **methodological system contribution** with ablation support—not as a claim to have reinvented CLIP-based deepfake detection. Absolute priority language for PSC/BGTC should remain marked **potential** until the related-work verification is completed.

---

## 8. Primary evidence index

| Item | Location |
|---|---|
| Locked implementation | `M18.ipynb` |
| Loss lock path | `M16` → `M17` → `M18` |
| Equations | `arch4c documentation/ARCH4C_MATHEMATICAL_FORMULATION.md` |
| Prior triage | `arch4c documentation/ARCH4C_RESEARCH_CONTRIBUTIONS.md` |
| Metrics | `runs/paper_tables/main_comparison.csv`, `loss_ablation.csv`, `locked_recipe.json` |
| Experimental caveats | `arch4c documentation/ARCH4C_EXPERIMENTAL_STATUS.md` |
