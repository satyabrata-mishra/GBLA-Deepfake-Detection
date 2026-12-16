**Initial-phase SOTA / foundations we started from**

- **Adopted as baseline (M1):** Yermakov et al., *Deepfake Detection that Generalizes Across Benchmarks* (LNCLIP-DF / GenD), WACV 2026 / arXiv:2508.06248 — frozen CLIP + LayerNorm tuning + CE/align/uniform.
- **Backbone / losses / crops:** CLIP (Radford et al., 2021); alignment & uniformity (Wang & Isola, 2020); FaceForensics++ (Rössler et al., 2019); MTCNN (Zhang et al., 2016).
- **Literature phase (studied; mostly not adopted):** Mapping Networks (Sen & Mukherjee) — inspired failed M2 latent; Breaking Manifold Continuity / VQ detection (Wang et al.); CA-SOADD (Zhao et al.) — leave-one-generator-out idea; Tian et al. unsupervised multimodal (visual-only path not taken).
- **Our early method after the baseline:** Arch1 GBLA — generator-private LN offsets \(\delta_g\) on top of LNCLIP-DF (later replaced by Arch4C score-space privacy).


> **Amendment 2026-12-11 (EXP-M28 → EXP-M29; see `arch4c documentation/ARCH4C_EXPERIMENT_LOG.md`).** Evidence gathered after this brief:
> - Item 1: ρ_g ends near-uniform (spread ≤ 0.09; ρ_NT largest in all seeds), and the deployment temperature has a negligible effect.
>   Describe (m_g, ρ_g) as training-time gain/margin scalars, not as per-generator calibration.
> - Item 2 (PSC): it is not derivable from the equal-logit-margin condition (which gives m·e^(−ρ) = const). Keep it as an empirical term;
>   its ablation gain is within ~1 std.
> - Item 3 (BGTC): the NT ablation gain stands (86.65 → 89.20), but "calibration through ρ_g" is not supported as the mechanism.
>   With exact prototypes, Arch4C has the best in-domain calibration and the lowest mean external ECE/Brier/NLL, but the
>   pre-registered headline rule failed (4 of 8 external datasets).
> - Cross-dataset (8 external datasets, exact head): Arch4C 91.76 vs Arch1 92.17 vs λ=∞ 91.78, i.e. on par, not superior.

> **Amendment 2026-12-14 (EXP-M30 → EXP-M31).**
> - Label smoothing (feedback 3): raw LS worsens external ECE (16.60 / 19.01 vs Arch4C 14.42). LS ε = 0.2 plus video TS reaches 14.20,
>   so the pre-registered claim failed narrowly. Arch4C is *comparable to LS + post-hoc TS* and clearly better in-domain (−8.7 to −9.7 ECE).
> - LOGO (feedback 5): Arch4C has parity with λ=∞ / Arch1 on unseen generators (87.29 vs 87.39 / 87.94; Δ CIs contain 0). The seen-generator
>   advantage holds on all five training sets (+0.9 to +1.1, CIs exclude 0). An unseen NT lands on the real side for every model.
> - Net: the contribution is in-domain accuracy plus calibration, not cross-generator or cross-dataset generalisation.

> **Amendment 2026-12-15 (EXP-M32 component ablations).**
> - Item 1 (private scalars): replacing the four (m_g, ρ_g) by one shared pair leaves NT AUC unchanged (Δ +0.26 [−0.11, 0.70]) and
>   costs 1.34 ECE points. The per-generator structure is a design choice, not the source of the NT result.
> - Prototype head: a learned direction gives the same NT AUC (Δ −0.18 [−1.55, 1.13]) but loses the calibration (FF++ test ECE
>   18.38 vs 10.30, CI far below 0). The fixed prototype direction is what makes Arch4C well calibrated.
> - The NT gain over λ=∞ has a test-set CI that contains 0 (+1.91 [−0.39, 4.11]); against Arch1 it is significant (+2.97 [0.79, 4.94]).
> - Net: calibration, attributed to the prototype head, is the best-supported contribution.

> **Amendment 2026-12-16 (EXP-M33 PEFT Pareto, EXP-M34 diagnostics).**
> - At ~100k trainable parameters, Arch4C is better calibrated than LoRA, adapters and VPT-deep (pre-registered; ECE 10.30 vs
>   11.99 / 14.22 / 16.64, all CIs below 0) and at parity on seen-generator AUC (LoRA −0.61 [−1.34, 0.11]). LoRA is higher on NT.
> - Secondary: Arch4C is higher on DFD than all three PEFT methods and on FaceShifter than adapters and VPT-deep.
> - DF-40 shares source videos with FF++; its AUCs do not change without the overlapping samples, but it measures generator shift.
> - The M0 crop-geometry concern was a display bug; 279 F2F/NT videos have narrower frames (effect not measured).
> - Net: the defensible claim is calibration at a PEFT-scale budget, from a fixed prototype head; accuracy is competitive, not better.

> **Amendment 2026-12-16 (b) (EXP-M35 CPU checks, EXP-M36 PEFT external calibration and re-crop test).**
> - On the 8 external datasets Arch4C's mean ECE (14.38) is level with LoRA-S (14.13) and lower than adapters (16.17) and VPT-deep
>   (17.60): the pre-registered external claim is not supported. Arch4C rates real videos as more fake than every other model.
> - Secondary: lowest mean external Brier (11.67); mean external AUC 91.72, level with λ=∞, slightly below LoRA-S and Arch1.
> - Data defect: in 558 F2F/NT videos M0 stretched the fake crops by ≈ 2.7% (the frames are centre crops). A corrected re-crop of
>   the affected test videos shows no geometry cue; the NT gain over Arch1 holds on unaffected videos. To be disclosed.
> - Net: in-domain calibration at a PEFT-scale budget; externally among the best-calibrated models, with accuracy at parity.

---

1. **Score-space generator-private latent \((m_g,\rho_g)\).**  
   \[
   (m_g,\,\rho_g)\in\mathbb{R}^{2}
   \quad\text{(optimized in training; discarded at deploy)}.
   \]
   *where* \(g\) = generator id (DF, F2F, FS, NT); \(m_g\) = private margin; \(\rho_g\) = private log-temperature.  
   These modulate the decision score / CE temperature / margin loss; they are **not** offsets on encoder weights (unlike Arch1).  
   *Why claim this:* private adaptation without shipping generator-specific parameters.

2. **Private Scale Coupling (PSC).**  
   \[
   \mathcal{L}_{\mathrm{PSC}}=(m_g-\alpha\rho_g-\gamma)^2
   \]
   *where* \(\mathcal{L}_{\mathrm{PSC}}\) = coupling loss; \(\alpha=0.5\), \(\gamma=0\) = locked coefficients; \(m_g,\rho_g\) as above.  
   *Why claim this:* explicit regularizer designed for our private latent.

3. **Batch Gate Temperature Calibration (BGTC).**  
   \[
   \mathcal{L}_{\mathrm{BGTC}}=(\bar p_{\mathrm{real}}-\varepsilon)^2+(\bar p_{\mathrm{fake}}-(1-\varepsilon))^2
   \]
   *where* \(\bar p_{\mathrm{real}},\bar p_{\mathrm{fake}}\) = batch-mean fake probabilities on real/fake samples; \(\varepsilon=0.1\) = target offset; probabilities use temperature \(\rho_g\).  
   *Why claim this:* training-time calibration through \(\rho_g\) (strongest single NT ablation gain).

4. **Locked private-aware training recipe.**  
   \[
   \mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathcal{L}_{\mathrm{PSC}}+\kappa_{\mathrm{BGTC}}\mathcal{L}_{\mathrm{BGTC}}
   \]
   *where* \(\mathcal{L}_0\) = baseline (CE + align/unif + margin + \(\lambda\) penalty); \(\kappa_{\mathrm{PSC}}=0.1\), \(\kappa_{\mathrm{BGTC}}=0.5\) = locked weights; \(\mathcal{L}\) = total train loss.  
   *Why claim this:* reproducible methodological package.

5. **Prototype head as enabling design.**  
   \[
   c_r=\mathrm{norm}(c_r^{\mathrm{raw}}),\quad
   c_f=\mathrm{norm}(c_f^{\mathrm{raw}}),\quad
   w=\mathrm{norm}(c_f-c_r),\quad
   \bar m=\tfrac12(c_r+c_f)
   \]
   *where* \(c_r,c_f\) = real/fake prototypes; \(c_r^{\mathrm{raw}},c_f^{\mathrm{raw}}\) = EMA buffers; \(\mathrm{norm}(\cdot)\) = L2 unit normalization; \(w\) = class-separation direction; \(\bar m\) = prototype midpoint.  
   \[
   s(z)=(z-\bar m)^\top w,\qquad
   \ell(z;b,r)=\frac{s(z)-b}{e^{r}},\qquad
   \hat p=\sigma(\ell)
   \]
   *where* \(z\) = L2-normalized CLIP CLS feature; \(s(z)\) = raw score; \(b\) = shared bias; \(r\in\{\rho_g,\rho\}\) = log-temperature (train/deploy); \(\ell\) = logit; \(\sigma\) = sigmoid; \(\hat p\) = fake probability.  
   \[
   P_{\mathrm{linear}}=1024\times 2+2=2050 \quad\text{(frozen / not shipped)}
   \]
   *where* \(P_{\mathrm{linear}}\) = parameter count of the unused \(1024\to 2\) linear head.  
   *Claim carefully:* adaptation of known prototype/cosine classifiers—not “we invent prototype learning.”

6. **Parameter-efficient optimization under a strict deploy budget.**  
   \[
   \theta \cup \{b\} \cup \{(m_g,\rho_g)\}_{g=1}^{4}
   \quad\Rightarrow\quad
   P_{\mathrm{train}}=102410
   \]
   *where* \(\theta\) = trainable LayerNorm parameters; \(b\) = shared bias; \((m_g,\rho_g)\) = 8 private scalars; \(P_{\mathrm{train}}\) = train-time optimized count.  
   \[
   P_{\mathrm{deploy}}=|\theta|+|\{b,\rho\}|=102402 < P_{\mathrm{Arch1}}=104450
   \]
   *where* \(\rho\) = shared deploy log-temperature; \(P_{\mathrm{deploy}}\) = shipped trainable count; \(P_{\mathrm{Arch1}}\) = Arch1 deploy budget.  
   \[
   \rho \leftarrow 0.99\,\rho + 0.01\,\rho_g
   \]
   *where* EMA update of shared \(\rho\) from the active generator's \(\rho_g\).  
   *Why claim this:* generator-aware training with a compact deployable budget.
