# Arch4C — Journal-Ready Methodology Draft

> Polished description of the **implemented** locked system (Arch4C + `PSC_BGTC`).  
> Equations match `M18.ipynb` / `locked_recipe.json`.  
> Placeholders of the form `[CITATION NEEDED]` mark references that must be filled after literature verification — **do not invent citations**.

---

## 1. Problem Formulation

Let \(\mathcal{X}\) denote face-cropped frames and \(y\in\{0,1\}\) the authenticity label (0 = real, 1 = manipulated). Training data are drawn from FaceForensics++ (c23) with manipulation methods \(g\in\mathcal{G}_{\mathrm{train}}=\{\mathrm{Deepfakes},\mathrm{Face2Face},\mathrm{FaceSwap},\mathrm{NeuralTextures}\}\); FaceShifter is reserved as an in-domain unseen generator. The learning goal is a detector \(f\) that (i) remains accurate on seen methods, (ii) generalizes to held-out generators and external datasets, and (iii) updates only a small parameter subset of a large vision backbone.

We write video-level scores by averaging frame-level fake probabilities. Primary reporting metric in our locked experiments is video-level ROC AUC; complementary metrics (AP, EER, thresholded F1, etc.) are used in extended evaluations.

---

## 2. Overview of Arch4C

Arch4C is a parameter-efficient deepfake detector built on a frozen CLIP ViT-L/14 visual encoder [CITATION NEEDED: Radford et al., CLIP] with trainable LayerNorm scales and biases, a **prototype (centroid) classification head**, and a **generator-private score-space latent** used only during training. At deployment, private variables are discarded, yielding \(P=102{,}402\) trainable parameters retained in the shipped model—strictly below our Arch1 (GBLA) deployed budget of \(104{,}450\).

Information flow:

1. Face crop \(\rightarrow\) CLIP visual tower (non-LN frozen; LNs trainable).  
2. CLS embedding L2-normalized to unit feature \(z\).  
3. Class prototypes \((c_r,c_f)\) define a shared score geometry.  
4. Training applies generator-private margin and log-temperature \((m_g,\rho_g)\) inside a locked multi-term objective.  
5. Inference uses shared bias and log-temperature \((b,\rho)\) only.

This design deliberately avoids (a) full backbone fine-tuning and (b) a deployed linear \(1024\to 2\) head, relocating adaptation into LayerNorms and a compact score-space private state.

---

## 3. Dataset Preparation and Preprocessing

### 3.1 Datasets

- **Training / in-domain test:** FaceForensics++ compression c23, face crops from our M0 pipeline (`faces/`, `index/ffpp_c23.csv`).  
- **External (locked multi-seed tables):** DeepfakeDetection (DFD; M8a crops) and UADFV (M9a crops).  
- **Additional external (extended):** Celeb-DF-v2 face crops (`faces_celebdf/`; M9d/M22).

Splits are enforced at the **video** level. FaceShifter is excluded from \(\mathcal{G}_{\mathrm{train}}\).

### 3.2 Face-crop protocol

For each video we sample \(K=32\) frames (uniform indices). Faces are detected with MTCNN (minimum probability \(0.9\)), expanded to a \(1.3\times\) square crop, resized to \(224\times 224\), and stored as PNG. Cross-dataset pipelines reuse the same geometric settings; DFD additionally applies a JPEG round-trip matched to training-frame JPEG statistics when beneficial. Training-time augmentation includes horizontal flip, affine transforms, blur, color jitter, and JPEG quality sampling in \([40,100]\), followed by CLIP mean/std normalization.

---

## 4. Pretrained Feature Extraction

Let \(E\) denote the OpenCLIP ViT-L/14 visual encoder pretrained on OpenAI CLIP weights, with the final projection disabled (`proj=None`) so that the CLS representation has dimension \(d=1024\). All non-LayerNorm weights remain frozen. Denote by \(\theta\in\mathbb{R}^{102{,}400}\) the concatenated LayerNorm parameters (50 LayerNorm modules). For an input tensor \(x\in\mathbb{R}^{B\times 3\times 224\times 224}\),

\[
h=E(x;\theta),\qquad z=\frac{h}{\|h\|_2}\in\mathbb{R}^{d}.
\]

Gradients update only \(\theta\) among encoder weights.

---

## 5. Private Latent Space Construction

For each training generator \(g\in\mathcal{G}_{\mathrm{train}}\) we maintain two scalars:

\[
m_g\in\mathbb{R},\qquad \rho_g\in\mathbb{R},
\]

initialized as \(m_g\leftarrow 0.1\) and \(\rho_g\leftarrow\log(0.1)\). These variables modulate **score-space** behavior (margin and temperature) rather than offsetting LayerNorm parameters (as in our Arch1 GBLA deltas). They are optimized during training and **removed at deployment**, so they do not increase the shipped parameter count.

A shared deploy log-temperature \(\rho\) tracks private temperatures by exponential moving average,

\[
\rho\leftarrow 0.99\,\rho+0.01\,\rho_g,
\]

after each step on generator \(g\).

---

## 6. Architectural Design (Prototype Head)

Class prototypes \(c_r^{\mathrm{raw}},c_f^{\mathrm{raw}}\) are maintained as EMA buffers over batch means of \(z\) (EMA coefficient \(0.99\)), with an exact mean refresh used before final evaluation. Normalized prototypes define

\[
c_r=\mathrm{norm}(c_r^{\mathrm{raw}}),\quad
c_f=\mathrm{norm}(c_f^{\mathrm{raw}}),\quad
w=\mathrm{norm}(c_f-c_r),\quad
\bar m=\tfrac12(c_r+c_f).
\]

The raw score and logit with log-temperature \(r\) and bias \(b\) are

\[
s(z)=(z-\bar m)^\top w,\qquad
\ell(z;b,r)=\frac{s(z)-b}{e^{r}}.
\]

**Training** uses \(r=\rho_g\); **deployment** uses \(r=\rho\). The fake probability is \(\hat p=\sigma(\ell)\). Two-class cross-entropy is applied to logits \([0,\ell]\). The unused linear head of the detector module remains frozen.

Deployed trainable set: \(\{\theta,b,\rho\}\) with \(|\theta|+2=102{,}402\). Prototype buffers are stored for inference geometry but are not gradient-updated at test time.

---

## 7. Proposed Optimization Strategy

Training proceeds for 10 epochs with batch size 128. Each batch is drawn from a round-robin generator schedule (900 steps/epoch) mixing fakes of a single \(g\) with real faces. We use a custom Adam optimizer on parameter slots (\(\beta_1=0.9\), \(\beta_2=0.999\)) without weight decay, mixed-precision encoding (bfloat16), and a cosine learning-rate schedule with one-epoch warmup between \(3\times 10^{-4}\) and \(10^{-5}\). Multi-seed evaluation uses seeds \(\{0,1,2\}\).

This strategy freezes the vast majority of CLIP weights, updates LayerNorms shared across generators, and confines generator-specific adaptation to eight training-only scalars—supporting generalization-oriented training without deploying per-generator modules. *(Amendment 2026-12-14: this is the design intent. Empirically, under leave-one-generator-out (EXP-M31) and on 8 external datasets (EXP-M29) the locked recipe is on par with the LN + linear baselines, not better. Amendment 2026-12-15: the component ablations (EXP-M32) show that neither the fixed prototype direction nor the per-generator scalars is necessary for in-domain NT AUC; the fixed prototype direction is what produces the in-domain calibration (FF++ test ECE 10.30 vs 18.38 with a learned direction). The NT gain over λ=∞ has a test-set bootstrap CI that contains 0. Amendment 2026-12-16: against LoRA, adapters and VPT-deep at a matched ~100k-parameter budget (EXP-M33), the recipe is better calibrated (FF++ test ECE 10.30 vs 11.99–16.64, all CIs below 0) and at parity on seen-generator AUC. DF-40 shares source videos with FF++ (EXP-M34) and is described as a generator-shift test. Amendment 2026-12-16 (b): the calibration advantage over PEFT is in-domain; on the 8 external datasets Arch4C's mean ECE is level with LoRA (14.38 vs 14.13) and lower than adapters and VPT-deep (EXP-M36). In 558 Face2Face/NeuralTextures videos the face crops were horizontally stretched by ≈ 2.7% during preprocessing (the frames are centre crops of the originals and the boxes were rescaled); a corrected re-crop of the affected test videos shows no effect on the conclusions (EXP-M35, EXP-M36).)*

---

## 8. Loss Function Formulation

The locked objective is

\[
\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathcal{L}_{\mathrm{PSC}}+\kappa_{\mathrm{BGTC}}\mathcal{L}_{\mathrm{BGTC}},
\]

with \(\kappa_{\mathrm{PSC}}=0.1\) and \(\kappa_{\mathrm{BGTC}}=0.5\).

**Baseline \(\mathcal{L}_0\).** With batch features \(\{z_i\}\) and labels \(\{y_i\}\),

\[
\begin{aligned}
\mathcal{L}_{\mathrm{CE}}&=\mathrm{mean}_i\,\mathrm{CE}([0,\ell_i],y_i),\\
\mathcal{L}_{\mathrm{align}}&=\mathrm{mean}_{i<j,\,y_i=y_j}\|z_i-z_j\|_2^{2},\\
\mathcal{L}_{\mathrm{unif}}&=\log\mathrm{mean}_{i<j}\exp(-2\|z_i-z_j\|_2^{2}),\\
\mathcal{L}_{\mathrm{margin}}&=\mathrm{mean}_{y_i=1}\mathrm{ReLU}(z_i^\top c_r-m_g),\\
\mathcal{L}_{\mathrm{pen}}&=\lambda(m_g^{2}+\rho_g^{2}),\\
\mathcal{L}_0&=\mathcal{L}_{\mathrm{CE}}+w_a\mathcal{L}_{\mathrm{align}}+w_u\mathcal{L}_{\mathrm{unif}}+\beta\mathcal{L}_{\mathrm{margin}}+\mathcal{L}_{\mathrm{pen}},
\end{aligned}
\]

where \(w_a=0.1\), \(w_u=0.5\), \(\beta=1\), \(\lambda=0.01\), and \(\ell_i=\ell(z_i;b,\rho_g)\). (Align/uniform follow standard hypersphere regularizers [CITATION NEEDED].)

**PSC.** Private Scale Coupling,

\[
\mathcal{L}_{\mathrm{PSC}}=(m_g-\alpha\rho_g-\gamma)^{2},\quad\alpha=0.5,\;\gamma=0,
\]

discourages independent drift of margin and log-temperature.

**BGTC.** Batch Gate Temperature Calibration with \(\hat p_i=\sigma(\ell_i)\),

\[
\mathcal{L}_{\mathrm{BGTC}}=(\overline{\hat p}_{\mathrm{real}}-\varepsilon)^{2}+(\overline{\hat p}_{\mathrm{fake}}-(1-\varepsilon))^{2},\quad\varepsilon=0.1.
\]

Hyperparameters were selected by a controlled loss sweep and freeze rule (NT/DFD gates) and then multi-seed validated; no further κ retuning is performed on the locked recipe.

---

## 9. Training Procedure

1. Initialize CLIP weights; enable gradients on LayerNorms only; freeze the linear head.  
2. Warm-start prototypes from a subset of training embeddings.  
3. For each step: load generator-conditioned batch; encode \(z\); compute \(\mathcal{L}\); Adam-update \(\theta\), \(b\), \(m_g\), \(\rho_g\); EMA-update prototypes and shared \(\rho\).  
4. After training, evaluate with private variables discarded.  
5. Aggregate frame probabilities to video scores; report AUC (and extended metrics where computed).

Checkpoints store \(\theta\), \(b\), \(\rho\), private dictionaries (for resume), and prototypes.

---

## 10. Computational and Parameter Efficiency

Relative to full fine-tuning of ViT-L/14, Arch4C updates on the order of \(10^{5}\) parameters. Relative to our Arch1 deployed detector (\(104{,}450\) parameters: LayerNorms + linear head), Arch4C ships \(102{,}402\) parameters by replacing the linear head with a two-scalar shared head \((b,\rho)\) atop prototype geometry, while confining generator-specific state to training-only scalars. Encoding uses bfloat16 autocast; evaluation loads face crops in uint8 and normalizes on GPU.

---

## 11. Implementation Anchors (for reproducibility footnote)

| Component | Location |
|---|---|
| Locked training | `M18.ipynb` |
| Loss lock decision | `M17.ipynb`, `runs/paper_tables/locked_recipe.json` |
| Architecture diagrams / equations | `docs4/arch4c_score_space.tex` |
| Aggregate tables | `runs/paper_tables/main_comparison.csv`, `loss_ablation.csv` |
| Face crops | `M0.ipynb`, `M8a.ipynb`, `M9a.ipynb`, `M9d.ipynb` |

---

*End of methodology draft. Results tables belong in a separate Experiments section; see `ARCH4C_EXPERIMENTAL_STATUS.md`.*
