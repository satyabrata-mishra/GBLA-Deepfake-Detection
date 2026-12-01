# Arch4C — Mathematical Formulation

**Primary sources (implementation truth):** `M18.ipynb` (`Arch4CState`, `head_logit`, `arch4c_loss_locked`, `train_step`, `predict_probs`), `runs/paper_tables/locked_recipe.json`, `docs4/arch4c_score_space.tex` (aligned narrative; discrepancies noted).

**Notation convention:** bold lowercase = vectors; scalars unmarked. All feature vectors live in \(\mathbb{R}^{d}\) with \(d=1024\) (CLIP ViT-L/14 width).

---

## 1. Variable dictionary

| Symbol | Code name | Domain | Role |
|---|---|---|---|
| \(x\) | batch tensor | \(\mathbb{R}^{B\times 3\times 224\times 224}\) | CLIP-normalized face crop |
| \(E_{\theta}\) | `model.encoder` with LN params \(\theta\) | — | CLIP visual tower; non-LN frozen |
| \(\theta\) | `state.theta` / `set_flat` | \(\mathbb{R}^{102400}\) | Flattened trainable LayerNorm \(\gamma,\beta\) |
| \(z\) | `encode(x)` | \(\mathbb{S}^{1023}\subset\mathbb{R}^{1024}\) | L2-normalized CLS embedding |
| \(c_r,c_f\) | `proto["real"]`, `proto["fake"]` then normalized | \(\mathbb{R}^{1024}\) | EMA (train) / exact (end) class prototypes |
| \(w\) | `hp["w"]` | unit vector | \(\mathrm{norm}(c_f-c_r)\) |
| \(\bar m\) | `hp["mbar"]` | \(\mathbb{R}^{1024}\) | \(\tfrac12(c_r+c_f)\) |
| \(s\) | implicit in `head_logit` | \(\mathbb{R}\) | \((z-\bar m)^\top w\) |
| \(b\) | `state.b` | \(\mathbb{R}\) | Shared bias (deployed) |
| \(\rho\) | `state.rho` | \(\mathbb{R}\) | Shared **log**-temperature (deploy) |
| \(\rho_g\) | `state.rho_g[g]` | \(\mathbb{R}\) | Generator-private log-temperature (train only) |
| \(m_g\) | `state.m[g]` | \(\mathbb{R}\) | Generator-private margin (train only) |
| \(g\) | batch generator string | \(\{DF,F2F,FS,NT\}\) | Active train generator |
| \(y\) | labels | \(\{0,1\}^B\) | 0 = real, 1 = fake |
| \(\ell\) | `head_logit(...)` | \(\mathbb{R}^{B}\) | Fake-class logit |
| \(\hat p\) | `sigmoid(ℓ)` | \((0,1)^{B}\) | Fake probability |

Hyperparameters (locked):

| Symbol | Code | Value |
|---|---|---|
| \(w_a\) | `W_ALIGN` | \(0.1\) |
| \(w_u\) | `W_UNIFORM` | \(0.5\) |
| \(\beta\) | `BETA_MARGIN` | \(1.0\) |
| \(\lambda\) | `LAMBDA` | \(0.01\) |
| \(\kappa_{\mathrm{PSC}}\) | `KAPPA_PSC` | \(0.1\) |
| \(\kappa_{\mathrm{BGTC}}\) | `KAPPA_BGTC` | \(0.5\) |
| \(\alpha\) | `PSC_ALPHA` | \(0.5\) |
| \(\gamma\) | `PSC_GAMMA` | \(0.0\) |
| \(\varepsilon\) | `BGTC_EPS` | \(0.1\) |
| \(\tau_0\) | `TAU_INIT` | \(0.1\) (\(\rho\leftarrow\log\tau_0\)) |
| \(m_0\) | `MARGIN0` | \(0.1\) |
| \(\eta_{\mathrm{EMA}}\) | `EMA` | \(0.99\) |

---

## 2. Backbone feature map

\[
h = \mathrm{CLIP}_{\mathrm{visual}}(x;\theta_{\mathrm{frozen}},\theta_{\mathrm{LN}}),\qquad
z = \frac{h}{\|h\|_2}.
\]

Code (`encode` in `M18.ipynb`):

```text
feats = model.encoder(x)          # autocast bf16
z = F.normalize(feats.float())   # L2_NORM = True
```

`enc.proj = None` ⇒ \(h\in\mathbb{R}^{1024}\) is the CLS token at transformer width (not the text-aligned projection).

---

## 3. Prototype geometry (shared head)

Let \(c_r^{\mathrm{raw}}, c_f^{\mathrm{raw}}\) be stored buffers. At each use:

\[
c_r=\mathrm{norm}(c_r^{\mathrm{raw}}),\quad
c_f=\mathrm{norm}(c_f^{\mathrm{raw}}),\quad
w=\mathrm{norm}(c_f-c_r),\quad
\bar m=\tfrac12(c_r+c_f).
\]

Raw score:

\[
s(z)=(z-\bar m)^\top w.
\]

Logit with log-temperature \(r\in\{\rho_g,\rho\}\):

\[
\ell(z;b,r)=\frac{s(z)-b}{e^{r}}=\frac{(z-\bar m)^\top w-b}{e^{r}}.
\]

Code: `head_logit(z, b, rho, hp)`.

**Two-class CE logits** (class-0 logit fixed at 0):

\[
\mathrm{logits}(z)=\bigl[0,\;\ell(z;b,r)\bigr]\in\mathbb{R}^{B\times 2}.
\]

---

## 4. Train vs deploy forward maps

### Train (generator \(g\) known)

\[
\hat y_{\mathrm{train}}(x)=\sigma\!\left(\ell(z;b,\rho_g)\right),\qquad
z=\mathrm{norm}(E_{\theta}(x)).
\]

Private \((m_g,\rho_g)\) enter the **loss**; \(\rho_g\) also enters the logit temperature.

### Deploy (no generator id)

\[
\hat y_{\mathrm{dep}}(x)=\sigma\!\left(\ell(z;b,\rho)\right).
\]

All \(\{(m_g,\rho_g)\}_{g=1}^{G}\) are **discarded**. Shared \(\rho\) is maintained during training by EMA:

\[
\rho \leftarrow 0.99\,\rho + 0.01\,\rho_g
\]

after each step on generator \(g\) (`train_step` in `M18.ipynb`).

**Implementation note (tex vs code):** `docs4/arch4c_score_space.tex` groups \(b,\rho\) with Adam-updated head parameters. In code, **\(b\) is Adam-updated**; **shared \(\rho\) is EMA-only** (not in the per-step `grads` dict).

---

## 5. Prototype EMA update

After each train step, with batch features \(z\) and labels \(y\):

\[
c_r^{\mathrm{raw}}\leftarrow
\begin{cases}
\mathrm{mean}(z_{y=0}) & n_r=0\\
\eta\,c_r^{\mathrm{raw}}+(1-\eta)\,\mathrm{mean}(z_{y=0}) & n_r>0
\end{cases}
\]

and analogously for \(c_f\) on \(y\neq 0\), with \(\eta=0.99\). Counters \(n_r,n_f\) increment when the corresponding class is present.

At evaluation time M18 also refreshes prototypes via `exact_prototypes` (mean of a warm subset) before scoring — buffers used at test are therefore not purely online EMA.

---

## 6. Locked loss \(\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\mathcal{L}_{\mathrm{PSC}}+\kappa_{\mathrm{BGTC}}\mathcal{L}_{\mathrm{BGTC}}\)

### 6.1 Cross-entropy

\[
\mathcal{L}_{\mathrm{CE}}=\frac1B\sum_{i=1}^{B}\mathrm{CE}\bigl([0,\ell_i],\,y_i\bigr),\qquad
\ell_i=\ell(z_i;b,\rho_g).
\]

### 6.2 Align / uniform (on unit sphere)

For pairs \((i,j)\) with \(i<j\):

\[
d_{ij}^{2}=\bigl(2-2\,z_i^\top z_j\bigr)_+ .
\]

\[
\mathcal{L}_{\mathrm{align}}=\mathrm{mean}\{d_{ij}^{2}: y_i=y_j\},\qquad
\mathcal{L}_{\mathrm{unif}}=\log\Bigl(\mathrm{mean}\bigl(e^{-2 d_{ij}^{2}}\bigr)\Bigr).
\]

(Code clamps the mean inside the log at \(10^{-6}\).)

These terms are **standard hypersphere regularizers** (align/uniform literature), adopted here—not claimed as Arch4C-specific inventions.

### 6.3 Private margin (fakes only)

\[
\mathcal{L}_{\mathrm{margin}}=\mathrm{mean}_{i:y_i=1}\;\mathrm{ReLU}\bigl(z_i^\top c_r - m_g\bigr).
\]

### 6.4 Private \(\ell_2\) penalty

\[
\mathcal{L}_{\mathrm{pen}}=\lambda\bigl(m_g^{2}+\rho_g^{2}\bigr).
\]

### 6.5 Baseline \(\mathcal{L}_0\)

\[
\mathcal{L}_0=
\mathcal{L}_{\mathrm{CE}}
+w_a\,\mathcal{L}_{\mathrm{align}}
+w_u\,\mathcal{L}_{\mathrm{unif}}
+\beta\,\mathcal{L}_{\mathrm{margin}}
+\mathcal{L}_{\mathrm{pen}}.
\]

### 6.6 PSC — Private Scale Coupling

\[
\mathcal{L}_{\mathrm{PSC}}=(m_g-\alpha\rho_g-\gamma)^{2}.
\]

Couples the two private axes so margin and log-temperature cannot drift independently.

### 6.7 BGTC — Batch Gate Temperature Calibration

With \(\hat p_i=\sigma(\ell(z_i;b,\rho_g))\):

\[
\mathcal{L}_{\mathrm{BGTC}}=
\bigl(\overline{\hat p}_{\mathrm{real}}-\varepsilon\bigr)^{2}
+\bigl(\overline{\hat p}_{\mathrm{fake}}-(1-\varepsilon)\bigr)^{2},
\]

where averages are over the current batch’s real / fake subsets (term omitted if a subset is empty).

### 6.8 Total locked objective

\[
\boxed{
\mathcal{L}=\mathcal{L}_0+\kappa_{\mathrm{PSC}}\,\mathcal{L}_{\mathrm{PSC}}+\kappa_{\mathrm{BGTC}}\,\mathcal{L}_{\mathrm{BGTC}}
}
\quad\text{loss\_id = }\texttt{PSC\_BGTC}
\]

Source: `arch4c_loss_locked` in `M18.ipynb`; frozen values in `locked_recipe.json`.

---

## 7. Gradient flow (what receives gradients)

Per `train_step`:

1. Detach-and-requiring-grad copies: \(b\), \(\rho_g\), \(m_g\).
2. `set_flat(state.theta)` so encoder LN params are the live graph leaves.
3. `loss.backward()`.
4. Adam updates applied to:
   - \(\theta\) (all LN \(\gamma,\beta\)),
   - \(b\),
   - \(\rho_g\) for the **active** \(g\),
   - \(m_g\) for the **active** \(g\).
5. Prototypes updated **without** gradient (`@torch.no_grad` EMA).
6. Shared \(\rho\) updated by EMA (no Adam).

**Does not receive gradients under locked loss:** non-LN CLIP weights, linear `model.head`, inactive generators’ \((m_{g'},\rho_{g'})\), prototype buffers (stop-grad), shared \(\rho\) (EMA only).

**Unused stubs in `Arch4CState` (not in locked loss / not in M18 `save` for some):** `m_real`, `score_ema` — leftovers from M16 ARSD/CGSS experiments. Do not appear in the locked equations above.

---

## 8. Parameter counts (verified)

| Component | Count | Train? | Deploy? |
|---|---:|---|---|
| CLIP non-LN weights | \(\sim 3\times 10^8\) (tower total minus LN; see M0) | frozen | used |
| Full LayerNorms (50 modules) | \(102\,400\) | yes | yes |
| Bias \(b\) | \(1\) | yes | yes |
| Shared \(\rho\) | \(1\) | EMA (not Adam) | yes |
| Private \((m_g,\rho_g)\), \(G=4\) | \(8\) | yes | **no** |
| Linear head \(1024\to 2\) | \(2\,050\) | **frozen / unused** | unused |
| Prototype buffers | \(2\times 1024\) | buffers (no grad) | used (frozen geometry) |

\[
P_{\mathrm{deploy}}=102\,400+2=102\,402,\qquad
P_{\mathrm{train}}=102\,402+8=102\,410.
\]

Asserted in code: `assert P == 102_400` and `assert P + 2 < 104_450`.

Arch1 reference deployed budget: \(P_{\mathrm{Arch1}}=104\,450\) (LN + linear head).

---

## 9. Complete model maps

**Training map (generator-conditioned):**

\[
\hat p=\sigma\!\left(
\frac{\bigl(\mathrm{norm}(E_{\theta}(x))-\bar m\bigr)^\top w-b}{e^{\rho_g}}
\right).
\]

**Deployed detector:**

\[
\hat y = f_{\theta,b,\rho,c_r,c_f}(x)
=\sigma\!\left(
\frac{\bigl(\mathrm{norm}(E_{\theta}(x))-\bar m\bigr)^\top w-b}{e^{\rho}}
\right),
\quad
w=\mathrm{norm}(c_f-c_r),\;
\bar m=\tfrac12(c_r+c_f).
\]

Video score = mean of frame \(\hat p\) over that video’s crops (eval notebooks).

---

## 10. Optimization (mathematical)

Custom Adam on slots (\(\beta_1=0.9,\beta_2=0.999,\varepsilon=10^{-8}\)), **no weight decay**.

Cosine LR with linear warmup:

\[
\mathrm{lr}(t)=\begin{cases}
\mathrm{LR}_{\min}+(\mathrm{LR}_{\max}-\mathrm{LR}_{\min})\,\dfrac{t}{T_w}, & t<T_w,\\[4pt]
\mathrm{LR}_{\min}+\tfrac12(\mathrm{LR}_{\max}-\mathrm{LR}_{\min})\bigl(1+\cos\pi\tfrac{t-T_w}{T_c-T_w}\bigr), & \text{else},
\end{cases}
\]

with \(\mathrm{LR}_{\max}=3\times 10^{-4}\), \(\mathrm{LR}_{\min}=10^{-5}\), \(T_w=1\) epoch, \(T_c=10\) epochs, \(900\) steps/epoch, batch \(128\).

---

## 11. Novelty status of equations (integrity)

| Term | Origin class |
|---|---|
| CE on CLIP features | Standard |
| Align / uniform | Adopted regularizers |
| Prototype / centroid geometry | Adaptation of metric / prototype classifiers |
| Private \((m_g,\rho_g)\) in score space | **Our design locus** (vs Arch1 LN-\(\delta\)) |
| \(\mathcal{L}_{\mathrm{PSC}}\) | **Our locked coupling term** (needs lit. check for prior analogues) |
| \(\mathcal{L}_{\mathrm{BGTC}}\) | **Our locked calibration term** (needs lit. check) |
| Train/deploy private discard | Pattern shared with GBLA-style methods; locus differs |

Equations above match `arch4c_loss_locked` line-for-line; do not add terms that exist only in M16 (CGSS, ARSD) to the locked model description.
