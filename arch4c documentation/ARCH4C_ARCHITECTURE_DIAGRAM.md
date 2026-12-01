# Arch4C — Architecture Diagrams

Diagrams reflect the **implemented** locked pipeline (`M18.ipynb` + `docs4/arch4c_score_space.tex`). Orange conceptually = deployed trainable; green = train-only private; blue = frozen.

---

## 1. Overall architecture

```mermaid
flowchart LR
  subgraph INPUT
    X["Face crop<br/>224×224 RGB"]
  end
  subgraph BACKBONE["CLIP ViT-L/14 visual"]
    FZ["Non-LN weights<br/>FROZEN"]
    LN["50 LayerNorms<br/>θ ∈ R^102400<br/>TRAINABLE"]
  end
  subgraph FEAT
    Z["z = L2Norm CLS<br/>R^1024"]
  end
  subgraph HEAD["Prototype head"]
    PR["EMA / exact<br/>c_r, c_f"]
    GEO["w = norm(c_f−c_r)<br/>m̄ = (c_r+c_f)/2"]
    B["b, ρ shared"]
  end
  subgraph PRIV["Private latent TRAIN-ONLY"]
    MG["m_g, ρ_g<br/>per generator<br/>G×2 = 8"]
  end
  subgraph OUT
    TR["Train: ℓ=(s−b)/e^{ρ_g}"]
    DEP["Deploy: ℓ=(s−b)/e^{ρ}<br/>drop m_g,ρ_g"]
    P["p̂ = σ(ℓ)"]
  end
  X --> FZ --> LN --> Z --> PR --> GEO --> TR
  GEO --> DEP
  B --> TR
  B --> DEP
  MG --> TR
  TR --> P
  DEP --> P
```

---

## 2. Component-level architecture (train)

```mermaid
flowchart TB
  subgraph S0["S0 Preprocess"]
    A0["uint8 PNG crop"] --> A1["Augment train only:<br/>flip, affine, blur, jitter, JPEG 40–100"]
    A1 --> A2["/255 → CLIP mean/std<br/>B×3×224×224"]
  end
  subgraph S1["S1–S4 Encoder"]
    B0["Frozen ViT-L/14"] --> B1["Trainable LNs"]
    B1 --> B2["CLS h ∈ R^1024"]
    B2 --> B3["z = h/||h||"]
  end
  subgraph S5["S5–S8 Shared head"]
    C0["proto buffers"] --> C1["normalize c_r,c_f"]
    C1 --> C2["w, m̄"]
    C2 --> C3["s = (z−m̄)·w"]
    C3 --> C4["ℓ = (s−b)/e^{ρ_g}"]
  end
  subgraph S9["S9 Private"]
    D0["active g from batch"] --> D1["m_g, ρ_g"]
  end
  subgraph S10["S10–S13 Locked loss"]
    E0["L0: CE + align + unif + β margin + λ pen"]
    E1["PSC: (m_g − α ρ_g − γ)²"]
    E2["BGTC: (p̄_r−ε)² + (p̄_f−(1−ε))²"]
    E3["L = L0 + κ_PSC PSC + κ_BGTC BGTC"]
  end
  A2 --> B0
  B3 --> C0
  B3 --> C3
  D1 --> C4
  D1 --> E0
  D1 --> E1
  C4 --> E0
  C4 --> E2
  E0 --> E3
  E1 --> E3
  E2 --> E3
  E3 --> F0["Adam: θ, b, m_g, ρ_g"]
  F0 --> F1["EMA update c_r,c_f"]
  F0 --> F2["ρ ← 0.99ρ + 0.01ρ_g"]
```

---

## 3. Deploy / inference path

```mermaid
flowchart LR
  X["Face crops"] --> ENC["Frozen CLIP + trained LNs"]
  ENC --> Z["z unit CLS"]
  Z --> GEO["Frozen proto geometry<br/>w, m̄ from c_r,c_f"]
  GEO --> L["ℓ = (s − b) / e^ρ"]
  L --> P["p̂ = σ(ℓ)"]
  P --> V["Video score =<br/>mean frame p̂"]
  V --> Y["AUC / EER / Acc ..."]
  PRIV["m_g, ρ_g"] -.->|discarded| X2["not used"]
```

Sources: `predict_probs` (`M18.ipynb`), `predict_arch4c` (`M22b.ipynb`).

---

## 4. Dataset preprocessing pipeline

```mermaid
flowchart TB
  subgraph FFPP["FF++ c23 (train/val/test) — M0"]
    V1["Videos + frames_all"] --> M1["MTCNN on frames<br/>min_prob=0.9"]
    M1 --> C1["1.3× square crop → 224 PNG"]
    C1 --> I1["index/ffpp_c23.csv<br/>video-level split"]
  end
  subgraph DFD["DFD — M8a"]
    V2["DFD videos"] --> J2["JPEG round-trip<br/>from faces_dfd/pipeline.json"]
    J2 --> M2["MTCNN independent boxes"]
    M2 --> C2["faces_dfd + dfd_c23.csv"]
  end
  subgraph UADFV["UADFV — M9a"]
    V3["49+49 videos"] --> M3["Same crop protocol"]
    M3 --> C3["faces_uadfv + uadfv.csv"]
  end
  subgraph CDF["Celeb-DF-v2 — M9d / M22a"]
    V4["Pre-extracted frames<br/>888 real + 5645 fake"] --> M4["Same 32-frame MTCNN protocol"]
    M4 --> C4["faces_celebdf + celebdf_v2.csv<br/>208040 crops"]
  end
  I1 --> TRAIN["M18 FaceDataset + RoundRobinSampler"]
  C2 --> EVAL["Cross-dataset video AUC"]
  C3 --> EVAL
  C4 --> EVAL2["M22b full metrics"]
```

**Leakage controls (implemented):** splits and aggregation are **video-level**; FaceShifter held out of training generators; round-robin batches mix one fake generator with owned reals.

---

## 5. Training and optimization pipeline

```mermaid
flowchart TB
  S["Seed s ∈ {0,1,2}"] --> R["reset_model_from_pretrained(s)<br/>fresh CLIP + LN trainable"]
  R --> W["exact_prototypes warm start<br/>PROTO_WARM=512"]
  W --> L["RoundRobinSampler<br/>900 steps/epoch × 10"]
  L --> T["train_step:<br/>encode → arch4c_loss_locked → AdamSlots"]
  T --> CK["epoch_XX.pt + last.pt"]
  CK --> EV["predict_probs on<br/>FF++ test / DFD / UADFV"]
  EV --> RES["results.json video AUCs"]
  NOTE["Seed 0 may reuse M17 results<br/>REUSE_SEED0_FROM_M17=True"] -.-> S
```

---

## 6. Complete forward-pass (dimensions)

```mermaid
sequenceDiagram
  participant X as x (B,3,224,224)
  participant E as CLIP+LN
  participant Z as z (B,1024)
  participant H as Prototypes
  participant P as Private (train)
  participant L as Loss / σ
  X->>E: forward
  E->>Z: L2Norm CLS
  Z->>H: update EMA (train) / read buffers
  H->>H: w (1024), m̄ (1024), s (B,)
  alt training
    P->>L: ρ_g, m_g scalars
    H->>L: ℓ=(s−b)/e^{ρ_g}
    L->>L: L0+PSC+BGTC
  else deploy
    H->>L: ℓ=(s−b)/e^{ρ}
    L->>L: p̂=σ(ℓ) (B,)
  end
```

---

## 7. Arch4C vs Arch1 (structural)

```mermaid
flowchart TB
  subgraph Arch1["Arch1 GBLA"]
    A1["Full LN + linear 1024→2"]
    A2["Private δ_g on θ<br/>P-dim offsets"]
    A3["Loss: CE + λ||δ||²"]
    A4["Deploy P=104450"]
  end
  subgraph Arch4C["Arch4C locked"]
    B1["Full LN + prototype head<br/>no linear"]
    B2["Private m_g,ρ_g<br/>score-space scalars"]
    B3["Loss: L0+PSC+BGTC"]
    B4["Deploy P=102402"]
  end
  Arch1 -.->|same backbone family| Arch4C
```

---

## 8. Code map for diagram nodes

| Diagram node | Implementation |
|---|---|
| CLIP + LN | `Detector` + LN `requires_grad_(True)` in `M18.ipynb` |
| `encode` | `encode()` |
| Prototypes | `Arch4CState.proto`, `head_parts()`, `update_prototypes()` |
| Private | `state.m`, `state.rho_g` |
| Loss | `arch4c_loss_locked()` |
| Deploy | `predict_probs()` / `M22b.predict_arch4c()` |
| Preprocess FF++ | `M0.ipynb` |
| Preprocess DFD/UADFV/CDF | `M8a.ipynb`, `M9a.ipynb`, `M9d.ipynb` |
