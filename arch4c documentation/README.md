# Arch4C Documentation

End-to-end technical record of the locked **Arch4C + `PSC_BGTC`** recipe.

## Primary deliverable (PDF)

| File | Description |
|---|---|
| [`arch4c_complete_technical_report.pdf`](arch4c_complete_technical_report.pdf) | Full report (same style as `docs1/complete_research_progress_report.pdf`) |
| [`arch4c_complete_technical_report.tex`](arch4c_complete_technical_report.tex) | LaTeX source — compile with `tectonic arch4c_complete_technical_report.tex` |

## Companion Markdown (source notes)

| File | Contents |
|---|---|
| `ARCH4C_COMPLETE_TECHNICAL_REPORT.md` | Investigation write-up |
| `ARCH4C_MATHEMATICAL_FORMULATION.md` | Equations / gradients / params |
| `ARCH4C_ARCHITECTURE_DIAGRAM.md` | Mermaid diagrams |
| `ARCH4C_RESEARCH_CONTRIBUTIONS.md` | Novelty triage |
| `ARCH4C_JOURNAL_METHODOLOGY.md` | Manuscript methodology draft |
| `ARCH4C_EXPERIMENTAL_STATUS.md` | Verified metrics + gaps |
| `ARCH4C_EXPERIMENT_LOG.md` | Post-lock experiment records (EXP-M28 → EXP-M36) + supervisor feedback tracker |

**Status 2026-12-11:** Markdown files carry dated amendments for EXP-M28 → EXP-M29 (exact-prototype head, 8 external datasets, calibration). The `.tex` sources carry the same amendment (box at the start; the technical report also has a new post-lock section) and the PDFs were regenerated on 2026-12-11.

**Status 2026-12-14:** second amendment for EXP-M30 (label-smoothing baseline) and EXP-M31 (leave-one-generator-out), in the Markdown files (new §6e–§6f of the status report) and the `.tex` sources; PDFs regenerated on 2026-12-14.

**Status 2026-12-15:** third amendment for EXP-M32 (component ablations: learned direction, shared private pair). Neither component is necessary for NT AUC; the fixed prototype direction produces the in-domain calibration; the NT gain over λ=∞ is restated (test-set CI includes 0). Markdown files (new §6g of the status report) and `.tex` sources; PDFs regenerated on 2026-12-15.

**Status 2026-12-16:** fourth amendment for EXP-M33 (PEFT Pareto: at ~100k parameters Arch4C is better calibrated than LoRA, adapters and VPT-deep, and at parity on seen-generator AUC) and EXP-M34 (CPU diagnostics: DF-40 shares source videos with FF++; M0 geometry explained; FakeAVCeleb breakdown; AP/EER). Markdown files (new §6h–§6i of the status report) and `.tex` sources; PDFs regenerated on 2026-12-16.

**Status 2026-12-16 (b):** fifth amendment for EXP-M35 (CPU checks: the 279 narrower F2F/NT frames are centre crops, so M0 stretched those fake crops by ≈ 2.7%; no geometry cue; DF-40 reals are FF++ originals, AUC unchanged with test-id reals only) and EXP-M36 (PEFT runs on all 8 external datasets: external calibration vs PEFT not supported — level with LoRA, better than adapters and VPT-deep; corrected re-crop of the affected test videos shows no geometry cue). Markdown files (new §6j–§6k of the status report) and `.tex` sources; PDFs regenerated on 2026-12-16.

**Truth order:** `M18.ipynb` / `runs/paper_tables/` ≻ Markdown ≻ narrative. No training or architecture changes were made for this documentation pack.
