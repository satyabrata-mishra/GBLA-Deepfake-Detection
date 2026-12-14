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
| `ARCH4C_EXPERIMENT_LOG.md` | Post-lock experiment records (EXP-M28 → EXP-M31) + supervisor feedback tracker |

**Status 2026-12-11:** Markdown files carry dated amendments for EXP-M28 → EXP-M29 (exact-prototype head, 8 external datasets, calibration). The `.tex` sources carry the same amendment (box at the start; the technical report also has a new post-lock section) and the PDFs were regenerated on 2026-12-11.

**Status 2026-12-14:** second amendment for EXP-M30 (label-smoothing baseline) and EXP-M31 (leave-one-generator-out), in the Markdown files (new §6e–§6f of the status report) and the `.tex` sources; PDFs regenerated on 2026-12-14.

**Truth order:** `M18.ipynb` / `runs/paper_tables/` ≻ Markdown ≻ narrative. No training or architecture changes were made for this documentation pack.
