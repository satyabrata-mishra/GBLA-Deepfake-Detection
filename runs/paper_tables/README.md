# paper_tables

Generated for paper integration from M18 / M19 / M20 (M21 export).

| file | contents |
|---|---|
| `main_comparison.csv` | A0 / full-LN / Arch1 / Arch4C locked (mean±std) |
| `loss_ablation.csv` | L0 / PSC / BGTC / PSC_BGTC (mean±std) |
| `per_seed_all.csv` | every seed row (filled by cluster `M21.ipynb` from run CSVs) |
| `aims_checklist.json` | four aims + evidence map |
| `locked_recipe.json` | frozen architecture + loss hyperparameters |

**Locked model:** Arch4C + `PSC_BGTC` · deployed P = 102402

**Headline (n=3):** seen 96.85±0.11 · NT 89.42±0.19 · FSh 92.00±0.96 · DFD 96.65±0.10

Re-run on cluster: open `M21.ipynb` (reads `runs/m18|m19|m20`) to refresh all files including `per_seed_all.csv`.
