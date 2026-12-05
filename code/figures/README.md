# Figure scripts

Scripts that draw the paper's figures and the Algorithm 1 box. Each writes a PDF and a 300 dpi PNG to `results/figures/` by default, or to the path stem given as the first argument.

| Script | Output | Data |
| --- | --- | --- |
| `fig_overview.py` | Figure 1: framework overview (skill graph, closed loop, update protocol); parts not evaluated are drawn in grey | none (illustrative) |
| `fig_algorithm.py` | Algorithm 1: DCSG-lite, checked line by line against `code/experiment.py` | none |
| `fig_mild_drift.py` | Figure 2: mild drift, degradation and compatibility, success, failed executions and cost as 50-episode moving averages | `results/sparse-mild/vC-episodes.csv`, `vC-config.json` |
| `fig_drift_curves.py` | Figures 3 and 4: severe compatibility drift on the original benchmark, and compatibility drift on the hardened benchmark with the ablation planners and the oracle | `results/sparse-severe/vC-episodes.csv`, `results/vD-C-hard/vD-episodes.csv` |
| `fig_paired_effects.py` | Figure 5: paired differences in success rate with 95% Student-t intervals | `results/vD-A-mild`, `vD-A-severe`, `vD-C-hard`: `vD-paired.csv` |

`style.py` holds the colour and line style of each planner, shared by Figures 2–4.

Requirements: Python 3, numpy, matplotlib, and the Times New Roman font (matplotlib falls back to its default serif font without it).

```
python code/figures/fig_mild_drift.py
python code/figures/fig_paired_effects.py out/fig5
```
