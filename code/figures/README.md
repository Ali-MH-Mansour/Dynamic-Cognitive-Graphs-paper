# Figure scripts

Scripts that draw the paper's figures and the Algorithm 1 box. Each writes a PDF and a 300 dpi PNG to `results/figures/` by default, or to the path stem given as the first argument.

| Script | Output | Data |
| --- | --- | --- |
| `fig_overview.py` | Figure 1: framework overview (skill graph, closed loop, update protocol); parts not evaluated are drawn in grey | none (illustrative) |
| `fig_algorithm.py` | Algorithm 1: DCSG-lite, checked line by line against `code/experiment.py` | none |
| `fig_mild_drift.py` | Figure 2: mild drift, degradation and compatibility, success, failed executions and cost as 50-episode moving averages | `results/sparse-mild/vC-episodes.csv`, `vC-config.json` |
| `fig_paired_effects.py` | Figure 5: paired differences in success rate with 95% Student-t intervals | `results/vD-A-mild`, `vD-A-severe`, `vD-C-hard`: `vD-paired.csv` |

Figures 3 and 4 are the `vC-fig-invalidate` and `vD-fig-invalidate` plots written by `experiment.py` and `experiment_d.py` themselves.

Requirements: Python 3, numpy, matplotlib, and the Times New Roman font (matplotlib falls back to its default serif font without it).

```
python code/figures/fig_mild_drift.py
python code/figures/fig_paired_effects.py out/fig5
```
