---
name: "Version C results — three runs (sparse mild, sparse severe, dense F=50)"
description: "Pointer for the non-markdown files in this folder: per-episode CSVs, summary and paired-difference CSVs, config JSONs, run logs and the figure pairs for the version C experiment. Produced 2026-10-19 by ACT-00068-dcsg-experiment-vC.py; the numbers are quoted in the §8 draft (ACT-00068-dcsg-section-8-results-draft)."
type: data
tier: support
activity: "[[ACT-00068-activity]]"
created: 2026-10-19
updated: 2026-10-19
---

# Version C results

| Folder | World | Drift | Seeds × episodes | Command |
| --- | --- | --- | --- | --- |
| `sparse-mild/` | F = 200, n = 200, init_on = 20, rollout 8, budget 8 (|E|/|V| ≈ 4.4) | δ = 0.10, η = 0.5, q = 0.9 every 200 episodes | 10 × 1000 | see `../code/ACT-00068-dcsg-experiment-vC.py.md` |
| `sparse-severe/` | same world | δ = 0.25, η = 0.2, q = 0.95 | 10 × 1000 | same with the three drift flags |
| `dense-F50-mild/` | the manuscript's original world, F = 50 (|E|/|V| ≈ 17) | δ = 0.10, η = 0.5, q = 0.9 every 150 episodes | 5 × 600 | smaller because each episode is about 20× slower |

Inside each folder: `vC-episodes.csv` (seed, drift, method, episode, solved, steps, failures, total_cost, expansions, cand_size), `vC-summary.csv` (one row per drift × method, every metric with its `_ci95`), `vC-paired.csv` (per-seed paired differences a − b with CI and the count of seeds where a > b), `vC-config.json`, `vC-fig-degrade.pdf/.png` and `vC-fig-invalidate.pdf/.png` (three panels: success, failures, cost; 50-episode moving average over seeds; dashed lines are drift events). The `*.log` files beside the folders are the console output of each run, including the summary tables.

Method names: `flat_greedy` (one-step heuristic, no search), `flat_ucs` (search over all skills — the control), `graph_static` (search on the candidate set from the frozen graph), `dcsg_lite` (search on the learned graph with competence-weighted cost and pruned edges).
