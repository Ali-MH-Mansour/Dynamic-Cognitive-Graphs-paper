# experiment_d.py — version D: ablation, oracle, noisy graph, hardened benchmark

**What it is.** An extension of `experiment.py` (version C). It imports the version-C environment, graph state, update protocol, candidate induction and search unchanged, and adds the experiments a pre-submission review asked for. A run with `--condition A --no-fallback` reproduces version C exactly for the four planners the two versions share. This was checked on the smoke setting and on the full mild run; see `../results/README-vD.md`.

## Planners

| Planner | Candidate set | Node cost | Pruned edges | Learns |
| --- | --- | --- | --- | --- |
| `flat_greedy` | all skills, one-step heuristic | – | – | – |
| `flat_ucs` | all skills | cᵢ | – | – |
| `flat_comp` *(new)* | all skills | cᵢ / p̂ᵢ | – | node statistics |
| `graph_static` | frozen initial graph | cᵢ | – | – |
| `graph_learn` *(new)* | learned graph | cᵢ | excluded | edges (proposals, weights) |
| `dcsg_lite` | learned graph | cᵢ / p̂ᵢ | excluded | nodes and edges |
| `oracle` *(new)* | all skills | cᵢ / pᵢ (true, current) | broken edges excluded | – (knows the drift) |

`flat_comp` and `graph_learn` split `dcsg_lite` into its two mechanisms. `oracle` bounds what any adaptive planner can gain.

## Conditions

- **A, replication with ablation.** This is version C's sparse benchmark (F = 200, 200 skills, x₀ with 20 features, rollout 8, goal 6, budget 8, drift every 200 episodes). Mild drift is δ = 0.10, η = 0.5, q = 0.9; severe drift is δ = 0.25, η = 0.2, q = 0.95. It runs 10 seeds × 1,000 episodes with no fallback.
- **B, noisy initial graph.** There is no drift. The initial observed graph misses 30 % or 60 % of the true PREREQ edges, drawn per seed. When the induced candidate set yields no plan, the graph planners fall back to flat search. This is counted only when the fallback finds a plan. A successful trace can then contain the missing edges, and the proposal step can restore them. Runs are 10 seeds × 600 episodes.
- **C, hardened benchmark.**
  - Goals are drawn only from features not true in x₀.
  - x₀ has 10 features and the rollout runs 12 steps.
  - The budget is the length of the cost-optimal deterministic plan plus 2. Lengths range from 3 to 10 steps.
  - Degraded skills become unusable: δ = 0.10, p ← 0.01.
  - Broken edges always fail: δ = 0.10, q = 1.
  - Drift occurs every 200 episodes.
  - There are three skill libraries (world seeds 42, 7 and 2026) × 10 seeds × 1,000 episodes.

## Metrics added

- Success on non-trivial tasks.
- Planning wall-clock time per episode, including candidate induction. It is measured inside worker processes, so it is indicative only.
- Fallback rate.
- Post-drift success over the 50 episodes after each event.
- Excess failures over the 100 episodes after each event, relative to the 100 before.
- Edges added and how many of them are true edges.
- Edges pruned and how many of them are broken.

Intervals are two-sided 95 % Student-t intervals across independent units (world × seed). Paired differences report how many units go each way.

## Commands

```
python code/experiment_d.py --condition A --no-fallback --plots --out results/vD-A-mild
python code/experiment_d.py --condition A --no-fallback --drift-frac 0.25 --drift-eta 0.2 --compat-fail-p 0.95 --plots --out results/vD-A-severe
python code/experiment_d.py --condition B --miss 0.3 --episodes 600 --out results/vD-B-miss30
python code/experiment_d.py --condition B --miss 0.6 --episodes 600 --out results/vD-B-miss60
python code/experiment_d.py --condition C --worlds 42,7,2026 --plots --out results/vD-C-hard
```

Each run writes `vD-episodes.csv`, `vD-summary.csv`, `vD-paired.csv` and `vD-config.json`. With `--plots` it also writes `vD-fig-<drift>.{pdf,png}`.
