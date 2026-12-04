# Dynamic Cognitive Graphs — synthetic-drift experiment

Reproducible experiment code and results for the paper **"From Static Skill Repositories to
Dynamic Cognitive Graphs"** (submitted to *Informatics and Automation*, ia.spcras.ru).

The paper studies how an LLM agent's skill library should adapt when the environment drifts
(skills degrade or stop working, dependencies between skills break). This repository holds the
synthetic benchmark used to compare four planning strategies:

- `flat_greedy` — one-step heuristic, no search
- `flat_ucs` — uniform-cost search over all skills (the control)
- `graph_static` — search over the candidate set induced by a frozen skill graph
- `dcsg_lite` — search over the *learned* skill graph, with competence-weighted cost and pruned
  edges (the method the paper proposes)

## Layout

```
code/
  experiment.py       the experiment — a single NumPy + Matplotlib script, no other dependencies
  experiment.md        what it does, what changed vs the earlier draft of the experiment, and
                       the exact commands used to produce each results/ folder
results/
  README.md            what each results folder/file is
  sparse-mild/          F = 200 world, mild drift   (10 seeds x 1000 episodes)
  sparse-severe/        F = 200 world, severe drift (10 seeds x 1000 episodes)
  dense-F50-mild/        F = 50 world, mild drift    (5 seeds x 600 episodes)
  *.log                  console output of each run (includes the summary tables)
```

## Reproducing the results

```bash
pip install -r requirements.txt

python code/experiment.py --seeds 10 --episodes 1000 --F 200 --init-on 20 --rollout-steps 8 \
    --plots --out results/sparse-mild

python code/experiment.py --seeds 10 --episodes 1000 --F 200 --init-on 20 --rollout-steps 8 \
    --drift-frac 0.25 --drift-eta 0.2 --compat-fail-p 0.95 --plots --out results/sparse-severe

python code/experiment.py --seeds 5 --episodes 600 --drift-every 150 --plots \
    --out results/dense-F50-mild
```

Each run writes `vC-episodes.csv` (every episode, every seed), `vC-summary.csv` (mean ± 95% CI
per method), `vC-paired.csv` (per-seed paired differences), `vC-config.json`, and — with
`--plots` — the figure pair `vC-fig-degrade.{pdf,png}` / `vC-fig-invalidate.{pdf,png}`.

A quick smoke test (~1 minute): `python code/experiment.py --quick`.

The world is fixed by `--world-seed` (default 42); per-seed task order, execution noise and
drift are three independent random streams, shared across all four methods for a fair
comparison. Details of the benchmark and every method are in `code/experiment.md` and in the
paper itself.

## License

No license file is attached yet; contact the author before reuse.
