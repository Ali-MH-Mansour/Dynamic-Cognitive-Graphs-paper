---
name: "DCSG synthetic-drift experiment — version C (corrected, reproducible)"
description: "Sidecar for ACT-00068-dcsg-experiment-vC.py: the rebuilt experiment (review §5, P1-1…P1-5, P2-1, P3-1, plus the compatibility-context fix C-6). One script, NumPy only, Matplotlib for figures; multi-seed, common random numbers, task-conditioned candidate set, flat_ucs control, competence in planning, planning-effort and recovery-time metrics. Replaces both versions in ACT-00068-002-02-file.ipynb."
type: code
tier: deliverable
activity: "[[ACT-00068-activity]]"
created: 2026-10-19
updated: 2026-10-19
---

# ACT-00068-dcsg-experiment-vC.py

**What it is.** The corrected experiment the User asked for in It.003 ("هل ستقوم بتصحيح الكود واعطائي نسخة لاعادة تنفيذ التجربة؟"). It is a plain script rather than a notebook so it can run from a terminal with multiprocessing; paste the sections into notebook cells if a notebook is preferred — the file is laid out in that order (environment, graph state, planning, episode, drift, runner, analysis, plots).

**Run it.**

```
pip install numpy matplotlib
python ACT-00068-dcsg-experiment-vC.py --quick                       # smoke test, ~1 min
python ACT-00068-dcsg-experiment-vC.py --seeds 10 --episodes 1000 --F 200 --init-on 20 --rollout-steps 8 --plots --out results/sparse-mild
python ACT-00068-dcsg-experiment-vC.py --seeds 10 --episodes 1000 --F 200 --init-on 20 --rollout-steps 8 --drift-frac 0.25 --drift-eta 0.2 --compat-fail-p 0.95 --plots --out results/sparse-severe
python ACT-00068-dcsg-experiment-vC.py --seeds 5 --episodes 600 --drift-every 150 --plots --out results/dense-F50-mild
```

The three commands reproduce the three result folders in `../results/`. Each writes `vC-episodes.csv` (every episode, every seed), `vC-summary.csv` (mean ± 95 % CI per method), `vC-paired.csv` (per-seed paired differences), `vC-config.json`, and with `--plots` the figures `vC-fig-degrade.{pdf,png}` and `vC-fig-invalidate.{pdf,png}`.

**What changed against version B** is listed in the file's docstring (P1-1 to P3-1 and C-6). The short version: no arbitrary 60-skill cap, a proper control (`flat_ucs`), competence actually used in planning, pruned edges actually excluded, three seeded random streams shared by all methods, ten seeds with confidence intervals, planning effort and recovery time measured, and the "previous skill" for compatibility drift is the last skill that changed the state.

**Parameters worth knowing.** `W0 = 0.5`, `BETA_W = 0.2`, `W_THRESHOLD = 0.3`, `NODE_DISCOUNT = 0.97` are module constants at the top of the graph-state section. The world is fixed by `--world-seed` (42); the per-seed streams are `[seed, 1]` tasks, `[seed, 2, episode]` execution noise, `[seed, 3]` drift.
