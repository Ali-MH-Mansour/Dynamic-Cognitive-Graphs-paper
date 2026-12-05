"""Figure 2 of the DCSG paper: mild drift, degradation (left) and compatibility (right).
Recomputes the curves exactly as code/experiment.py make_plots does (per-seed 50-episode moving average, then mean over seeds)."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style

REPO = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "figures" / "fig-mild-drift")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
RUN = REPO / "results" / "sparse-mild"
cfg = json.load(open(RUN / "vC-config.json"))
style.apply()

raw = defaultdict(lambda: defaultdict(dict))   # (drift, method) -> seed -> episode -> (solved, failures, cost)
for r in csv.DictReader(open(RUN / "vC-episodes.csv", newline="")):
    raw[(r["drift"], r["method"])][int(r["seed"])][int(r["episode"])] = (float(r["solved"]), float(r["failures"]), float(r["total_cost"]))

def mavg(x, w=50):
    return np.convolve(x, np.ones(w) / w, mode="valid")

series = {}
for key, seeds in raw.items():
    curves = []
    for s, eps in seeds.items():
        a = np.array([eps[e] for e in sorted(eps)])
        curves.append(np.stack([mavg(a[:, 0]), mavg(a[:, 1]), mavg(a[:, 2])]))
    series[key] = np.mean(np.stack(curves), axis=0)

drift_eps = list(range(cfg["drift_every"], cfg["episodes"], cfg["drift_every"]))
SHOW = ["flat_greedy", "graph_static", "flat_ucs", "dcsg_lite"]
ROWS = ["Success rate", "Failed executions per episode", "Cost per episode"]
COLS = [("degrade", "Degradation drift"), ("invalidate", "Compatibility drift")]

fig, axes = plt.subplots(3, 2, figsize=(6.7, 6.0), sharex=True, sharey="row")
for c, (d, title) in enumerate(COLS):
    for m in SHOW:
        y = series[(d, m)]
        x = np.arange(y.shape[1]) + 50
        for k in range(3):
            style.plot_planner(axes[k, c], x, y[k], m, label=(k == 0 and c == 0))
    for k in range(3):
        style.finish_axis(axes[k, c], drift_eps)
        if c == 0:
            axes[k, c].set_ylabel(ROWS[k])
    axes[0, c].set_title(title, fontsize=9.5)
    axes[2, c].set_xlabel("Episode")
fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.4, columnspacing=1.4)
fig.subplots_adjust(left=0.10, right=0.975, top=0.95, bottom=0.12, hspace=0.18, wspace=0.10)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
for d, _ in COLS:
    print(d, {m: round(float(series[(d, m)][0].mean()), 4) for m in SHOW},
          "ucs==static", np.allclose(series[(d, "flat_ucs")], series[(d, "graph_static")]))
