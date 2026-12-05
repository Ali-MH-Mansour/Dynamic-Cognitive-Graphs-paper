"""Figure 2 of the DCSG paper: mild drift, degradation (left) and compatibility (right).
Recomputes the curves exactly as code/experiment.py make_plots does (per-seed 50-episode moving average, then mean over seeds)."""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "figures" / "fig-mild-drift")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(REPO / "results" / "sparse-mild" / "vC-config.json"))
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

raw = defaultdict(lambda: defaultdict(dict))   # (drift, method) -> seed -> episode -> (solved, failures, cost)
for r in csv.DictReader(open(REPO / "results" / "sparse-mild" / "vC-episodes.csv", newline="")):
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
STY = [  # method, label, colour, linestyle, width, z
    ("flat_greedy", "flat_greedy", "tab:blue", "-", 0.9, 2),
    ("graph_static", "graph_static", "tab:green", "-", 0.9, 3),
    ("flat_ucs", "flat_ucs (coincides with graph_static)", "tab:orange", (0, (2.2, 2.2)), 0.9, 4),
    ("dcsg_lite", "dcsg_lite", "tab:red", "-", 0.9, 5),
]
ROWS = ["Success rate", "Failed executions per episode", "Cost per episode"]
COLS = [("degrade", "Degradation drift"), ("invalidate", "Compatibility drift")]

fig, axes = plt.subplots(3, 2, figsize=(6.7, 6.0), sharex=True, sharey="row")
for c, (d, title) in enumerate(COLS):
    for m, label, col, ls, lw, z in STY:
        y = series[(d, m)]
        x = np.arange(y.shape[1]) + 50
        for k in range(3):
            axes[k, c].plot(x, y[k], color=col, ls=ls, lw=lw, zorder=z, label=label if (k == 0 and c == 0) else None)
    for k in range(3):
        ax = axes[k, c]
        for e in drift_eps:
            ax.axvline(e, color="0.55", ls="--", lw=0.6, zorder=1)
        ax.grid(axis="y", color="0.9", lw=0.4, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if c == 0:
            ax.set_ylabel(ROWS[k])
    axes[0, c].set_title(title, fontsize=9.5)
    axes[2, c].set_xlabel("Episode")
axes[0, 0].set_xlim(0, 1000); axes[0, 0].set_xticks([200, 400, 600, 800, 1000])
fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.4, columnspacing=1.4)
fig.subplots_adjust(left=0.10, right=0.975, top=0.95, bottom=0.12, hspace=0.18, wspace=0.10)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
for d, _ in COLS:
    print(d, {m: round(float(series[(d, m)][0].mean()), 4) for m, *_ in STY},
          "ucs==static", np.allclose(series[(d, "flat_ucs")], series[(d, "graph_static")]))
