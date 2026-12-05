"""Figures 3 and 4 of the DCSG paper: learning curves under compatibility drift.

Figure 3: severe compatibility drift on the original benchmark (results/sparse-severe), success rate,
failed executions and cost per episode. Figure 4: compatibility drift on the hardened benchmark
(results/vD-C-hard), success rate and failed executions per episode, with the ablation planners and the
oracle. Curves are computed as in experiment.py and experiment_d.py: a 50-episode moving average per
seed (or library-seed unit), then the mean over seeds (or units).

Usage: python fig_drift_curves.py [out_stem_fig3 out_stem_fig4]
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import style

REPO = Path(__file__).resolve().parents[2]
FIGDIR = REPO / "results" / "figures"
OUT3 = sys.argv[1] if len(sys.argv) > 2 else str(FIGDIR / "fig-severe-compatibility")
OUT4 = sys.argv[2] if len(sys.argv) > 2 else str(FIGDIR / "fig-hardened-compatibility")
for o in (OUT3, OUT4):
    Path(o).parent.mkdir(parents=True, exist_ok=True)
style.apply()


def mavg(x, w=50):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def curves(csv_path, drift, methods, cols):
    """Mean over units of the per-unit moving averages of the given columns."""
    raw = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(csv_path, newline="")):
        if r["drift"] != drift or r["method"] not in methods:
            continue
        unit = (r.get("world", "0"), r["seed"])
        raw[r["method"]][unit][int(r["episode"])] = [float(r[c]) for c in cols]
    out = {}
    for m, units in raw.items():
        per_unit = []
        for eps in units.values():
            a = np.array([eps[e] for e in sorted(eps)])
            per_unit.append(np.stack([mavg(a[:, k]) for k in range(len(cols))]))
        out[m] = np.mean(np.stack(per_unit), axis=0)
        out[m + "#units"] = len(units)
    return out


def draw(series, methods, rows, drift_eps, out, ncol, figsize, legend_cols):
    fig, axes = plt.subplots(1, len(rows), figsize=figsize, sharex=True)
    for k, (ax, label) in enumerate(zip(axes, rows)):
        for m in methods:
            y = series[m][k]
            style.plot_planner(ax, np.arange(len(y)) + 50, y, m, label=(k == 0))
        style.finish_axis(ax, drift_eps)
        ax.set_title(label, fontsize=9.5)
        ax.set_xlabel("Episode")
    fig.legend(loc="lower center", ncol=legend_cols, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.4, columnspacing=1.2)
    return fig, axes


# Figure 3: severe compatibility drift, original benchmark
run3 = REPO / "results" / "sparse-severe"
cfg3 = json.load(open(run3 / "vC-config.json"))
m3 = ["flat_greedy", "graph_static", "flat_ucs", "dcsg_lite"]
s3 = curves(run3 / "vC-episodes.csv", "invalidate", m3, ["solved", "failures", "total_cost"])
eps3 = list(range(cfg3["drift_every"], cfg3["episodes"], cfg3["drift_every"]))
fig, axes = draw(s3, m3, ["Success rate", "Failed executions per episode", "Cost per episode"], eps3, OUT3,
                 3, (6.7, 2.55), 4)
fig.subplots_adjust(left=0.07, right=0.965, top=0.9, bottom=0.33, wspace=0.30)
fig.savefig(OUT3 + ".pdf"); fig.savefig(OUT3 + ".png", dpi=300); plt.close(fig)
print("fig3 units", s3["dcsg_lite#units"], "ucs==static", np.allclose(s3["flat_ucs"], s3["graph_static"]))

# Figure 4: hardened benchmark, compatibility drift
run4 = REPO / "results" / "vD-C-hard"
cfg4 = json.load(open(run4 / "vD-config.json"))
m4 = ["graph_static", "flat_comp", "graph_learn", "dcsg_lite", "oracle", "flat_ucs"]
s4 = curves(run4 / "vD-episodes.csv", "invalidate", m4, ["solved", "failures"])
eps4 = list(range(cfg4["drift_every"], cfg4["episodes"], cfg4["drift_every"]))
fig, axes = draw(s4, m4, ["Success rate", "Failed executions per episode"], eps4, OUT4,
                 2, (6.7, 2.85), 3)
fig.subplots_adjust(left=0.07, right=0.965, top=0.91, bottom=0.34, wspace=0.20)
fig.savefig(OUT4 + ".pdf"); fig.savefig(OUT4 + ".png", dpi=300); plt.close(fig)
print("fig4 units", s4["dcsg_lite#units"], "ucs==static", np.allclose(s4["flat_ucs"], s4["graph_static"]))
