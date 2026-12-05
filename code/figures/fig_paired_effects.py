"""Figure 5 of the DCSG paper: forest plot of the paired success-rate differences."""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "figures" / "fig-paired-effects")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

def paired(run):
    out = {}
    for r in csv.DictReader(open(REPO / "results" / run / "vD-paired.csv", newline="")):
        if r["metric"] == "success_rate":
            out[(r["drift"], r["a"], r["b"])] = (100 * float(r["mean_diff"]), 100 * float(r["ci95"]))
    return out

RUNS = [("Mild", "vD-A-mild"), ("Severe", "vD-A-severe"), ("Hardened", "vD-C-hard")]
DATA = {name: paired(run) for name, run in RUNS}
PAIRS = [  # (a, b, label, marker, face)
    ("flat_comp", "flat_ucs", "node statistics only (flat_comp − flat_ucs)", "o", "white"),
    ("graph_learn", "graph_static", "edge learning only (graph_learn − graph_static)", "s", "0.55"),
    ("dcsg_lite", "graph_static", "both (dcsg_lite − graph_static)", "D", "black"),
    ("oracle", "flat_ucs", "oracle headroom (oracle − flat_ucs)", "^", "white"),
]
OFF = [0.27, 0.09, -0.09, -0.27]

fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.08})
for ax, drift, title, xlim in [(axes[0], "degrade", "Degradation drift", (-0.6, 1.6)),
                               (axes[1], "invalidate", "Compatibility drift", (-1.0, 15.0))]:
    for row, (name, _) in enumerate(RUNS):
        y0 = len(RUNS) - 1 - row
        if row % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="0.94", lw=0, zorder=0)
        for (a, b, label, mk, face), off in zip(PAIRS, OFF):
            m, ci = DATA[name][(drift, a, b)]
            ax.errorbar(m, y0 + off, xerr=ci, fmt=mk, ms=4.2, mfc=face, mec="black", mew=0.7,
                        ecolor="black", elinewidth=0.7, capsize=1.8, zorder=3,
                        label=label if (row == 0 and drift == "degrade") else None)
    ax.axvline(0, color="0.35", lw=0.6, ls="--", zorder=1)
    ax.set_xlim(*xlim); ax.set_ylim(-0.5, len(RUNS) - 0.5)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Difference in success rate (percentage points)")
    ax.set_yticks(range(len(RUNS)))
    ax.grid(axis="x", color="0.85", lw=0.4, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_yticklabels([n for n, _ in RUNS][::-1])
axes[1].set_yticklabels([])
axes[1].tick_params(axis="y", length=0)
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, -0.02),
           handletextpad=0.3, columnspacing=1.4)
fig.subplots_adjust(left=0.10, right=0.99, top=0.91, bottom=0.33)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
for name, _ in RUNS:
    print(name, {k[0][:3] + ":" + k[1]: tuple(round(v, 2) for v in DATA[name][k]) for k in DATA[name]
                 if (k[1], k[2]) in {(p[0], p[1]) for p in PAIRS}})
