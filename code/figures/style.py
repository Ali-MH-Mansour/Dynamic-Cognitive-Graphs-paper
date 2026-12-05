"""Shared style of the paper's curve figures: one colour and line style per planner, used by every figure."""
import matplotlib.pyplot as plt

RC = {"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
      "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6}

# planner -> (colour, line style, z-order); flat_ucs is dashed and drawn on top because it
# coincides with graph_static in every run
PLANNER = {
    "flat_greedy": ("0.55", "-", 2),
    "graph_static": ("tab:green", "-", 3),
    "flat_comp": ("tab:orange", "-", 3),
    "graph_learn": ("tab:purple", "-", 4),
    "dcsg_lite": ("tab:red", "-", 5),
    "oracle": ("tab:brown", "-", 3),
    "flat_ucs": ("tab:blue", (0, (2.2, 2.2)), 6),
}
LABEL = {"flat_ucs": "flat_ucs (coincides with graph_static)"}


def plot_planner(ax, x, y, m, label=True):
    col, ls, z = PLANNER[m]
    ax.plot(x, y, color=col, ls=ls, lw=0.9, zorder=z, label=LABEL.get(m, m) if label else None)


def finish_axis(ax, drift_eps):
    for e in drift_eps:
        ax.axvline(e, color="0.55", ls="--", lw=0.6, zorder=1)
    ax.grid(axis="y", color="0.9", lw=0.4, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 1000)
    ax.set_xticks([200, 400, 600, 800, 1000])


def apply():
    plt.rcParams.update(RC)
