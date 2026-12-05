"""Figure 1 of the DCSG paper: framework overview in three panels (graph, closed loop, update protocol)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Polygon

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "figures" / "fig-overview")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 7.6})

W_CM, H_CM, Y0 = 17.0, 14.6, 0.85
fig = plt.figure(figsize=(W_CM / 2.54, (H_CM - Y0) / 2.54))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_CM); ax.set_ylim(Y0, H_CM); ax.axis("off")

INK, GREY, LIGHT, SHADE = "black", "0.6", "0.82", "#d9e3ee"

def box(x, y, w, h, txt="", fc="white", ec=INK, ls="-", lw=0.8, fs=7.6, r=0.12, color=INK, z=2, **kw):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, ls=ls, lw=lw, zorder=z)
    ax.add_patch(p)
    if txt:
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=color, zorder=z + 1, **kw)
    return p

def arrow(a, b, color=INK, ls="-", lw=0.8, style="-|>", rad=0.0, z=1, ms=7, A=None, B=None):
    p = FancyArrowPatch(posA=a, posB=b, patchA=A, patchB=B,
                        arrowstyle=style, mutation_scale=ms, color=color, ls=ls, lw=lw,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=1.5, shrinkB=1.5)
    ax.add_patch(p)
    return p

def center(p):
    return (p.get_x() + p.get_width() / 2, p.get_y() + p.get_height() / 2)

def title(x, y, letter, txt):
    ax.text(x, y, f"({letter})", fontweight="bold", fontsize=9, va="center")
    ax.text(x + 0.62, y, txt, fontsize=8.6, va="center")

# ================================================================ panel (a)
title(0.15, 14.15, "a", "Skill graph and the subgraph induced for one goal")
NW, NH = 1.45, 0.62
N = {  # name: (x, y, in S_t)
    "fetch": (1.0, 12.55, True), "parse": (3.2, 12.55, True), "clean": (5.4, 12.55, True),
    "stats": (3.2, 10.6, True), "join": (5.4, 10.6, True), "plot": (7.6, 10.6, True),
    "report": (7.6, 8.75, True), "export_v1": (5.4, 8.75, False), "email": (9.8, 8.75, False),
}
P = {}
for name, (x, y, ins) in N.items():
    P[name] = box(x, y, NW, NH, name, fc=SHADE if ins else "white", z=3)
box(7.6, 8.75, NW + 0.16, NH + 0.16, fc="none", lw=0.6, z=2)
ax.text(7.6, 8.2, r"goal $g$", ha="center", va="top", fontsize=7.2, style="italic")

def edge(u, v, w, pos=0.5, off=(0.0, 0.24), pruned=False):
    col = GREY if pruned else INK
    arrow(N[u][:2], N[v][:2], A=P[u], B=P[v], color=col, ls="--" if pruned else "-")
    (x1, y1), (x2, y2) = N[u][:2], N[v][:2]
    mx, my = x1 + pos * (x2 - x1) + off[0], y1 + pos * (y2 - y1) + off[1]
    ax.text(mx, my, f"{w:.2f}", ha="center", va="center", fontsize=6.8, color=col, zorder=4)

edge("fetch", "parse", 0.68)
edge("parse", "clean", 0.60)
edge("parse", "stats", 0.50, off=(-0.3, 0))
edge("clean", "join", 0.60, off=(0.3, 0))
edge("stats", "join", 0.50)
edge("join", "plot", 0.68)
edge("plot", "report", 0.60, off=(0.3, 0))
edge("report", "email", 0.50)
edge("export_v1", "report", 0.26, pruned=True)
ax.text(6.5, 8.75, r"$\times$", ha="center", va="center", fontsize=10, color=GREY, zorder=5)
ax.text(5.4, 8.2, r"pruned: $w < w_{\min}$", ha="center", va="top", fontsize=6.9, color=GREY, style="italic")

# framework-only elements in grey
arrow(N["clean"][:2], N["plot"][:2], A=P["clean"], B=P["plot"], color=GREY, ls=(0, (4, 2)))
ax.text(6.75, 11.75, "COMPOSE", ha="center", va="center", fontsize=6.4, color=GREY, rotation=-40)
arrow(N["export_v1"][:2], N["plot"][:2], A=P["export_v1"], B=P["plot"], color=GREY, ls=":", style="|-|", ms=3)
ax.text(6.25, 9.85, "MUTEX", ha="center", va="center", fontsize=6.4, color=GREY, rotation=40)
ell = Ellipse((1.0, 9.0), 1.6, 0.7, fc="white", ec=GREY, ls="--", lw=0.7, zorder=3)
ax.add_patch(ell)
ax.text(1.0, 9.0, "concept:\ntable", ha="center", va="center", fontsize=6.6, color=GREY, zorder=4)
arrow((1.0, 9.0), N["stats"][:2], A=ell, B=P["stats"], color=GREY, ls=":", style="-", lw=0.7)
ax.text(1.75, 9.95, "RELATE", ha="center", va="center", fontsize=6.2, color=GREY, rotation=42)

# skill card (inset) for "plot"
cx0, cy0, cw, ch = 7.75, 11.25, 3.05, 2.65
box(cx0 + cw / 2, cy0 + ch / 2, cw, ch, fc="white", lw=0.7, r=0.08, z=2)
arrow((7.6, 10.6), (7.95, cy0), A=P["plot"], color=INK, ls=(0, (1.5, 1.5)), style="-", lw=0.6)
tx = cx0 + 0.12
ax.text(tx, cy0 + ch - 0.27, r"skill $\mathit{plot}$:  $\langle f, \theta, m, h\rangle$", fontsize=7.4, va="center", fontweight="bold")
lines = [
    (r"$f$  executable plot(), v2.1", INK),
    (r"$\theta$  configuration", INK),
    (r"$m$  $n = 42,\ \hat p = 0.91,\ \hat c = 1.8$", INK),
    (r"$\sigma = 0.04$  (not in the cost)", GREY),
    (r"$h$  outcomes 1 1 0 1 1", INK),
]
for k, (t, col) in enumerate(lines):
    ax.text(tx, cy0 + ch - 0.62 - k * 0.31, t, fontsize=6.9, va="center", color=col)
bx = np.linspace(0.55, 1.0, 120)
a_, b_ = 38.2, 3.8
dens = bx ** (a_ - 1) * (1 - bx) ** (b_ - 1); dens /= dens.max()
ox, oy, sw, sh = cx0 + 1.7, cy0 + 0.12, 1.15, 0.36
ax.plot(ox + (bx - 0.55) / 0.45 * sw, oy + dens * sh, color=INK, lw=0.7, zorder=4)
ax.plot([ox, ox + sw], [oy, oy], color=INK, lw=0.4, zorder=4)
ax.text(ox - 0.08, oy + 0.12, r"posterior of $\hat p$", ha="right", va="center", fontsize=6.6)

# ================================================================ panel (b)
title(11.15, 14.15, "b", "Solving one task (closed loop)")
BX, BW = 13.75, 5.0
b1 = box(BX, 13.2, BW, 0.62, r"Task: initial state $x_0$, goal $g$")
b2 = box(BX, 12.05, BW, 0.92, "Induce the candidate set $S_t$ by goal\n" r"regression over PREREQ edges with $w \geq w_{\min}$", fs=7.3)
b3 = box(BX, 10.75, BW, 0.92, "Plan: uniform-cost search over $S_t$ with\n" r"cost $c_i/\hat p_i$; pruned transitions skipped", fs=7.3)
b4 = box(BX, 9.55, BW, 0.62, r"Execute the first skill $s$; observe $y$ and $c$")
dia = Polygon([[BX + 0.85, 8.95], [BX + 2.6, 8.3], [BX + 0.85, 7.65], [BX - 0.9, 8.3]], closed=True, fc="white", ec=INK, lw=0.8, zorder=2)
ax.add_patch(dia)
ax.text(BX + 0.85, 8.3, "goal reached or\nbudget spent?", ha="center", va="center", fontsize=7.2, zorder=3)
b6 = box(BX + 0.85, 6.95, 3.3, 0.62, "End of episode: update (c)")
arrow((BX, 12.89), (BX, 12.51)); arrow((BX, 11.59), (BX, 11.21)); arrow((BX, 10.29), (BX, 9.86))
arrow((BX + 0.85, 9.24), (BX + 0.85, 8.95)); arrow((BX + 0.85, 7.65), (BX + 0.85, 7.26))
ax.text(BX + 0.97, 7.45, "yes", fontsize=7, va="center")
# replan loop
ax.plot([BX + 2.6, 16.55, 16.55], [8.3, 8.3, 12.05], color=INK, lw=0.8, zorder=1)
arrow((16.55, 12.05), (BX + BW / 2, 12.05))
ax.text(16.45, 8.43, "no", fontsize=7, ha="right")
ax.text(16.62, 10.2, "replan from the new state", rotation=90, fontsize=7, va="center", ha="left")
hf = box(12.0, 6.95, 1.75, 0.62, "human\nfeedback", ec=GREY, ls="--", color=GREY, fs=6.9)
arrow(center(hf), center(b6), A=hf, B=b6, color=GREY, ls="--")

# ================================================================ panel (c)
title(0.15, 5.45, "c", "Updating the graph after the episode")
Y, BH = 3.75, 1.25
xs = [1.35, 4.15, 6.95, 9.75, 12.55, 15.4]
bw = 2.3
c1 = box(xs[0], Y, bw, BH, "Proposed\n" r"$u$ then $v$ succeed" "\nconsecutively")
c2 = box(xs[1], Y, bw, BH, "Validated\nschema check\n" r"$\mathrm{Eff}_u \cap \mathrm{Pre}_v \neq \emptyset$")
c3 = box(xs[2], Y, bw, BH, "Active\n" r"$w_{uv} = W_0 = 0.5$")
c4 = box(xs[3], Y, bw, BH, "Weighted\n" r"$w_{uv} \leftarrow (1-\beta)\,w_{uv}$" "\n" r"$+\ \beta\,y_v$")
c5 = box(xs[4], Y, bw, BH, "Pruned\n" r"$w_{uv} < w_{\min}$" "\nexcluded from (b)", fc="0.93")
c6 = box(xs[5], Y, bw, BH, "Deleted after\nprolonged decay", ec=GREY, ls="--", color=GREY)
for a, b in zip([c1, c2, c3, c4], [c2, c3, c4, c5]):
    arrow(center(a), center(b), A=a, B=b)
arrow(center(c5), center(c6), A=c5, B=c6, color=GREY, ls="--")
rej = box(xs[1], 1.75, 1.6, 0.52, "rejected")
arrow((xs[1], Y - BH / 2), (xs[1], 2.01))
ax.text(xs[1] + 0.1, 2.4, "check fails", fontsize=6.8, va="center", style="italic")
# self loop on Weighted
arrow((xs[3] - 0.5, Y + BH / 2), (xs[3] + 0.5, Y + BH / 2), rad=-1.1, ms=6)
ax.text(xs[3], Y + BH / 2 + 0.62, r"each traversal with $y_u = 1$", ha="center", fontsize=6.8, style="italic")
# node update
box(8.75, 1.55, 5.95, 0.95, "Node statistics, for every executed skill $s$:\n"
    r"$a_s \leftarrow \gamma a_s + y,\ \ b_s \leftarrow \gamma b_s + (1-y),\ \ \hat p_s = a_s/(a_s+b_s)$")

# legend
LX, LY = 12.0, 2.25
ax.plot([LX, LX + 0.7], [LY, LY], color=INK, lw=0.8); ax.annotate("", (LX + 0.75, LY), (LX + 0.6, LY), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
ax.text(LX + 0.9, LY, "PREREQ edge (weight)", va="center", fontsize=6.9)
ax.add_patch(FancyBboxPatch((LX, LY - 0.62), 0.7, 0.3, boxstyle="round,pad=0,rounding_size=0.06", fc=SHADE, ec=INK, lw=0.6))
ax.text(LX + 0.9, LY - 0.47, r"skill in the induced subgraph $S_t$", va="center", fontsize=6.9)
ax.add_patch(FancyBboxPatch((LX, LY - 1.12), 0.7, 0.3, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=GREY, ls="--", lw=0.6))
ax.text(LX + 0.9, LY - 0.97, "grey: in the framework, not evaluated", va="center", fontsize=6.9, color="0.35")

# separators between panels
ax.plot([10.95, 10.95], [6.0, 14.4], color="0.8", lw=0.5)
ax.plot([0.15, 16.85], [5.85, 5.85], color="0.8", lw=0.5)

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
print("ok")
