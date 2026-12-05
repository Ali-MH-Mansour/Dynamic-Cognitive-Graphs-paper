"""Algorithm 1 of the DCSG paper (DCSG-lite) rendered as a journal-style algorithm box."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "figures" / "algorithm-1")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9.5})

B = r"\mathbf"
def kw(w): return "$\\mathbf{" + w.replace(" ", "\\ ") + "}$"
G = r"\mathcal{G}"

# (number, indent, text, comment)
MAIN = [
    ("1", 0, rf"$x \leftarrow x_0$;  $\mathit{{prev}} \leftarrow$ none;  $\mathit{{trace}} \leftarrow ()$", ""),
    ("2", 0, rf"{kw('for')} $t = 0, \ldots, B-1$ {kw('do')}", ""),
    ("3", 1, rf"{kw('if')} $g \subseteq x$ {kw('then break')}", ""),
    ("4", 1, rf"$S \leftarrow$ INDUCE$(x, g, {G}, B-t)$", "candidate set"),
    ("5", 1, rf"$\kappa_i \leftarrow c_i \,/\, \max(p_{{\mathrm{{floor}}}},\ a_i/(a_i+b_i))$  for every skill $i$", "competence-weighted cost"),
    ("6", 1, rf"$P \leftarrow \{{(u,v) \in {G} : w_{{uv}} < w_{{\min}}\}}$", "pruned edges"),
    ("7", 1, rf"$\pi \leftarrow$ UCS$(x, g, S, \kappa, P, \mathit{{prev}}, B-t)$", "optimistic: assumes success"),
    ("8", 1, rf"{kw('if')} $\pi$ is empty {kw('then break')}", ""),
    ("9", 1, rf"$s \leftarrow$ first skill of $\pi$;  execute $s$;  observe $y \in \{{0, 1\}}$", ""),
    ("10", 1, rf"{kw('if')} $y = 1$ {kw('then')} $x \leftarrow x \cup \mathrm{{Eff}}_s$;  $\mathit{{prev}} \leftarrow s$", ""),
    ("11", 1, rf"append $(s, y)$ to $\mathit{{trace}}$", ""),
    ("12", 0, rf"{kw('for each')} $(s, y)$ in $\mathit{{trace}}$ {kw('do')}  $a_s \leftarrow \gamma a_s + y$;  $b_s \leftarrow \gamma b_s + (1-y)$", "node statistics"),
    ("13", 0, rf"{kw('for each')} consecutive pair $(u, y_u), (v, y_v)$ in $\mathit{{trace}}$ with $y_u = 1$ {kw('do')}", ""),
    ("14", 1, rf"{kw('if')} $y_v = 1$ {kw('and')} $(u,v) \notin {G}$ {kw('and')} $\mathrm{{Eff}}_u \cap \mathrm{{Pre}}_v \neq \emptyset$ {kw('then')}", ""),
    ("15", 2, rf"add $(u, v)$ to ${G}$ with $w_{{uv}} \leftarrow W_0$", "propose and validate"),
    ("16", 1, rf"{kw('if')} $(u,v) \in {G}$ {kw('then')} $w_{{uv}} \leftarrow (1-\beta)\, w_{{uv}} + \beta\, y_v$", "promote or decay"),
]
INDUCE = [
    ("1", 0, rf"$L \leftarrow \{{i : \mathrm{{Eff}}_i \cap (g \setminus x) \neq \emptyset\}}$;  $S \leftarrow L$", "skills that reach the goal"),
    ("2", 0, rf"{kw('repeat')} $k$ times", ""),
    ("3", 1, rf"$L_{{\mathrm{{next}}}} \leftarrow \emptyset$", ""),
    ("4", 1, rf"{kw('for each')} $v \in L$ with $N_v = \mathrm{{Pre}}_v \setminus x \neq \emptyset$ {kw('do')}", "unmet preconditions"),
    ("5", 2, rf"{kw('for each')} $u$ with $(u,v) \in {G}$, $u \notin S$, $w_{{uv}} \geq w_{{\min}}$ and $\mathrm{{Eff}}_u \cap N_v \neq \emptyset$ {kw('do')}", ""),
    ("6", 3, rf"$S \leftarrow S \cup \{{u\}}$;  $L_{{\mathrm{{next}}}} \leftarrow L_{{\mathrm{{next}}}} \cup \{{u\}}$", ""),
    ("7", 1, rf"{kw('if')} $L_{{\mathrm{{next}}}} = \emptyset$ {kw('then break')}", ""),
    ("8", 1, rf"$L \leftarrow L_{{\mathrm{{next}}}}$", ""),
    ("9", 0, rf"{kw('return')} $S$", ""),
]

LH = 0.205   # line height in inches
n_lines = 2 + 1 + 1 + len(MAIN) + 1.4 + 1 + len(INDUCE) + 0.8
H = n_lines * LH + 0.25
fig = plt.figure(figsize=(6.7, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.7); ax.set_ylim(H, 0); ax.axis("off")

y = 0.12
def rule(y, lw):
    ax.plot([0.05, 6.65], [y, y], color="black", lw=lw)
rule(y, 1.1); y += LH * 0.85
ax.text(0.08, y, r"$\mathbf{Algorithm\ 1}$  DCSG-lite: one episode and the update of the graph", va="center")
y += LH * 0.75; rule(y, 0.6); y += LH * 0.9
ax.text(0.08, y, rf"$\mathbf{{Input}}$:  skills $i = 1, \ldots, n$ with $\mathrm{{Pre}}_i$, $\mathrm{{Eff}}_i$, $c_i$;  observed graph ${G}$ with weights $w_{{uv}}$;  node statistics $(a_i, b_i)$;", va="center")
y += LH
ax.text(0.62, y, r"initial state $x_0$;  goal $g$;  step budget $B$", va="center")
y += LH
ax.text(0.08, y, rf"$\mathbf{{Parameters}}$:  $w_{{\min}} = 0.3$,  $\beta = 0.2$,  $\gamma = 0.97$,  $W_0 = 0.5$,  $p_{{\mathrm{{floor}}}} = 0.05$", va="center")
y += LH * 1.15

X0, IND, XC = 0.42, 0.26, 4.55
def block(lines, y):
    for num, ind, txt, com in lines:
        ax.text(0.30, y, num, ha="right", va="center", fontsize=8.5)
        ax.text(X0 + ind * IND, y, txt, va="center")
        if com:
            ax.text(XC, y, r"$\triangleright$ " + com, va="center", style="italic", color="0.3", fontsize=8.8)
        y += LH
    return y

y = block(MAIN, y)
y += LH * 0.4
ax.text(0.08, y, rf"{kw('procedure')} INDUCE$(x, g, {G}, k)$", va="center")
ax.text(XC, y, r"$\triangleright$ goal regression", va="center", style="italic", color="0.3", fontsize=8.8)
y += LH
y = block(INDUCE, y)
y += LH * 0.1; rule(y, 1.1)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
print("height in", round(H, 2))
