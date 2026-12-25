"""Figures 1 and 2 of the article. Writes two PDF files in figures/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hyperbolic import eigenfunctions, energies

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42})
STYLE = [("#1a1a1a", "-"), ("#1f6fb4", "--"), ("#b4432c", "-.")]

# Figure 1: (a) the two lowest eigenvalues for |m| = 0, 1, 2; (b) the first eigenfunctions with m = 0
fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.4), layout="constrained")
tk = np.linspace(.02, 1, 40)
for m, (color, line) in enumerate(STYLE):
    values = np.array([energies(t, m, count=2) for t in tk])
    a.plot(tk, values[:, 0], color=color, ls=line, label=r"$|m|=%d$" % m)
    a.plot(tk, values[:, 1], color=color, ls=line)
a.set(xlim=(0, 1), ylim=(0, 6.5), xlabel=r"$\theta\kappa$", ylabel=r"$E/\theta$", xticks=[0, .5, 1])
a.legend(loc="upper left")
_, r, f = eigenfunctions(1.0, 0)
b.axhline(0, color="0.6", lw=.6)
for n, (color, line) in enumerate(STYLE):
    b.plot(r, f[:, n] / f[0, n], color=color, ls=line, label=r"$n=%d$" % n)
b.set(xlim=(0, 5), ylim=(-.8, 1.08), xlabel=r"$r/\sqrt{\theta}$", ylabel=r"$f_n(r)$, maximum 1",
      yticks=[-.5, 0, .5, 1])
b.legend(loc="upper right")
for ax, letter in ((a, "a"), (b, "b")):
    ax.set_title(letter, loc="left", fontweight="bold", x=-.17)
fig.savefig(os.path.join(OUT, "hyperbolic.pdf"))

# Figure 2: eigenvalues of the half-sum in dimension 2+1 (Theorem 9.1)
fig, ax = plt.subplots(figsize=(5.6, 3.4), layout="constrained")
g = np.linspace(0, 1.5, 200)
shift = {(2, 2): 0, (2, 0): .06, (1, 1): -.05, (2, -2): .11, (1, -1): .02, (0, 0): -.05}     # labels only
for N, (color, line) in enumerate(STYLE):
    for m in range(-N, N + 1, 2):
        e = (np.sqrt(1 + g * g) * (N + 1) + g * m) / 2
        ax.plot(g, e, color=color, ls=line, label="$N=%d$" % N if m == N else None)
        ax.annotate("$N=%d,\\ m=%d$" % (N, m), (1.5, e[-1] + shift[N, m]), xytext=(5, 0), color=color,
                    textcoords="offset points", va="center", fontsize=7.5, annotation_clip=False)
ax.set(xlim=(0, 1.5), ylim=(0, 4.4), xlabel=r"$\gamma=\theta kB/4$", ylabel=r"$E/\theta$", xticks=[0, .5, 1, 1.5],
       yticks=range(5))
ax.legend(loc="upper left")
fig.savefig(os.path.join(OUT, "levels-fibre.pdf"))
print("figures written in figures/")
