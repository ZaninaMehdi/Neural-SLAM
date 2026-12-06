"""Toy simulations of one map cell under each update rule (for EXPLAINER.md).

python scripts/explainer_plots.py  ->  docs/ghost_decay/explainer/*.png
"""
import math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "docs/ghost_decay/explainer"
os.makedirs(OUT, exist_ok=True)
logit = lambda p: math.log(p / (1 - p))
sig = lambda l: 1 / (1 + math.exp(-l))
EPS = 0.05


def logodds(zs, L, w, seen):
    l, out = 0.0, []
    for z, s in zip(zs, seen):
        if s:
            e = logit(min(max(z, EPS), 1 - EPS))
            if e < 0:
                e *= w
            l = max(-L, min(L, l + e))
        out.append(sig(l))
    return out


def maxrule(zs, seen, lam=1.0):
    m, out = 0.0, []
    for z, s in zip(zs, seen):
        m = max(lam * m, z if s else 0.0)
        out.append(m)
    return out


T = 40
C = {"max (original)": "#555555", "λ decay 0.9": "#e08a2c",
     "log-odds L=2, w=1": "#3b78c2", "log-odds L=2, w=0.3 (final)": "#2e9e4f"}

# Ghost cell: box seen for 10 steps (z=0.9), then the cell is empty (z=0.05)
zs = [0.9] * 10 + [0.05] * (T - 10)
seen = [True] * T
# Wall cell: seen as wall 10 steps, out of view 20 steps, then 1 noisy
# "free" reading (z=0.1), then wall again
zw = [0.9] * 10 + [0.0] * 20 + [0.1] + [0.9] * (T - 31)
seenw = [True] * 10 + [False] * 20 + [True] * (T - 30)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for a, (z, s, title) in zip(ax, [(zs, seen, "Ghost cell: box there for steps 0–9, then gone"),
                                 (zw, seenw, "Wall cell: out of view 10–29, one noisy 'free' at 30")]):
    curves = {"max (original)": maxrule(z, s),
              "λ decay 0.9": maxrule(z, s, 0.9),
              "log-odds L=2, w=1": logodds(z, 2, 1.0, s),
              "log-odds L=2, w=0.3 (final)": logodds(z, 2, 0.3, s)}
    for k, v in curves.items():
        a.plot(range(T), v, color=C[k], lw=2, label=k)
    a.axhline(0.5, color="#999", lw=1, ls="--")
    a.text(T - 1, 0.52, "obstacle if > 0.5", ha="right", fontsize=8, color="#666")
    a.set_title(title, fontsize=10)
    a.set_xlabel("step")
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("map value p (obstacle probability)")
ax[1].legend(fontsize=8, loc="lower left", frameon=False)
plt.tight_layout()
plt.savefig(f"{OUT}/cell_sim.png", dpi=150)

# Print the worked-example numbers used in the text
print("logit(0.9)=%.3f logit(0.95)=%.3f logit(0.05)=%.3f" % (logit(.9), logit(.95), logit(.05)))
l = 2.0
for k in range(1, 5):
    l = max(-2, l + 0.3 * logit(0.05))
    print("w=0.3 free view %d: l=%.3f p=%.3f" % (k, l, sig(l)))
print("w=1 one free view: l=%.3f p=%.3f" % (max(-2, 2 + logit(.05)), sig(max(-2, 2 + logit(.05)))))
for lam in (0.99, 0.9):
    print("lambda %.2f: wall 0.9 forgotten after %.1f steps" % (lam, math.log(0.5 / 0.9) / math.log(lam)))
