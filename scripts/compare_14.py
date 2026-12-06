"""Per-scene comparison of two local 14-scene runs (scripts/local_eval.ps1).
Usage: python scripts/compare_14.py --out <dir> label=exp label=exp"""
import argparse, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/datasets/pointnav/gibson/v1")
COLORS, INK, GRID = ["#257de0", "#f47230"], "#2b2b2b", "#e3e3e3"

def rows(p): return [list(map(float, l.split())) for l in open(p) if l.strip() and not l.startswith("#")]
def curves(p): return [np.array(b.split(), float) for b in re.findall(r"\[([^\]]*)\]", open(p).read())]

def load(exp):
    out = []
    for b in ["a", "b1", "b2"]:
        d = os.path.join(ROOT, "runs/dump", "%s_%s" % (exp, b))
        sc = sorted(f.split(".")[0] for f in os.listdir(os.path.join(DATA, "val_mt_" + b, "content")))
        per, col = rows(d + "/dyn_perception.txt"), rows(d + "/dyn_collisions.txt")
        rat = curves(d + "/explored_ratio.txt")
        for k, (p, c) in enumerate(zip(per, col)):
            out.append(dict(scene=sc[int(p[0])], ratio=rat[k][-1], events=c[2], contact=c[3],
                            ghost_mean=p[6], ghost_last=p[7], det=p[5] / max(p[4], 1)))
    # Average episodes of the same scene.
    agg = {}
    for r in out:
        agg.setdefault(r["scene"], []).append(r)
    print("%s: %d episodes, %d scenes" % (exp, len(out), len(agg)))
    return [dict(scene=s, **{k: float(np.mean([r[k] for r in rs]))
                             for k in rs[0] if k != "scene"})
            for s, rs in sorted(agg.items())]

ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("runs", nargs=2)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
runs = [r.split("=", 1) for r in a.runs]
data = {l: load(e) for l, e in runs}
L = [l for l, _ in runs]
with open(os.path.join(a.out, "per_scene_14.csv"), "w") as f:
    f.write("scene," + ",".join("%s_%s" % (l, k) for l in L for k in ["ratio", "events", "ghost_mean", "ghost_last"]) + "\n")
    for i in range(len(data[L[0]])):
        f.write(data[L[0]][i]["scene"] + "," + ",".join("%.4f" % data[l][i][k] for l in L for k in ["ratio", "events", "ghost_mean", "ghost_last"]) + "\n")
print("| Scene | " + " | ".join("%s ratio | %s ghost last" % (l, l) for l in L) + " |")
print("|---" * (1 + 2 * len(L)) + "|")
for i in range(len(data[L[0]])):
    print("| %s | " % data[L[0]][i]["scene"] + " | ".join("%.3f | %.3f" % (data[l][i]["ratio"], data[l][i]["ghost_last"]) for l in L) + " |")
print("\n| Run | Mean ratio | Contact events/ep | Contact steps/ep | Ghost mean (m²) | Ghost last (m²) | Detection rate |")
print("|---|---|---|---|---|---|---|")
for l in L:
    d = data[l]; m = lambda k: np.mean([r[k] for r in d])
    print("| %s | %.3f | %.2f | %.1f | %.3f | %.3f | %.3f |" % (l, m("ratio"), m("events"), m("contact"), m("ghost_mean"), m("ghost_last"), m("det")))
sc = [r["scene"] for r in data[L[0]]]; x = np.arange(len(sc)); w = 0.38
for key, lab in [("ratio", "Final explored ratio"), ("ghost_last", "Ghost area at step 1000 (m²)"), ("events", "Contact events")]:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for j, l in enumerate(L):
        ax.bar(x + (j - 0.5) * w, [r[key] for r in data[l]], w - 0.03, color=COLORS[j], label=l)
    ax.set_xticks(x); ax.set_xticklabels(sc, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(lab, color=INK, fontsize=9); ax.set_title(lab + " per scene", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "scenes14_%s.png" % key), dpi=150); plt.close(fig)
