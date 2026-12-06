"""Summarize a local 14-episode run (scripts/local_eval.ps1) and compare it
with the existing 994-episode result.

Usage: python scripts/summarize_local.py <exp> [<exp2> ...] --out <dir>
Each <exp> reads runs/dump/<exp>_{a,b1,b2}. Writes <dir>/summary_<exp>.csv,
<dir>/per_scene_<exp>.csv and the figures, prints a markdown table.
"""
import argparse
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/datasets/pointnav/gibson/v1")
BATCHES = ["a", "b1", "b2"]
REF = os.path.join(ROOT, "results/dyn_objects/dyn_render_known_n1")
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#2b2b2b", "#e3e3e3"


def scenes(batch):
    return sorted(f.split(".")[0] for f in
                  os.listdir(os.path.join(DATA, "val_mt_" + batch, "content")))


def read_rows(path):
    return [l.split() for l in open(path) if l.strip() and not l.startswith("#")]


def read_curves(path):
    """explored_*.txt: numpy-printed arrays, one per episode."""
    txt = open(path).read()
    return [np.array([float(x) for x in b.split()])
            for b in re.findall(r"\[([^\]]*)\]", txt)]


def load(exp_dirs):
    rows = []
    for batch, d in exp_dirs:
        names = scenes(batch)
        col = {int(r[0]): r for r in read_rows(os.path.join(d, "dyn_collisions.txt"))}
        per = {int(r[0]): r for r in read_rows(os.path.join(d, "dyn_perception.txt"))}
        area = read_curves(os.path.join(d, "explored_area.txt"))
        ratio = read_curves(os.path.join(d, "explored_ratio.txt"))
        for p, name in enumerate(names):
            c, q = col[p], per[p]
            rows.append(dict(
                scene=name, area=area[p][-1], ratio=ratio[p][-1],
                ratio_curve=ratio[p],
                events=int(c[2]), contact_steps=int(c[3]),
                obj_cells=int(q[2]), det_cells=int(q[3]),
                in_view=int(q[4]), detected=int(q[5]),
                ghost_mean=float(q[6]), ghost_last=float(q[7]),
                min_dist=float(q[8])))
    return rows


def summary(rows):
    s = lambda k: np.mean([r[k] for r in rows])
    cells = sum(r["obj_cells"] for r in rows)
    view = sum(r["in_view"] for r in rows)
    return {
        "episodes": len(rows),
        "final area (m2)": s("area"),
        "final ratio": s("ratio"),
        "contact events/eps": s("events"),
        "contact steps/eps": s("contact_steps"),
        "collision-free eps": np.mean([r["events"] == 0 for r in rows]),
        "object cell recall": sum(r["det_cells"] for r in rows) / max(cells, 1),
        "frame detection rate": sum(r["detected"] for r in rows) / max(view, 1),
        "ghost mean (m2)": s("ghost_mean"),
        "ghost last (m2)": s("ghost_last"),
    }


def reference():
    """The same metrics from the existing 994-episode run (its slurm.out)."""
    txt = open(os.path.join(REF, "slurm.out")).read()
    tail = txt[txt.rfind("Final Exp Area"):]
    nums = lambda key: [float(x) for x in re.search(
        key + r":\s*\n([\d.,\s]+)", tail).group(1).replace(",", " ").split()]
    g = lambda key: float(re.search(re.escape(key) + r":\s*([\d.]+)", tail).group(1))
    ratio = nums("Final Exp Ratio")
    return {
        "episodes": 994, "final area (m2)": nums("Final Exp Area")[-1],
        "final ratio": ratio[-1],
        "contact events/eps": g("contact events/eps"),
        "contact steps/eps": g("contact steps/eps"),
        "collision-free eps": g("collision-free eps") / 100,
        "object cell recall": g("object cell recall"),
        "frame detection rate": g("frame detection rate"),
        "ghost mean (m2)": g("ghost area/eps (mean over steps)"),
        "ghost last (m2)": g("ghost area/eps (last step)"),
    }, np.array(ratio)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ref, ref_curve = reference()

    for exp in a.exps:
        rows = load([(b, os.path.join(ROOT, "runs/dump", exp + "_" + b))
                     for b in BATCHES])
        summ = summary(rows)
        keys = list(summ)
        with open(os.path.join(a.out, "summary_%s.csv" % exp), "w") as f:
            f.write("metric,%s,existing_994\n" % exp)
            for k in keys:
                f.write("%s,%.4f,%.4f\n" % (k, summ[k], ref[k]))
        with open(os.path.join(a.out, "per_scene_%s.csv" % exp), "w") as f:
            cols = ["scene", "area", "ratio", "events", "contact_steps",
                    "in_view", "detected", "ghost_mean", "ghost_last", "min_dist"]
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(str(round(r[c], 4)) if c != "scene" else r[c]
                                 for c in cols) + "\n")

        print("\n| Metric | %s (14 eps) | Existing (994 eps) |\n|---|---|---|" % exp)
        for k in keys:
            fmt = "%d" if k == "episodes" else "%.3f"
            print("| %s | %s | %s |" % (k, fmt % summ[k], fmt % ref[k]))
        print("\n| Scene | Final ratio | Contact events | Steps in view | "
              "Ghost mean (m2) | Ghost last (m2) |\n|---|---|---|---|---|---|")
        for r in rows:
            print("| %s | %.3f | %d | %d | %.3f | %.3f |" % (
                r["scene"], r["ratio"], r["events"], r["in_view"],
                r["ghost_mean"], r["ghost_last"]))

        # Figure 1: ghost area at the last step, per scene (single series).
        order = sorted(rows, key=lambda r: -r["ghost_last"])
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(len(order))
        ax.bar(x, [r["ghost_last"] for r in order], width=0.6, color=BLUE)
        ax.set_xticks(x)
        ax.set_xticklabels([r["scene"] for r in order], rotation=40,
                           ha="right", fontsize=9)
        ax.set_ylabel("Ghost area at step 1000 (m²)", color=INK, fontsize=9)
        ax.set_title("Ghost area left in the map per scene (%s)" % exp,
                     color=INK, fontsize=11, loc="left")
        style(ax)
        for xi, r in zip(x, order):
            if r["ghost_last"] >= 1:
                ax.text(xi, r["ghost_last"] + 0.05, "%.2f" % r["ghost_last"],
                        ha="center", fontsize=8, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "ghost_per_scene_%s.png" % exp), dpi=150)
        plt.close(fig)

        # Figure 2: mean explored ratio over time, this run vs existing 994.
        curve = np.mean([r["ratio_curve"] for r in rows], axis=0)
        steps = np.arange(1, len(curve) + 1) * 25
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.plot(steps, ref_curve, color=ORANGE, linewidth=2,
                label="Existing run (994 eps)")
        ax.plot(steps, curve, color=BLUE, linewidth=2,
                label="%s (14 eps)" % exp)
        ax.set_xlabel("Step", color=INK, fontsize=9)
        ax.set_ylabel("Explored ratio", color=INK, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title("Explored ratio over the episode", color=INK,
                     fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        ax.text(steps[-1], curve[-1] + 0.03, "%.3f" % curve[-1], ha="right",
                fontsize=8, color=INK)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "explored_ratio_%s.png" % exp), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
