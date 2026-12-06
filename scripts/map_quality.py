"""Map quality over time, measured from the saved frames (--print_images 1).

The right panel of each frame (vis_type 1, env/habitat/utils/visualizations.py
get_colored_map) colours explored ground-truth obstacles:
  dark green  #33a02c : real obstacle that the agent's map has   (true positive)
  gray        #999999 : real obstacle missing from the agent's map (missed)
  light green #b2df8a : obstacle in the map that is not real     (false positive)
Wall recall     = dark green / (dark green + gray)
False obstacles = light green pixels, as a share of all obstacle pixels in the map

Usage: python scripts/map_quality.py --out <dir> --runs name=exp_dir ... [--every 25]
Writes <dir>/map_quality.csv and charts wall_recall_ep<e>.png.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Where runs live: local Docker runs use runs/dump; on Nibi set
# ANS_DUMP=~/scratch/ans_runs/dump. A run is either one folder <exp> (all 14
# scenes in one job, Nibi) or three batches <exp>_a, <exp>_b1, <exp>_b2 (laptop).
DUMP = os.path.expanduser(os.environ.get("ANS_DUMP", os.path.join(ROOT, "runs/dump")))
def run_dirs(exp):
    if os.path.isdir(os.path.join(DUMP, exp)):
        return [os.path.join(DUMP, exp)]
    return [os.path.join(DUMP, "%s_%s" % (exp, b)) for b in ["a", "b1", "b2"]]
TP, MISS, FP = (0x33, 0xa0, 0x2c), (153, 153, 153), (0xb2, 0xdf, 0x8a)
INK, GRID = "#2b2b2b", "#e3e3e3"
# Fixed categorical order (validated default palette).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#8b5cf6", "#6b7280"]


def count(path):
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    w = im.shape[1]
    im = im[:, w // 2:]  # right panel = map
    near = lambda c: (np.abs(im - np.array(c)).sum(-1) <= 12).sum()
    return near(TP), near(MISS), near(FP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="label=exp_name (folder in $ANS_DUMP, default runs/dump)")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--episodes", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [r.split("=", 1) for r in a.runs]
    steps = list(range(0, 1000, a.every)) + [999]
    res = {}
    with open(os.path.join(a.out, "map_quality.csv"), "w") as f:
        f.write("run,episode,step,tp_px,missed_px,fp_px,wall_recall,fp_share\n")
        for label, exp in runs:
            for e in range(a.episodes):
                rec = []
                for s in steps:
                    p = os.path.join(DUMP, exp, "episodes", "1",
                                     str(e + 1), "0-%d-Vis-%d.png" % (e + 1, s))
                    if not os.path.exists(p):
                        continue
                    tp, miss, fp = count(p)
                    wr = tp / max(tp + miss, 1)
                    fs = fp / max(tp + fp, 1)
                    rec.append((s, wr, fs))
                    f.write("%s,%d,%d,%d,%d,%d,%.4f,%.4f\n" % (
                        label, e, s, tp, miss, fp, wr, fs))
                res[(label, e)] = np.array(rec)

    print("| Run | Episode | Wall recall (mean over episode) | "
          "Wall recall (step 999) | False-obstacle share (step 999) |")
    print("|---|---|---|---|---|")
    for label, _ in runs:
        for e in range(a.episodes):
            r = res.get((label, e))
            if r is None or len(r) == 0:
                continue
            print("| %s | %d | %.3f | %.3f | %.3f |" % (
                label, e, r[:, 1].mean(), r[-1, 1], r[-1, 2]))

    for e in range(a.episodes):
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        for i, (label, _) in enumerate(runs):
            r = res.get((label, e))
            if r is None or len(r) == 0:
                continue
            ax.plot(r[:, 0], r[:, 1], color=COLORS[i % len(COLORS)],
                    linewidth=2, label=label)
        ax.set_xlabel("Step", color=INK, fontsize=9)
        ax.set_ylabel("Wall recall", color=INK, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title("Share of real obstacles kept in the map, Elmira "
                     "episode %d" % e, color=INK, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, ncol=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK, labelsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "wall_recall_ep%d.png" % e), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
