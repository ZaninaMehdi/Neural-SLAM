"""Step 3: compare the Elmira lambda sweep (scripts/elmira_lambda_sweep.ps1).

Usage: python scripts/summarize_lambda.py --out docs/ghost_decay/step3 \
           [--lambdas 1.0 0.99 0.98 0.95 0.90] [--steps 200 380 700 999]
Reads runs/dump/elmira_lam<l>/. Prints markdown tables; writes CSV,
charts and side-by-side map images (same step, every lambda).
"""
import argparse
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Where runs live: local Docker runs use runs/dump; on Nibi set
# ANS_DUMP=~/scratch/ans_runs/dump. A run is either one folder <exp> (all 14
# scenes in one job, Nibi) or three batches <exp>_a, <exp>_b1, <exp>_b2 (laptop).
DUMP = os.path.expanduser(os.environ.get("ANS_DUMP", os.path.join(ROOT, "runs/dump")))
def run_dirs(exp):
    if os.path.isdir(os.path.join(DUMP, exp)):
        return [os.path.join(DUMP, exp)]
    return [os.path.join(DUMP, "%s_%s" % (exp, b)) for b in ["a", "b1", "b2"]]
INK, GRID = "#2b2b2b", "#e3e3e3"
# Fixed categorical order (validated default palette), one per episode.
EP_COLORS = ["#257de0", "#f47230"]
# Sequential blue ramp, light -> dark = lambda small -> 1.0.
SEQ = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]


def exp_dir(l):
    """A lambda value ('0.99') or 'label=exp_name' for any other run."""
    if "=" in l:
        return os.path.join(DUMP, l.split("=", 1)[1])
    return os.path.join(DUMP, "elmira_lam" + l.replace(".", ""))


def name(l):
    return l.split("=", 1)[0]


def rows(path):
    return [list(map(float, l.split())) for l in open(path)
            if l.strip() and not l.startswith("#")]


def curves(path):
    return [np.array(b.split(), float) for b in
            re.findall(r"\[([^\]]*)\]", open(path).read())]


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
    ap.add_argument("--out", required=True)
    ap.add_argument("--lambdas", nargs="+",
                    default=["1.0", "0.99", "0.98", "0.95", "0.90"])
    ap.add_argument("--prefix", default="")
    ap.add_argument("--steps", nargs="+", type=int,
                    default=[200, 380, 700, 999])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lams = [l for l in a.lambdas if os.path.exists(
        os.path.join(exp_dir(l), "dyn_perception.txt"))]

    data = {}
    for l in lams:
        d = exp_dir(l)
        per = rows(os.path.join(d, "dyn_perception.txt"))
        col = rows(os.path.join(d, "dyn_collisions.txt"))
        area = curves(os.path.join(d, "explored_area.txt"))
        ratio = curves(os.path.join(d, "explored_ratio.txt"))
        data[l] = [dict(ep=int(p[1]), in_view=p[4], detected=p[5],
                        obj_cells=p[2], det_cells=p[3],
                        ghost_mean=p[6], ghost_last=p[7], min_dist=p[8],
                        events=c[2], contact_steps=c[3],
                        area=area[i][-1], ratio=ratio[i][-1],
                        ratio_curve=ratio[i])
                   for i, (p, c) in enumerate(zip(per, col))]

    # Tables.
    with open(os.path.join(a.out, a.prefix + "lambda_results.csv"), "w") as f:
        f.write("lambda,episode,ratio,area,events,contact_steps,in_view,"
                "detected,ghost_mean,ghost_last\n")
        for l in lams:
            for r in data[l]:
                f.write("%s,%d,%.4f,%.3f,%d,%d,%d,%d,%.4f,%.4f\n" % (
                    l, r["ep"], r["ratio"], r["area"], r["events"],
                    r["contact_steps"], r["in_view"], r["detected"],
                    r["ghost_mean"], r["ghost_last"]))
    print("| λ | Episode | Final ratio | Area (m²) | Contact events | "
          "Contact steps | Ghost mean (m²) | Ghost last (m²) |")
    print("|---|---|---|---|---|---|---|---|")
    for l in lams:
        for r in data[l]:
            print("| %s | %d | %.3f | %.2f | %d | %d | %.3f | %.3f |" % (
                name(l), r["ep"], r["ratio"], r["area"], r["events"],
                r["contact_steps"], r["ghost_mean"], r["ghost_last"]))
    print("\n| λ | Mean ratio | Mean contact events | Mean ghost mean (m²) | "
          "Mean ghost last (m²) | Ghost last vs λ=1 |")
    print("|---|---|---|---|---|---|")
    base = np.mean([r["ghost_last"] for r in data[lams[0]]])
    for l in lams:
        g = np.mean([r["ghost_last"] for r in data[l]])
        print("| %s | %.3f | %.1f | %.3f | %.3f | %s |" % (
            name(l), np.mean([r["ratio"] for r in data[l]]),
            np.mean([r["events"] for r in data[l]]),
            np.mean([r["ghost_mean"] for r in data[l]]), g,
            "%+.0f %%" % (100 * (g / base - 1)) if base > 0 else "n/a"))

    # Charts: one measure per chart (no dual axis), one line per episode.
    numeric = all("=" not in l for l in lams)
    x = [float(l) for l in lams] if numeric else list(range(len(lams)))
    for key, label, fname in [
            ("ghost_last", "Ghost area at step 1000 (m²)", "lambda_ghost.png"),
            ("ratio", "Final explored ratio", "lambda_ratio.png"),
            ("events", "Contact events", "lambda_contacts.png")]:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        neps = max(len(data[l]) for l in lams)
        for e in range(neps):
            y = [data[l][e][key] for l in lams]
            ax.plot(x, y, color=EP_COLORS[e], linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white",
                    markeredgewidth=2, label="Episode %d" % e)
        ax.set_xlabel("λ (1.0 = original max update)", color=INK, fontsize=9)
        ax.set_ylabel(label, color=INK, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([name(l) for l in lams], fontsize=8)
        if numeric:
            ax.invert_xaxis()
        if key == "ratio":
            ax.set_ylim(0, 1.05)
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(label + " vs λ (Elmira)", color=INK, fontsize=11,
                     loc="left")
        ax.legend(frameon=False, fontsize=9)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, a.prefix + fname), dpi=150)
        plt.close(fig)

    # Explored ratio over time, episode 0, one line per lambda.
    for e in range(max(len(data[l]) for l in lams)):
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        for i, l in enumerate(lams):
            c = data[l][e]["ratio_curve"]
            ax.plot(np.arange(1, len(c) + 1) * 25, c,
                    color=SEQ[::-1][i % len(SEQ)], linewidth=2,
                    label="λ = %s" % l)
        ax.set_xlabel("Step", color=INK, fontsize=9)
        ax.set_ylabel("Explored ratio", color=INK, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title("Explored ratio over time, Elmira episode %d" % e,
                     color=INK, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, a.prefix + "ratio_curve_ep%d.png" % e), dpi=150)
        plt.close(fig)

    # Side-by-side maps: same step, every lambda (right panel of the frame).
    for e in range(max(len(data[l]) for l in lams)):
        tiles = []
        for s in a.steps:
            row = []
            for l in lams:
                p = os.path.join(exp_dir(l), "episodes", "1", str(e + 1),
                                 "0-%d-Vis-%d.png" % (e + 1, s))
                if not os.path.exists(p):
                    row.append(None)
                    continue
                im = Image.open(p).convert("RGB")
                w, h = im.size
                row.append(im.crop((w // 2, 40, w - 10, h - 40)))
            tiles.append(row)
        cw, ch = next(t for r in tiles for t in r if t is not None).size
        head = 30
        g = Image.new("RGB", (60 + cw * len(lams), head + ch * len(a.steps)),
                      "white")
        d = ImageDraw.Draw(g)
        for j, l in enumerate(lams):
            # PIL's default font has no Greek letters, so spell it out.
            d.text((60 + j * cw + cw // 2 - 30, 8), ("lambda = %s" % l) if "=" not in l else name(l),
                   fill="black")
        for i, s in enumerate(a.steps):
            d.text((5, head + i * ch + ch // 2), "step %d" % s, fill="black")
            for j, t in enumerate(tiles[i]):
                if t is not None:
                    g.paste(t, (60 + j * cw, head + i * ch))
        g.save(os.path.join(a.out, a.prefix + "maps_ep%d.png" % e))


if __name__ == "__main__":
    main()
