"""Compare several local 14-scene x N-episode runs (scripts/local_eval.ps1).
Usage: python scripts/summary_all.py --out <dir> label=exp [label=exp ...]
Prints a markdown table; writes summary_all.csv and one bar chart per measure."""
import argparse, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

def rows(p): return [list(map(float, l.split())) for l in open(p) if l.strip() and not l.startswith("#")]
def curves(p): return [np.array(b.split(), float) for b in re.findall(r"\[([^\]]*)\]", open(p).read())]

def load(exp):
    r = dict(ratio=[], events=[], csteps=[], ghost_mean=[], ghost_last=[], runs=[])
    has_runs = True
    for d in run_dirs(exp):
        per, col, rat = rows(d + "/dyn_perception.txt"), rows(d + "/dyn_collisions.txt"), curves(d + "/explored_ratio.txt")
        for k, (p, c) in enumerate(zip(per, col)):
            r["ratio"].append(rat[k][-1]); r["events"].append(c[2]); r["csteps"].append(c[3])
            r["ghost_mean"].append(p[6]); r["ghost_last"].append(p[7])
        f = d + "/dyn_contact_runs.txt"
        if os.path.exists(f): r["runs"] += [x[3] for x in rows(f)]
        else: has_runs = False
    n = len(r["ratio"])
    L = np.array(r["runs"]) if has_runs else None
    return dict(n=n, ratio=np.mean(r["ratio"]), events=np.mean(r["events"]), csteps=np.mean(r["csteps"]),
                ghost_mean=np.mean(r["ghost_mean"]), ghost_last=np.mean(r["ghost_last"]),
                long=(L > 20).sum() / n if L is not None else np.nan,
                longest=L.max() if L is not None and len(L) else np.nan,
                free=np.mean(np.array(r["events"]) == 0))

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("runs", nargs="+")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
runs = [x.split("=", 1) for x in a.runs]
D = {l: load(e) for l, e in runs}
keys = [("ratio", "Coverage (final explored ratio)"), ("events", "Contact events / episode"),
        ("csteps", "Contact steps / episode"), ("ghost_last", "Ghost area at step 1000 (m²)"),
        ("long", "Contacts > 20 steps / episode")]
with open(os.path.join(a.out, "summary_all.csv"), "w") as f:
    f.write("run,episodes,ratio,events,contact_steps,ghost_mean,ghost_last,long_contacts_per_ep,longest,collision_free_eps\n")
    for l, _ in runs:
        d = D[l]; f.write("%s,%d,%.4f,%.3f,%.2f,%.4f,%.4f,%.3f,%s,%.3f\n" % (l, d["n"], d["ratio"], d["events"], d["csteps"], d["ghost_mean"], d["ghost_last"], d["long"], d["longest"], d["free"]))
print("| Run | Episodes | Coverage | Contact events/ep | Contact steps/ep | Contacts >20 steps/ep | Longest contact | Ghost mean (m²) | Ghost last (m²) | Collision-free eps |")
print("|---|---|---|---|---|---|---|---|---|---|")
for l, _ in runs:
    d = D[l]
    print("| %s | %d | %.3f | %.2f | %.1f | %s | %s | %.3f | %.3f | %.0f %% |" % (l, d["n"], d["ratio"], d["events"], d["csteps"],
          "%.2f" % d["long"] if not np.isnan(d["long"]) else "n/a", "%d" % d["longest"] if not np.isnan(d["longest"]) else "n/a",
          d["ghost_mean"], d["ghost_last"], 100 * d["free"]))
labels = [l for l, _ in runs]
for k, title in keys:
    vals = [D[l][k] for l in labels]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(labels))
    ax.bar(x, [0 if np.isnan(v) else v for v in vals], 0.6, color=[COLORS[i % len(COLORS)] for i in range(len(labels))])
    for i, v in enumerate(vals):
        ax.text(i, 0 if np.isnan(v) else v, "n/a" if np.isnan(v) else ("%.3f" % v if v < 10 else "%.1f" % v),
                ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title + " (14 scenes x 3 episodes)", color=INK, fontsize=11, loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(colors=INK, labelsize=8)
    if k == "ratio": ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "all_%s.png" % k), dpi=150); plt.close(fig)
