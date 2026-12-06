"""Per-scene means of the existing 994-episode run (14 processes = 14 scenes,
sorted, 71 episodes each), plus that run's episode 0 of each scene, which is
the same episode the local 14-episode run evaluates."""
import os, re, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = os.path.join(ROOT, "results/dyn_objects", sys.argv[1] if len(sys.argv) > 1 else "dyn_render_known_n1")
names = sorted(f.split(".")[0] for f in os.listdir(os.path.join(ROOT, "data/datasets/pointnav/gibson/v1/val_mt/content")))
per = np.array([[float(x) for x in l.split()] for l in open(os.path.join(ref, "dyn_perception.txt")) if not l.startswith("#")])
col = np.array([[float(x) for x in l.split()] for l in open(os.path.join(ref, "dyn_collisions.txt")) if not l.startswith("#")])
ratio = [np.array(b.split(), float)[-1] for b in re.findall(r"\[([^\]]*)\]", open(os.path.join(ref, "explored_ratio.txt")).read())]
ratio = np.array(ratio)
print("| Scene | Ratio (mean 71) | Ratio (ep 0) | Events (mean 71) | Ghost last (mean 71) | Ghost last (ep 0) |\n|---|---|---|---|---|---|")
for p, n in enumerate(names):
    m = per[:, 0] == p
    e0 = m & (per[:, 1] == 0)
    print("| %s | %.3f | %.3f | %.2f | %.3f | %.3f |" % (n, ratio[m].mean(), ratio[e0][0], col[col[:, 0] == p, 2].mean(), per[m, 7].mean(), per[e0, 7][0]))
print("\nall: ratio %.3f, ep0-only ratio %.3f, ghost last ep0-only %.3f" % (ratio.mean(), ratio[per[:, 1] == 0].mean(), per[per[:, 1] == 0, 7].mean()))
