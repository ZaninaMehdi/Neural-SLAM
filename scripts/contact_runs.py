"""Contact-length breakdown from dyn_contact_runs.txt (local 14-scene runs).
Usage: python scripts/contact_runs.py <exp> [<exp> ...]   (reads $ANS_DUMP/<exp> or runs/dump/<exp>_{a,b1,b2})"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Where runs live: local Docker runs use runs/dump; on Nibi set
# ANS_DUMP=~/scratch/ans_runs/dump. A run is either one folder <exp> (all 14
# scenes in one job, Nibi) or three batches <exp>_a, <exp>_b1, <exp>_b2 (laptop).
DUMP = os.path.expanduser(os.environ.get("ANS_DUMP", os.path.join(ROOT, "runs/dump")))
def run_dirs(exp):
    if os.path.isdir(os.path.join(DUMP, exp)):
        return [os.path.join(DUMP, exp)]
    return [os.path.join(DUMP, "%s_%s" % (exp, b)) for b in ["a", "b1", "b2"]]
BINS = [(1, 2), (3, 20), (21, 100), (101, 10**6)]
for exp in sys.argv[1:]:
    R = []
    for d in run_dirs(exp):
        for l in open(os.path.join(d, "dyn_contact_runs.txt")):
            if l.strip() and not l.startswith("#"):
                R.append(list(map(int, l.split())))
    R = np.array(R).reshape(-1, 5); L = R[:, 3]
    print("%s: %d contacts, %d contact steps, visible at contact %.0f%%" % (exp, len(R), L.sum(), 100 * R[:, 4].mean()))
    for lo, hi in BINS:
        m = (L >= lo) & (L <= hi)
        print("  %s steps: %3d contacts, %5d steps (%.0f%% of contact time)" % (
            "%d-%d" % (lo, hi) if hi < 10**6 else ">%d" % (lo - 1), m.sum(), L[m].sum(), 100 * L[m].sum() / max(L.sum(), 1)))
    print("  longest:", sorted(L)[-6:])
