"""Make a smaller val split with only some scenes (e.g. Elmira for Steps 3-5).

A split is data/datasets/pointnav/gibson/v1/<name>/ with <name>.json.gz
(empty episode list) and content/<Scene>.json.gz copied from val_mt.

Usage (from the repo root):
  python scripts/make_split.py val_mt_elmira Elmira
  python scripts/make_split.py val_mt_a Cantwell Denmark Eastville ...
"""
import gzip, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data/datasets/pointnav/gibson/v1")

name, scenes = sys.argv[1], sys.argv[2:]
assert scenes, __doc__
src = os.path.join(BASE, "val_mt", "content")
dst = os.path.join(BASE, name, "content")
os.makedirs(dst, exist_ok=True)
for s in scenes:
    shutil.copy(os.path.join(src, s + ".json.gz"), dst)
with gzip.open(os.path.join(BASE, name, name + ".json.gz"), "wt") as f:
    json.dump({"episodes": []}, f)
print("split %s: %s" % (name, ", ".join(sorted(os.listdir(dst)))))
