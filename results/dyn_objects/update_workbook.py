"""Collects the dynamic-object evaluation runs into results/dyn_objects/ and
rebuilds dyn_objects_results.xlsx (sheets Collisions, Exploration, Perception).

  ~/envs/xlsx/bin/python results/dyn_objects/update_workbook.py

Phantom (-matrixManipulation) values are taken from the existing workbook
(runs of 2026-11-21, jobs 28343207-28343210, before the perception metrics
existed). Rendered and both-flags runs are read from their train.log in
~/scratch/ans_runs/models/<exp>/ and copied here with their per-episode
files. The per-step trajectory logs (dump/<exp>/dyn_traj, ~35 MB per run)
stay on scratch.
Blue = values from train.log or the paper; black = formulas.
"""
import os
import re
import shutil
import sys

import glob

import numpy as np
import openpyxl
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(HERE, "dyn_objects_results.xlsx")
RUNS = os.path.expanduser("~/scratch/ans_runs")
JOBS = {  # exp name -> Slurm job id (logs/full_runs_2026-11-26.txt)
    "dyn_render_known_n1": 28810032, "dyn_render_known_n3": 28810033,
    "dyn_render_random_n1": 28810034, "dyn_render_random_n3": 28814347,
    "dyn_both_known_n1": 28810056, "dyn_both_known_n3": 28814348,
    "dyn_both_random_n1": 28810060, "dyn_both_random_n3": 28814349,
}
# Ghost-decay branch runs (logs/ghost_decay_full_2026-12-06.txt): rendered,
# known routes, --dyn_block 1, one fix each; Slurm log in the repo root.
GHOST_JOBS = {
    ("lam099", 1): 29641567, ("lam099", 3): 29641569,
    ("lo_L2_w03", 1): 29641571, ("lo_L2_w03", 3): 29641572,
    ("colttl30", 1): 29641573, ("colttl30", 3): 29641574,
    ("final", 1): 29641575, ("final", 3): 29641576,
}
GHOST_FIX = [("lam099", "λ decay 0.99"), ("lo_L2_w03", "log-odds"),
             ("colttl30", "collision TTL 30"), ("final", "final (A+B+C)")]
REPO = os.path.dirname(os.path.dirname(HERE))


def ghost_exp(cfg, n):
    return "{}_ep71".format(cfg) if n == 1 else "{}_n3_ep71".format(cfg)


ORDER = [("known", 1), ("random", 1), ("known", 3), ("random", 3)]
CONDS = [("phantom", "-matrixManipulation"), ("render", "-withRendering"),
         ("both", "-matrixManipulation -withRendering")]
LABEL = {"phantom": "phantom", "render": "rendered", "both": "both"}

BLUE = Font(color="0000FF")
HEAD = Font(bold=True, color="FFFFFF")
FILL = PatternFill("solid", fgColor="305496")
THIN = Side(style="thin")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
GREY = Font(color="595959")
CENTER = Alignment(horizontal="center")


# ----------------------------------------------------------------- inputs
def parse_log(path):
    txt = open(path).read()
    num = r"([-\d.]+|inf|nan)"

    def get(label):
        m = re.search(re.escape(label) + r"\s*" + num, txt)
        return float(m.group(1)) if m else None

    def last_of(header):
        block = txt.split(header, 1)[1].split("\n", 2)[1]
        return float([v for v in block.split(",") if v.strip()][-1])

    return {
        "events": get("contact events/eps:"),
        "contact": get("contact steps/eps:"),
        "blocked": get("blocked steps/eps:"),
        "yields": get("object yields/eps:"),
        "free": get("collision-free eps:") / 100.,
        "area": last_of("Final Exp Area:"),
        "ratio": last_of("Final Exp Ratio:"),
        "recall": get("object cell recall:"),
        "frame_det": get("frame detection rate:"),
        "in_view": get("steps in view/eps:"),
        "ghost_mean": get("ghost area/eps (mean over steps):"),
        "ghost_last": get("ghost area/eps (last step):"),
        "closest": get("closest approach/eps:"),
        # seen-free ghosts (fixed metric, runs from 2026-12-09 on)
        "ghost2_mean": get("seen-free ghost area/eps (mean over steps):"),
        "ghost2_last": get("seen-free ghost area/eps (last step):"),
    }


def contact_runs(path, episodes):
    """Contacts longer than 20 steps per episode and the longest contact,
    from dyn_contact_runs.txt (ghost-decay branch only)."""
    if not os.path.exists(path):
        return None, None
    L = [int(l.split()[3]) for l in open(path)
         if l.strip() and not l.startswith("#")]
    return sum(x > 20 for x in L) / float(episodes), max(L) if L else 0


def collect():
    """Copy each finished run's files here and parse its summary."""
    res = {}
    runs = [(exp, os.path.join(RUNS, "logs", "{}-{}.out".format(exp, job)))
            for exp, job in JOBS.items()]
    runs += [(ghost_exp(c, n), os.path.join(
        REPO, "ghost-{}-n{}-{}.out".format(c, n, job)))
        for (c, n), job in GHOST_JOBS.items()]
    for cfg, _ in [("original", "")] + GHOST_FIX[1:]:
        for n in (1, 3):
            for pre, tag in [("phantom", "ph"), ("ft", "ft"), ("v2", "v2"),
                             ("phantom_v2", "phv2"), ("ft2", "ft2")]:
                exp = "{}_{}_n{}_ep71".format(pre, cfg, n)
                g = sorted(glob.glob(os.path.join(
                    REPO, "{}-{}-n{}-*.out".format(tag, cfg, n))))
                runs.append((exp, g[-1] if g else ""))
    for exp, slurm in runs:
        log = os.path.join(RUNS, "models", exp, "train.log")
        if not os.path.exists(log) or "Dyn perception" not in open(log).read():
            print("skip (not finished):", exp)
            continue
        out = os.path.join(HERE, exp)
        os.makedirs(out, exist_ok=True)
        shutil.copy(log, out)
        for f in ["dyn_collisions.txt", "dyn_perception.txt",
                  "explored_area.txt", "explored_ratio.txt",
                  "dyn_contact_runs.txt"]:
            src = os.path.join(RUNS, "dump", exp, f)
            if os.path.exists(src):
                shutil.copy(src, out)
        if slurm and os.path.exists(slurm):
            shutil.copy(slurm, os.path.join(out, "slurm.out"))
        res[exp] = parse_log(log)
        res[exp]["long"], res[exp]["longest"] = contact_runs(
            os.path.join(out, "dyn_contact_runs.txt"), 994)
    return res


def phantom_from_workbook(wb):
    """Phantom rows of the original workbook (Collisions rows 5-8 = known1,
    random1, known3, random3; Exploration rows 7-10, same order). Works on
    the original layout and on a workbook already rebuilt by this script."""
    out = {}
    ws = wb["Collisions"]
    if ws["A4"].value == "Mode":  # original layout
        for r in range(5, 9):
            m, n = ws.cell(r, 1).value, ws.cell(r, 2).value
            out[(m, n)] = {k: ws.cell(r, c).value for k, c in
                           [("events", 3), ("contact", 4), ("blocked", 5),
                            ("yields", 6), ("free", 7)]}
        ex = wb["Exploration"]
        for r, key in zip(range(7, 11), ORDER):
            out[key]["area"] = ex.cell(r, 2).value
            out[key]["ratio"] = ex.cell(r, 7).value
        paper = (ex["B5"].value, ex["G5"].value)
        repro = (ex["B6"].value, ex["G6"].value)
    else:  # rebuilt layout: Condition, Mode, Objects, ...
        for r in range(5, 17):
            if ws.cell(r, 1).value != "phantom":
                continue
            key = (ws.cell(r, 2).value, ws.cell(r, 3).value)
            out[key] = {k: ws.cell(r, c).value for k, c in
                        [("events", 4), ("contact", 5), ("blocked", 6),
                         ("yields", 7), ("free", 8)]}
        ex = wb["Exploration"]
        for r in range(7, 19):
            if (ex.cell(r, 1).value or "").startswith("phantom"):
                m, n = ex.cell(r, 1).value.split(", ")[1:3]
                key = (m, int(n.split()[0]))
                out[key]["area"] = ex.cell(r, 2).value
                out[key]["ratio"] = ex.cell(r, 7).value
        paper = (ex["B5"].value, ex["G5"].value)
        repro = (ex["B6"].value, ex["G6"].value)
    return out, paper, repro


# ----------------------------------------------------------------- output
def header(ws, row, names, widths):
    for c, (name, w) in enumerate(zip(names, widths), 1):
        cell = ws.cell(row, c, name)
        cell.font, cell.fill, cell.border = HEAD, FILL, BOX
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        ws.column_dimensions[openpyxl.utils.get_column_letter(c)].width = w
    ws.row_dimensions[row].height = 32


def put(ws, r, c, v, fmt="General", blue=False, center=True, bold=False):
    cell = ws.cell(r, c, v)
    cell.border = BOX
    cell.number_format = fmt
    if center:
        cell.alignment = CENTER
    if blue and v is not None and not (isinstance(v, str) and
                                       v.startswith("=")):
        cell.font = Font(color="0000FF", bold=bold)
    elif bold:
        cell.font = Font(bold=True)
    return cell


def notes(ws, row, lines):
    for i, t in enumerate(lines):
        ws.cell(row + i, 1, t).font = GREY


def title(ws, t, sub):
    ws["A1"] = t
    ws["A1"].font = Font(bold=True, size=13)
    ws["A2"] = sub
    ws["A2"].font = GREY


def rows_by_condition(phantom, new):
    for cond, flags in CONDS:
        for mode, n in ORDER:
            if cond == "phantom":
                yield cond, flags, mode, n, phantom[(mode, n)]
            else:
                exp = "dyn_{}_{}_n{}".format(cond, mode, n)
                if exp in new:
                    yield cond, flags, mode, n, new[exp]
    for n in (1, 3):  # ghost-decay fixes (rendered, known routes)
        for cfg, fix in GHOST_FIX:
            if ghost_exp(cfg, n) in new:
                yield "render+" + fix, cfg, "known", n, new[ghost_exp(cfg, n)]
    # Dec 9 reruns: phantom with the new metrics, and fine-tuned SLAM
    for pre in ("phantom", "ft", "v2", "phantom_v2", "ft2"):
        for n in (1, 3):
            for cfg, fix in [("original", "no fix")] + GHOST_FIX[1:]:
                exp = "{}_{}_n{}_ep71".format(pre, cfg, n)
                if exp in new:
                    yield pre + "+" + fix, cfg, "known", n, new[exp]


def label(cond):
    if cond.startswith("render+"):
        return "rendered + " + cond[len("render+"):]
    if cond.startswith("v2+"):
        return "rendered (Dec 9 rerun) + " + cond[len("v2+"):]
    if cond.startswith("phantom_v2+"):
        return "phantom (Dec 9 rerun) + " + cond[len("phantom_v2+"):]
    if cond.startswith("phantom+"):
        return "phantom (Dec 9) + " + cond[len("phantom+"):]
    if cond.startswith("ft2+"):
        return "fine-tuned SLAM, final ckpt + " + cond[len("ft2+"):]
    if cond.startswith("ft+"):
        return "fine-tuned SLAM + " + cond[len("ft+"):]
    return LABEL[cond]


def build(phantom, paper, repro, new):
    wb = openpyxl.Workbook()
    common = ("Gibson val, 994 episodes x 1000 steps, --dyn_block 1, "
              "speed 0.1 m/step, radius 0.25 m, same cached known routes")

    # Collisions
    ws = wb.active
    ws.title = "Collisions"
    title(ws, "Dynamic objects - collisions (mean per episode)", common)
    header(ws, 4, ["Condition", "Mode", "Objects", "Contact events",
                   "Contact steps", "Blocked steps", "Object yields",
                   "Collision-free eps", "Steps stuck per collision",
                   "Share of episode blocked", "Contacts > 20 steps"],
           [30, 9, 9, 14, 14, 14, 14, 16, 18, 18, 14])
    ws["L4"], ws["M4"] = "Episode length (steps)", 1000
    ws["M4"].font = BLUE
    ws.column_dimensions["L"].width = 22
    r = 5
    for cond, _, mode, n, v in rows_by_condition(phantom, new):
        put(ws, r, 1, label(cond))
        put(ws, r, 2, mode)
        put(ws, r, 3, n)
        for c, k in zip(range(4, 8), ["events", "contact", "blocked",
                                       "yields"]):
            put(ws, r, c, v[k], "0.00", blue=True)
        put(ws, r, 8, v["free"], "0.0%", blue=True)
        put(ws, r, 9, "=IFERROR(E{0}/D{0},0)".format(r), "0.00")
        put(ws, r, 10, "=F{}/$M$4".format(r), "0.0%")
        put(ws, r, 11, v.get("long"), "0.00", blue=True)
        r += 1
    ws.freeze_panes = "A5"
    notes(ws, r + 2, [
        "Condition: phantom = -matrixManipulation (disks drawn into the "
        "planner's map, not rendered); rendered = -withRendering (boxes in "
        "RGB/depth); both = both flags",
        "Contact events: separate collisions (no contact -> contact)",
        "Contact steps: steps spent touching an object",
        "Blocked steps: steps whose move was undone (= contact steps with "
        "--dyn_block 1)",
        "Object yields: steps an object waited so it would not walk into the "
        "agent",
        "Collision-free eps: share of episodes with zero collisions",
        "Contacts > 20 steps: per episode, from dyn_contact_runs.txt "
        "(ghost-decay runs only; blank = not logged)",
        "rendered + <fix>: ghost-decay branch, known routes; fixes: λ decay "
        "(--map_decay 0.99), log-odds (--map_update logodds --lo_clamp 2 "
        "--lo_free_w 0.3), collision TTL 30 (--dyn_col_ttl 30), final = "
        "log-odds + TTL 30 + --dyn_block_rot 1 (jobs 29641567-29641576)",
        "Steps stuck per collision = Contact steps / Contact events; Share "
        "blocked = Blocked steps / episode length",
        "Blue = values from train.log (results/dyn_objects/*/train.log); "
        "black = formulas. Phantom: jobs 28343207-28343210 (2026-11-21); "
        "rendered / both: jobs 28810032-28814349 (2026-11-26/27)",
    ])

    # Exploration
    ex = wb.create_sheet("Exploration")
    title(ex, "Exploration after 1000 steps",
          "Gibson val, 994 episodes. Paper: Chaplot et al., Learning to "
          "Explore using Active Neural SLAM, ICLR 2020 (Gibson val, ANS)")
    header(ex, 4, ["Run", "Area (m²)", "Area vs paper", "Area vs paper (%)",
                   "Area vs reproduction", "Area vs reproduction (%)",
                   "Ratio", "Ratio vs paper", "Ratio vs reproduction",
                   "Area vs phantom (same mode, objects)",
                   "Ratio vs phantom (same mode, objects)"],
           [30, 11, 13, 15, 17, 19, 10, 13, 18, 20, 20])
    A, P, R = "0.000;-0.000;-", "0.0%;-0.0%;-", "0.0000;-0.0000;-"
    put(ex, 5, 1, "Paper (ANS)", center=False, bold=True)
    put(ex, 5, 2, paper[0], A, blue=True)
    put(ex, 5, 3, "=B5-$B$5", A)
    put(ex, 5, 4, "=B5/$B$5-1", P)
    put(ex, 5, 7, paper[1], R, blue=True)
    put(ex, 5, 8, "=G5-$G$5", R)
    put(ex, 6, 1, "Reproduction (no objects)", center=False, bold=True)
    put(ex, 6, 2, repro[0], A, blue=True)
    put(ex, 6, 7, repro[1], R, blue=True)
    phantom_row = {}
    r = 7
    rows = [(None, None, None, None, None)] + list(
        rows_by_condition(phantom, new))
    for i, (cond, _, mode, n, v) in enumerate(rows):
        if cond is None:  # reproduction row formulas
            rr = 6
        else:
            rr = r
            put(ex, rr, 1, "{}, {}, {} object{}".format(
                label(cond), mode, n, "s" if n > 1 else ""), center=False)
            put(ex, rr, 2, v["area"], A, blue=True)
            put(ex, rr, 7, v["ratio"], R, blue=True)
            if cond == "phantom":
                phantom_row[(mode, n)] = rr
            else:
                pr = phantom_row[(mode, n)]
                put(ex, rr, 10, "=B{}-B{}".format(rr, pr), A)
                put(ex, rr, 11, "=G{}-G{}".format(rr, pr), R)
            r += 1
        put(ex, rr, 3, "=B{}-$B$5".format(rr), A)
        put(ex, rr, 4, "=B{}/$B$5-1".format(rr), P)
        put(ex, rr, 5, "=B{}-$B$6".format(rr), A)
        put(ex, rr, 6, "=B{}/$B$6-1".format(rr), P)
        put(ex, rr, 8, "=G{}-$G$5".format(rr), R)
        put(ex, rr, 9, "=G{}-$G$6".format(rr), R)
    ex.freeze_panes = "B5"
    notes(ex, r + 1, [
        "Blue = values from train.log (last of the 40 checkpoints = step "
        "1000) or from the paper; black = formulas.",
        "Negative = lower than the reference.",
    ])

    # Perception
    pe = wb.create_sheet("Perception")
    title(pe, "Dynamic objects - perception and map (mean per episode)",
          common + "; evaluation metrics added 2026-11-26")
    header(pe, 4, ["Condition", "Mode", "Objects", "Object cell recall",
                   "Frame detection rate", "Steps with object in view",
                   "Ghost area, mean over steps (m²) (weak, don't use)",
                   "Ghost area, last step (m²) (weak, don't use)", "Closest approach (m)",
                   "Seen-free ghost, mean (m²)",
                   "Seen-free ghost, last step (m²)"],
           [30, 9, 9, 15, 15, 16, 18, 16, 16, 18, 18])
    r = 5
    for cond, _, mode, n, v in rows_by_condition(phantom, new):
        if cond == "phantom":
            continue
        put(pe, r, 1, label(cond))
        put(pe, r, 2, mode)
        put(pe, r, 3, n)
        put(pe, r, 4, v["recall"], "0.000", blue=True)
        put(pe, r, 5, v["frame_det"], "0.0%", blue=True)
        put(pe, r, 6, v["in_view"], "0.0", blue=True)
        put(pe, r, 7, v["ghost_mean"], "0.000", blue=True)
        put(pe, r, 8, v["ghost_last"], "0.000", blue=True)
        put(pe, r, 9, v["closest"], "0.000", blue=True)
        put(pe, r, 10, v.get("ghost2_mean"), "0.000", blue=True)
        put(pe, r, 11, v.get("ghost2_last"), "0.000", blue=True)
        r += 1
    pe.freeze_panes = "A5"
    notes(pe, r + 1, [
        "Object cell recall: of the cells where a rendered object is seen in "
        "depth (obstacle with the boxes, free when re-rendered without them), "
        "the share the SLAM network's per-frame prediction marks as obstacle",
        "Frame detection rate: share of steps with an object in view where "
        ">= 50% of its cells were detected",
        "Ghost area: obstacle area in the agent's own map on the path objects "
        "have covered, where no object is now and that was not an obstacle "
        "before an object passed",
        "Closest approach: smallest agent-object centre distance per episode, "
        "where the agent's move took it (before a block undoes it); contact "
        "is < 0.35 m",
        "Ghost area (original metric) also counts real walls first seen "
        "after an object passed (cells unexplored when it passed): phantom "
        "runs, where no object is ever seen, score almost the same. Use "
        "the seen-free columns (only cells explored and free before the "
        "object arrived; runs from 2026-12-09 on).",
        "Blue = values from train.log (results/dyn_objects/*/train.log).",
    ])
    ghost_sheet(wb, phantom, new)
    size_sheets(wb)
    return wb


# ------------------------------------------------- scene size + coverage curves
# Gibson val_mt: process i ran the i-th scene in alphabetical order
# (habitat-api sorts the content folder), 71 episodes each, in file order.
# Size classes by explorable area (explored area / explored ratio), which is
# fixed per scene: small < 21 m2 (5 scenes), medium 21-50 m2 (5), large
# > 50 m2 (4). Thresholds sit in the gaps 20.6-22.2 and 34.1-55.1 m2.
SCENE_CLASS = {
    "Eudora": "Small", "Edgemere": "Small", "Denmark": "Small",
    "Elmira": "Small", "Pablo": "Small",
    "Sisters": "Medium", "Greigsville": "Medium", "Ribera": "Medium",
    "Swormville": "Medium", "Sands": "Medium",
    "Cantwell": "Large", "Eastville": "Large", "Scioto": "Large",
    "Mosquito": "Large",
}
SCENES = sorted(SCENE_CLASS)
CLASSES = ["Small", "Medium", "Large", "Overall"]
NO_OBJ = os.path.join(HERE, "no_objects_ep71")  # reproduction, no objects
# Curve groups: (title, [(legend, run folder)]) per box count; runs that are
# missing are left out.
CURVE_GROUPS = [
    ("rendered: map / contact fixes", [
        ("No objects", "no_objects_ep71"),
        ("Phantom (Nov 21)", "dyn_known_n{n}"),
        ("Rendered baseline", "dyn_render_known_n{n}"),
        ("λ decay 0.99", "lam099_{e}"),
        ("Log-odds", "lo_L2_w03_{e}"),
        ("Collision TTL 30", "colttl30_{e}"),
        ("Final", "final_{e}")]),
    ("Dec 9 reruns (corrected ghost metric)", [
        ("Phantom baseline (rerun)", "phantom_v2_original_n{n}_ep71"),
        ("Rendered baseline (rerun)", "v2_original_n{n}_ep71"),
        ("Log-odds (rerun)", "v2_lo_L2_w03_n{n}_ep71"),
        ("Collision TTL 30 (rerun)", "v2_colttl30_n{n}_ep71"),
        ("Final (rerun)", "v2_final_n{n}_ep71")]),
    ("fine-tuned SLAM (rendered)", [
        ("Rendered baseline (pretrained)", "dyn_render_known_n{n}"),
        ("Final (pretrained)", "final_{e}"),
        ("FT baseline", "ft_original_n{n}_ep71"),
        ("FT log-odds", "ft_lo_L2_w03_n{n}_ep71"),
        ("FT collision", "ft_colttl30_n{n}_ep71"),
        ("FT final", "ft_final_n{n}_ep71"),
        ("FT (final ckpt) baseline", "ft2_original_n{n}_ep71"),
        ("FT (final ckpt) final", "ft2_final_n{n}_ep71")]),
    ("phantom (-matrixManipulation, not rendered)", [
        ("Phantom (Nov 21)", "dyn_known_n{n}"),
        ("Phantom baseline", "phantom_original_n{n}_ep71"),
        ("Phantom log-odds", "phantom_lo_L2_w03_n{n}_ep71"),
        ("Phantom collision", "phantom_colttl30_n{n}_ep71"),
        ("Phantom final", "phantom_final_n{n}_ep71")]),
]


def _curves(path):
    return np.array([np.array(b.split(), float) for b in
                     re.findall(r"\[([^\]]*)\]", open(path).read())])


def _rows(path, col):
    if not os.path.exists(path):
        return None
    return np.array([float(l.split()[col]) for l in open(path)
                     if l.strip() and not l.startswith("#")])


def per_episode(folder):
    """Per-episode arrays of one run (994 episodes, scene-major order)."""
    d = os.path.join(HERE, folder)
    if not os.path.exists(os.path.join(d, "explored_area.txt")):
        return None
    area = _curves(os.path.join(d, "explored_area.txt"))
    ratio = _curves(os.path.join(d, "explored_ratio.txt"))
    if len(area) != 994:
        return None
    return {"area": area, "ratio": ratio[:, -1],
            "contact": _rows(os.path.join(d, "dyn_collisions.txt"), 3),
            "ghost": _rows(os.path.join(d, "dyn_perception.txt"), 7),
            "ghost2": _rows9(os.path.join(d, "dyn_perception.txt"))}


def _rows9(path):
    """Seen-free ghost at the last step (column 10), if logged."""
    if not os.path.exists(path):
        return None
    rows = [l.split() for l in open(path)
            if l.strip() and not l.startswith("#")]
    if not rows or len(rows[0]) < 11:
        return None
    return np.array([float(x[10]) for x in rows])


def class_mask(cls):
    per_scene = np.repeat(SCENES, 71)
    if cls == "Overall":
        return np.ones(994, bool)
    return np.array([SCENE_CLASS[s] == cls for s in per_scene])


def size_sheets(wb):
    if not os.path.exists(NO_OBJ):  # keep a copy of the no-object curves
        os.makedirs(NO_OBJ)
        for f in ["explored_area.txt", "explored_ratio.txt"]:
            shutil.copy(os.path.join(RUNS, "dump", "full_val_mt_71ep", f),
                        NO_OBJ)
    cache = {}

    def run(folder):
        if folder not in cache:
            cache[folder] = per_episode(folder)
        return cache[folder]

    # Scenes
    sc = wb.create_sheet("Scenes")
    title(sc, "Gibson val scenes by size",
          "Explorable area = explored area / explored ratio (fixed per "
          "scene), from dyn_render_known_n1; 71 episodes per scene")
    header(sc, 4, ["Scene", "Explorable area (m²)", "Size class",
                   "Process (file order)"], [16, 20, 12, 18])
    ref = run("dyn_render_known_n1")
    expl = (ref["area"][:, -1] / ref["ratio"]).reshape(14, 71).mean(1)
    order = sorted(range(14), key=lambda i: expl[i])
    for r, i in enumerate(order, 5):
        put(sc, r, 1, SCENES[i], center=False)
        put(sc, r, 2, round(float(expl[i]), 1), "0.0", blue=True)
        put(sc, r, 3, SCENE_CLASS[SCENES[i]])
        put(sc, r, 4, i)
    notes(sc, 20, ["Small < 21 m², Medium 21-50 m², Large > 50 m² "
                   "(thresholds in the natural gaps of the explorable "
                   "areas).",
                   "The ANS paper splits Gibson val into Small / Large; "
                   "Medium is added here."])

    # By scene size: final area, ratio, contact steps, ghost per class
    bs = wb.create_sheet("By scene size")
    title(bs, "Results by Gibson scene size (mean per episode, step 1000)",
          "Small 5 scenes / Medium 5 / Large 4 / Overall 14, 71 episodes "
          "each. Blank = not logged for that run.")
    metrics = [("Area (m²)", "area", "0.00"), ("Ratio", "ratio", "0.000"),
               ("Contact steps", "contact", "0.0"),
               ("Ghost, last (m²) (weak, don't use)", "ghost", "0.000"),
               ("Seen-free ghost, last (m²)", "ghost2", "0.000")]
    names = ["Run", "Boxes"]
    for cls in CLASSES:
        names += ["{}: {}".format(cls, m[0]) for m in metrics]
    header(bs, 4, names, [34, 7] + [11] * (len(names) - 2))
    r = 5
    for n in (1, 3):
        e = "ep71" if n == 1 else "n3_ep71"
        seen = set()
        for gtitle, series in CURVE_GROUPS:
            for legend, f in series:
                folder = f.format(n=n, e=e)
                v = run(folder)
                if v is None or folder in seen:
                    continue
                seen.add(folder)
                put(bs, r, 1, legend, center=False)
                put(bs, r, 2, 0 if folder == "no_objects_ep71" else n)
                c = 3
                for cls in CLASSES:
                    m = class_mask(cls)
                    for _, key, fmt in metrics:
                        x = v["area"][:, -1] if key == "area" else v[key]
                        val = None if x is None else float(x[m].mean())
                        put(bs, r, c, val, fmt, blue=True)
                        c += 1
                r += 1
        r += 1
    bs.freeze_panes = "C5"

    # Coverage curves: data block + one chart per size class, per group
    cv = wb.create_sheet("Coverage curves")
    title(cv, "Coverage (m²) vs episode step, by scene size",
          "Like Fig. 10 of the ANS paper; mean over episodes, one point "
          "every 25 steps. Data tables are to the right of the charts.")
    steps = np.arange(25, 1001, 25)
    data_col = 30  # tables start at column AD
    chart_row = 4
    for n in (1, 3):
        e = "ep71" if n == 1 else "n3_ep71"
        for gtitle, series in CURVE_GROUPS:
            present = [(lg, f.format(n=n, e=e)) for lg, f in series
                       if run(f.format(n=n, e=e)) is not None]
            if len(present) < 2:
                continue
            cv.cell(chart_row, 1, "{} box{}: {}".format(
                n, "es" if n > 1 else "", gtitle)).font = Font(bold=True,
                                                             size=12)
            for k, cls in enumerate(CLASSES):
                m = class_mask(cls)
                # data table: step | series...
                top = chart_row
                c0 = data_col + k * (len(present) + 2)
                put(cv, top, c0, "{} - step".format(cls))
                for j, (lg, _) in enumerate(present):
                    put(cv, top, c0 + 1 + j, lg)
                for i, st in enumerate(steps):
                    put(cv, top + 1 + i, c0, int(st))
                    for j, (_, folder) in enumerate(present):
                        put(cv, top + 1 + i, c0 + 1 + j,
                            round(float(run(folder)["area"][m, i].mean()),
                                  3), "0.00", blue=True)
                ch = ScatterChart()
                ch.title = "Gibson Val - {}".format(cls)
                ch.style = 13
                ch.x_axis.title = "Episode length"
                ch.y_axis.title = "Coverage (m²)"
                ch.x_axis.scaling.min, ch.x_axis.scaling.max = 0, 1000
                ch.y_axis.scaling.min = 0
                ch.x_axis.delete = False
                ch.y_axis.delete = False
                ch.height, ch.width = 7.5, 11
                xs = Reference(cv, min_col=c0, min_row=top + 1,
                               max_row=top + len(steps))
                for j in range(len(present)):
                    ys = Reference(cv, min_col=c0 + 1 + j, min_row=top,
                                   max_row=top + len(steps))
                    s_ = Series(ys, xs, title_from_data=True)
                    s_.marker.symbol = "none"
                    s_.smooth = False
                    ch.series.append(s_)
                ch.legend.position = "b"
                cv.add_chart(ch, "{}{}".format(
                    openpyxl.utils.get_column_letter(1 + k * 7),
                    chart_row + 1))
            chart_row += 44
    notes(cv, 2, [])


GHOST_METRICS = [  # (row label, key, number format)
    ("Explored area (m²)", "area", "0.00"),
    ("Explored ratio", "ratio", "0.000"),
    ("Ghost area, last step (m²) (weak, don't use)", "ghost_last", "0.000"),
    ("Ghost area, mean over steps (m²) (weak, don't use)", "ghost_mean", "0.000"),
    ("Seen-free ghost, last step (m²)", "ghost2_last", "0.000"),
    ("Contact events / ep", "events", "0.00"),
    ("Contact steps / ep", "contact", "0.0"),
    ("Contacts > 20 steps / ep", "long", "0.00"),
    ("Longest contact (steps)", "longest", "0"),
    ("Collision-free eps", "free", "0.0%"),
    ("Object cell recall", "recall", "0.000"),
    ("Closest approach (m)", "closest", "0.000"),
]


def ghost_sheet(wb, phantom, new):
    gs = wb.create_sheet("Ghost decay")
    title(gs, "Ghost-decay fixes vs the rendered baseline (mean per episode)",
          "Gibson val, 994 episodes x 1000 steps, rendered boxes, known "
          "routes, --dyn_block 1, pretrained models (no retraining)")
    cols = []
    for n in (1, 3):
        cols.append((n, "baseline", new.get("dyn_render_known_n{}".format(n))))
        for cfg, fix in GHOST_FIX:
            cols.append((n, fix, new.get(ghost_exp(cfg, n))))
    header(gs, 4, ["Metric"] + ["{} box{}: {}".format(n, "es" if n > 1 else
                                                     "", f)
                                for n, f, _ in cols],
           [30] + [14] * len(cols))
    r0 = 5
    for i, (name, key, fmt) in enumerate(GHOST_METRICS):
        put(gs, r0 + i, 1, name, center=False, bold=True)
        for j, (n, f, v) in enumerate(cols):
            val = None if v is None else v.get(key)
            if val is None and key in ("ghost2_last", "long", "longest"):
                cfg = "original" if f == "baseline" else \
                    dict((b, a) for a, b in GHOST_FIX).get(f)
                rerun = new.get("v2_{}_n{}_ep71".format(cfg, n))
                val = None if rerun is None else rerun.get(key)
            put(gs, r0 + i, 2 + j, val, fmt, blue=True)
    rp = r0 + len(GHOST_METRICS)
    # Box-caused ghost: seen-free ghost minus the phantom (not rendered,
    # nothing seen) baseline of the same box count = map-noise floor
    put(gs, rp, 1, "Box-caused ghost = seen-free − phantom (m²)",
        center=False, bold=True)
    sf_row = r0 + [k for _, k, _ in GHOST_METRICS].index("ghost2_last")
    for j, (n, f, v) in enumerate(cols):
        ph = new.get("phantom_v2_original_n{}_ep71".format(n))
        floor = None if ph is None else ph.get("ghost2_last")
        c = openpyxl.utils.get_column_letter(2 + j)
        put(gs, rp, 2 + j, None if floor is None else
            '=IF({c}{r}="","",{c}{r}-{fl})'.format(c=c, r=sf_row, fl=floor),
            "0.000")
    rp += 1
    put(gs, rp, 1, "Phantom reference: area (m²)", center=False, bold=True)
    for j, (n, f, v) in enumerate(cols):
        put(gs, rp, 2 + j, phantom[("known", n)]["area"], "0.00", blue=True)

    # % change vs the baseline column of the same box count
    r1 = rp + 3
    gs.cell(r1 - 1, 1, "Change vs rendered baseline (same box count)").font \
        = Font(bold=True)
    for i, (name, key, fmt) in enumerate(GHOST_METRICS):
        put(gs, r1 + i, 1, name, center=False)
        for j, (n, f, v) in enumerate(cols):
            if f == "baseline":
                put(gs, r1 + i, 2 + j, "—")
                continue
            c = openpyxl.utils.get_column_letter(2 + j)
            b = openpyxl.utils.get_column_letter(2 + (0 if n == 1 else 5))
            put(gs, r1 + i, 2 + j, '=IFERROR({c}{r}/{b}{r}-1,"")'.format(
                c=c, b=b, r=r0 + i), "+0.0%;-0.0%;0.0%")
    gs.freeze_panes = "B5"
    notes(gs, r1 + len(GHOST_METRICS) + 1, [
        "Baseline = dyn_render_known_n1 / n3 (2026-11-26, main branch "
        "behaviour). Blank = metric not logged for that run.",
        "Seen-free ghost comes from the Dec 9 reruns of the same "
        "configuration (v2_*), as the earlier runs did not log it.",
        "Box-caused ghost: the seen-free metric still counts ordinary map "
        "noise on the boxes' paths; the phantom baseline (boxes never seen, "
        "phantom_v2_original) gives that floor, subtracted here.",
        "λ decay also clears real walls: a low ghost area there does not mean "
        "a better map; check collisions and coverage.",
        "Blue = values from train.log / dyn_contact_runs.txt; black = "
        "formulas.",
    ])


if __name__ == "__main__":
    new = collect()
    phantom, paper, repro = phantom_from_workbook(
        openpyxl.load_workbook(XLSX))
    out = sys.argv[1] if len(sys.argv) > 1 else XLSX  # optional test path
    build(phantom, paper, repro, new).save(out)
    print("updated", out, "with", len(new), "new runs:", sorted(new))
