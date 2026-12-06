# Running the ghost-decay experiments on Nibi (Apptainer)

Branch `ghost-decay`. This branch adds **flags only**: the default of every new
flag is the original behaviour, and nothing is retrained. This page explains
how to **re-run every step** of the study, on many episodes, with every method.

**The problem.** With a moving box, the original map update
`map = max(old_map, new_frame)` never clears a cell, so the box leaves a
**ghost** trail of fake obstacles. The robot also gets **stuck** on the box.

**The three fixes** (each one is a flag):

- **A**, ghost: a log-odds map update where free readings count 0.3×;
- **B**, collision marks: box collisions stay blocked for 30 steps;
- **C**, rotation: keep the agent's turn when a box contact undoes its move.

## 1. One-time setup

The container setup is the same as `nibi-setup`: see `apptainer/README.md`.

```bash
cd /project/6114327/<you>/Neural-SLAM          # your clone
git fetch origin && git checkout ghost-decay
```

You also need, in the repo root (not in git):

- `neural-slam.sif`: the Apptainer image, or set `ANS_SIF=/path/to/neural-slam.sif`.
- `pretrained_models/model_best.{global,local,slam}`.
- `data/`: Gibson scenes and `data/datasets/pointnav/gibson/v1/val_mt/`.

Always use a **full** H100 (`--gpus=h100:1`). MIG slices cannot render. Run
`sbatch` **from the repo root**.

## 2. The common setup (all runs)

All runs use the pretrained models, 1000 steps per episode, and **one rendered
moving box that blocks the agent**:

```
--dyn_mode known --dyn_block 1 -withRendering --num_dyn_obj 1
```

The box paths are seeded by scene + episode, so every configuration sees the
same box paths. `apptainer/ghost_decay.sh` adds all of this. You only choose
the configuration.

```bash
sbatch apptainer/ghost_decay.sh <config> [episodes=3] [split=val_mt] [extra flags...]
```

- `episodes = 3` means 14 scenes × 3 = **42 episodes**, about 10 min on one H100. This is what our report used.
- `episodes = 71` means 14 × 71 = **994 episodes** (paper protocol), about 2 h. Add `--time=03:00:00`.
- Output goes to `~/scratch/ans_runs/dump/<config>_ep<episodes>/`, and the Slurm log to `ghost-<id>.out` in the repo root.

## 3. All configurations (one per report step)

| Step | Config name | Flags added | What it tests |
|---|---|---|---|
| 2, 6 | `original` | none | Baseline: original `max` map update |
| 3 | `lam099`, `lam098`, `lam095`, `lam090` | `--map_decay 0.99` (etc.) | λ decay `max(λ·old, new)`: rejected, it forgets real walls |
| 4 | `lo_L4`, `lo_L2` | `--map_update logodds --lo_clamp 4` (or `2`) | Log-odds update |
| 5, 6 | `lo_L2_w03` | `--map_update logodds --lo_clamp 2 --lo_free_w 0.3` | **Fix A**: ghost fix (free readings × 0.3) |
| 7 | `oracle_fov` | `-matrixManipulation --dyn_fov_only 1` | True box drawn in the map, only when in view |
| 7 | `oracle_full` | `-matrixManipulation --dyn_fov_only 0` | True box drawn in the map, everywhere |
| 9 | `colttl30` | `--dyn_col_ttl 30` | **Fix B**: box collisions stay blocked 30 steps |
| 10 | `rot` | `--dyn_block_rot 1` | **Fix C** alone: keep the heading on contact (not in our report, new) |
| 11 | `combo` | A + B | Ghost fix + collision fix |
| 11 | `final` | A + B + C: `--map_update logodds --lo_clamp 2 --lo_free_w 0.3 --dyn_col_ttl 30 --dyn_block_rot 1` | **Final configuration** |

To submit all of them at once, either 42 episodes each or 994 each:

```bash
bash apptainer/ghost_decay_all.sh 3
bash apptainer/ghost_decay_all.sh 71 03:00:00
```

Or one at a time, for example:

```bash
sbatch apptainer/ghost_decay.sh final 3
```

## 4. Extra runs that need frames (Steps 3–5 wall recall, debugging)

Steps 3–5 compared **wall recall** (share of real walls kept in the map) on
the house Elmira, 2 episodes, from saved frames. First make the one-scene split
(once):

```bash
apptainer/ans.sh python scripts/make_split.py val_mt_elmira Elmira
```

Then run each configuration with frames:

```bash
for C in original lam099 lam098 lam095 lam090 lo_L4 lo_L2 lo_L2_w03; do
  sbatch apptainer/ghost_decay.sh $C 2 val_mt_elmira --print_images 1
done
```

Frames go to `dump/<config>_ep2_val_mt_elmira/episodes/1/<ep>/0-<ep>-Vis-<step>.png`.
The map colours used for wall recall are explained at the top of `scripts/map_quality.py`.

**Per-step debug log** (action, contact, pose, box offset, planner goal):
add `--dyn_debug 1`. It writes to `dump/<exp>/dyn_debug/proc<rank>.txt`.
Useful to study the remaining Eudora trap:

```bash
sbatch apptainer/ghost_decay.sh final 1 val_mt --dyn_debug 1 --print_images 1
```

## 5. Summarising the results

Run these where Python with numpy and matplotlib is available (for example
inside the container, with `apptainer/ans.sh python ...`). Point the scripts at
your dump folder:

```bash
export ANS_DUMP=~/scratch/ans_runs/dump

# Main table + bar charts (coverage, contacts, stuck time, long contacts, ghost)
python scripts/summary_all.py --out results_ghost/ep3 \
  Original=original_ep3 "Log-odds 0.3=lo_L2_w03_ep3" "Collision fix=colttl30_ep3" \
  "Rotation fix=rot_ep3" "Log-odds+col=combo_ep3" "Final (all 3)=final_ep3" \
  "Oracle in view=oracle_fov_ep3" "Oracle everywhere=oracle_full_ep3"

# Contact-length breakdown (Step 8)
python scripts/contact_runs.py original_ep3 final_ep3

# Wall recall over time from frames (Steps 3-5)
python scripts/map_quality.py --out results_ghost/elmira --episodes 2 \
  --runs orig=original_ep2_val_mt_elmira w03=lo_L2_w03_ep2_val_mt_elmira lam099=lam099_ep2_val_mt_elmira
```

**What each output file contains** (in `dump/<exp>/`):

| File | Content |
|---|---|
| `explored_ratio.txt` | Coverage curve per episode |
| `dyn_collisions.txt` | Per episode: contact events, contact steps, blocked moves, box yields |
| `dyn_perception.txt` | Per episode: box detection, ghost area (mean and at step 1000) |
| `dyn_contact_runs.txt` | One line per contact: process, episode, start step, length, box visible at start |

## 6. Our numbers, for reference (local laptop, 42 episodes)

| Config | Coverage | Contact events / ep | Contact steps / ep | Contacts > 20 steps / ep | Ghost at end (m²) |
|---|---|---|---|---|---|
| original | 0.802 | 3.24 | 66.5 | 0.88 | 0.582 |
| lo_L2_w03 | 0.833 | 3.26 | 74.7 | – | 0.134 |
| colttl30 | 0.822 | 3.17 | 47.4 | 0.60 | 0.699 |
| combo | 0.823 | 3.60 | 72.5 | 0.79 | 0.190 |
| **final** | **0.834** | 4.07 | **28.1** | **0.12** | **0.066** |

**Your numbers will not match exactly**, and that is expected:

- We ran on a laptop with CPU rendering, in three batches of 7 + 4 + 3 scenes. The agent's random seeds then differ from a single 14-process job.
- The box paths are the same; only the agent's noise differs.
- Compare your configurations **with each other**: the trends (ghost −80 to −90 %, stuck time roughly halved with `final`) are what should reproduce.

The earlier Nibi baseline (994 episodes, `dyn_render_known_n1` in
`results/dyn_objects/`) had coverage 0.892 and ghost 1.44 m² at the end.

## 7. Known open problem

`final` still has one long trap in our runs: Eudora, episode 0, 614 steps. The
agent is cornered between a wall and the box. Each blocked move renews the
collision mark, so the planner finds no path, and the agent keeps pushing
forward. Untested ideas: turn in place when the planner
has no path, or let the box give way after waiting.
