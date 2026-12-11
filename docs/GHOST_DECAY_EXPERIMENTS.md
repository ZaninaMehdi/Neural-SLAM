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

Extra flags after the split override the defaults, which is how the full study
was run:

```bash
# three boxes instead of one, own experiment name
sbatch --time=03:00:00 --mem=48G --job-name=v2-final-n3 \
  apptainer/ghost_decay.sh final 71 val_mt --num_dyn_obj 3 --exp_name v2_final_n3_ep71
# phantom box (drawn into the map, not rendered) = the "oracle" rows
sbatch --export=ALL,DYN_VIEW=-matrixManipulation --time=03:00:00 --mem=48G \
  apptainer/ghost_decay.sh final 71 val_mt --num_dyn_obj 1 --exp_name phantom_final_n1_ep71
# another Neural SLAM checkpoint (see section 9)
sbatch --time=03:00:00 --mem=48G apptainer/ghost_decay.sh final 71 val_mt \
  --exp_name ft2_final_n1_ep71 --load_slam ~/scratch/ans_runs/models/slam_ft_box3/ft_2940000.slam
```

Name the job `<prefix>-<config>-n<boxes>` (`v2`, `phv2`, `ft2`, ...): the
workbook script (section 10) finds the Slurm log by that name.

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
| `dyn_perception.txt` | Per episode: box cells seen / detected, frames in view / detected, old ghost area (mean, step 1000), min distance, **seen-free ghost** (mean, step 1000) |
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

## 8. Corrected ghost metric (seen-free ghost)

The first ghost metric (`ghost_mean_m2`, `ghost_last_m2`) counts every
obstacle cell on the box's trail. It also counts **real walls discovered after
the box passed**, so it over-counts, and its values in the workbook are
labelled "(weak, don't use)".

The corrected metric (in `main.py`, `dyn_step_metrics`) only counts trail
cells that were **explored and free before the box first covered them**:
`ghost2 = obstacle & trail & ~box_now & seen_free`. It is in the last two
columns of `dyn_perception.txt` and in `train.log` as
`seen-free ghost area/eps`. Runs made before 2026-12-09 do not have it, which
is why the `v2_*` reruns exist.

Even with a phantom box, which the network never sees, this metric is not 0
(map noise on the trail): 0.523 m² with one box and 1.158 m² with three
(`phantom_v2_original_*`). The tables below report the **box-caused ghost**
= seen-free ghost − this phantom floor.

## 9. Fine-tuning the Neural SLAM module with rendered boxes

The pretrained mapper almost never marks the red box as obstacle (cell
recall 0.07). `apptainer/finetune_slam.sh` fine-tunes only the Neural SLAM
module (mapper + pose estimator); the global and local policies stay frozen
and only drive the agent.

```bash
sbatch apptainer/finetune_slam.sh slam_ft_box3     # 10 h, 1 H100, 80 GB
```

- Loss and labels: the usual ANS supervised loss (BCE on the projected and
  explored maps + 10000 × MSE on pose). Labels come from depth, and the
  rendered box is in depth, so its cells are labelled obstacle whenever it is
  visible. Nothing else changes in the code.
- Data: Gibson **train** split, 3 rendered boxes on random routes,
  `--dyn_block 1`, agent with the `final` fixes, 14 processes, seed 7.
- Optimiser: Adam, lr 3e-5 (betas 0.5, 0.999), batch 72, 5 SLAM iterations
  per update, replay memory 50k, starting from `model_best.slam`.
- Scenes: the split has 72 scenes, but with `--randomize_env_every 1000` and
  about 156 episodes per process, each process stays in its first scene, so
  only **14 scenes** were seen (Adrian, Annawan, Ballou, Capistrano, Delton,
  Hainesburg, Hominy, Mifflintown, Nicut, Pettigrew, Reyno, Sanctuary, Silas,
  Springhill). Lower `--randomize_env_every` to cover more scenes.
- Checkpoints: `dump/<exp>/periodic_<frames>.slam` every 140k frames. Our job
  reached **2.94 M frames** at the 10 h limit (it ends in TIMEOUT, which is
  expected). Copy the last one before evaluating, sorting numerically:

```bash
SRC=$(ls ~/scratch/ans_runs/dump/slam_ft_box3/periodic_*.slam | sort -V | tail -1)
cp $SRC ~/scratch/ans_runs/models/slam_ft_box3/ft_2940000.slam
```

Then evaluate it with `--load_slam` as in section 2 (`ft2_*` runs). The
`ft_*` runs are an earlier checkpoint (1.12 M frames) and are superseded.

**Known issue: rendering hang.** About 1 job in 15 hangs with all processes
inside habitat-sim `get_observation` (seen with `py-spy dump`); `train.log`
stops updating. Cancel it and resubmit the same command; the rerun finishes
normally.

## 10. Full-run results (Nibi, 994 episodes)

Gibson `val_mt`, 14 scenes × 71 episodes, 1000 steps, rendered boxes on known
routes. Source: `results/dyn_objects/dyn_objects_results.xlsx`, rebuilt from
the run folders with

```bash
~/envs/xlsx/bin/python results/dyn_objects/update_workbook.py
```

Columns: coverage (% of the explorable area, per scene size and overall),
mean explored area (m²), box-caused ghost at step 1000 (m², section 8),
contact steps per episode (steps touching a box, out of 1000), cell recall
(share of visible box cells predicted as obstacle). Scene sizes: Small < 21 m²
(Denmark, Edgemere, Elmira, Eudora, Pablo), Medium 21–50 m² (Greigsville,
Ribera, Sands, Sisters, Swormville), Large > 50 m² (Cantwell, Eastville,
Mosquito, Scioto; the paper's large split). Oracle = phantom box drawn into
the map. FT = fine-tuned Neural SLAM module, 2.94 M frames. Run-to-run noise
is about ±0.25 m² on the overall area. No obstacles: 94.5 %, 31.57 m².

**One box**

| Config | Small % | Medium % | Large % | All % | All m² | Ghost (m²) | Contact steps | Recall |
|---|---|---|---|---|---|---|---|---|
| Oracle | 97.8 | 97.0 | 84.5 | 93.7 | 31.30 | – | 90.1 | – |
| Original | 95.6 | 93.0 | 76.6 | 89.2 | 29.40 | +0.09 | 118.8 | 0.07 |
| Decay (λ 0.99) | 92.1 | 86.6 | 61.1 | 81.3 | 25.71 | DECAY_G1 | 56.7 | 0.04 |
| Log-odds | 97.2 | 93.6 | 71.5 | 88.6 | 28.67 | −0.43 | 94.0 | 0.06 |
| Collision memory | 95.0 | 93.9 | 76.4 | 89.3 | 29.42 | +0.17 | 83.5 | 0.04 |
| **Final** | 98.6 | 96.1 | 74.0 | 90.7 | 29.49 | −0.48 | 15.4 | 0.04 |
| FT, Original | 96.5 | 95.1 | 80.1 | 91.3 | 30.18 | +0.11 | 123.6 | 0.18 |
| FT + Log-odds | 97.3 | 94.6 | 74.3 | 89.8 | 29.29 | −0.41 | 103.0 | 0.18 |
| FT + Collision memory | 95.0 | 95.8 | 80.9 | 91.3 | 30.30 | +0.20 | 90.6 | 0.14 |
| **FT + Final** | 99.0 | 96.6 | 74.2 | 91.1 | 29.61 | −0.47 | 16.6 | 0.14 |

**Three boxes**

| Config | Small % | Medium % | Large % | All % | All m² | Ghost (m²) | Contact steps | Recall |
|---|---|---|---|---|---|---|---|---|
| Oracle | 92.1 | 93.6 | 77.4 | 88.4 | 29.34 | – | 253.3 | – |
| Original | 81.5 | 83.4 | 60.5 | 76.1 | 24.68 | −0.08 | 298.7 | 0.07 |
| Decay (λ 0.99) | 84.1 | 82.0 | 58.0 | 75.9 | 24.22 | DECAY_G3 | 198.4 | 0.04 |
| Log-odds | 87.8 | 87.9 | 65.4 | 81.4 | 26.39 | −0.88 | 270.1 | 0.07 |
| Collision memory | 82.5 | 83.9 | 64.3 | 77.8 | 25.44 | +0.12 | 242.3 | 0.04 |
| **Final** | 96.4 | 94.2 | 69.9 | 88.0 | 28.42 | −1.05 | 61.9 | 0.04 |
| FT, Original | 86.1 | 86.9 | 71.9 | 82.3 | 27.26 | −0.05 | 343.6 | 0.21 |
| FT + Log-odds | 89.5 | 87.3 | 66.2 | 82.0 | 26.55 | −0.86 | 274.3 | 0.19 |
| FT + Collision memory | 86.0 | 89.1 | 70.6 | 82.7 | 27.25 | +0.11 | 292.9 | 0.18 |
| **FT + Final** | 96.8 | 94.7 | 72.8 | 89.2 | 29.02 | −1.05 | 63.6 | 0.16 |

All % averages each episode's coverage ratio (every scene weighs the same);
All m² averages the area (large scenes dominate), so the two can rank
configurations differently (e.g. FT + Final and Oracle with three boxes).
A negative ghost means the update also removed map noise below the phantom
floor.

**Phantom box (map only, box never seen)**, All % / All m² / contact steps:

| Config | One box | Three boxes |
|---|---|---|
| Original | 93.8 / 31.34 / 89.2 | 88.2 / 29.29 / 253.8 |
| Log-odds | 89.3 / 29.02 / 63.7 | 84.9 / 27.55 / 176.1 |
| Collision memory | 92.6 / 30.63 / 75.3 | 88.2 / 29.26 / 221.6 |
| Final | 90.5 / 29.42 / 14.2 | 89.4 / 28.98 / 45.4 |

**Main findings**

- Moving boxes cost Original 2.17 m² (one box) and 6.89 m² (three boxes) of
  the 31.57 m² explored without obstacles; the pretrained mapper barely sees
  the box (recall 0.07).
- Decay forgets real walls and lowers coverage almost everywhere.
- Final (log-odds + collision memory + keep heading) recovers 3.74 m² with
  three boxes (28.42 against 24.68, oracle 29.34) and cuts contact steps by
  79–87 %.
- Fine-tuning raises recall to about 0.2 and adds 2.58 m² on its own with
  three boxes; FT + Final reaches 89.2 % (29.02 m²), within 0.32 m² of the
  oracle. With one box the FT gain on top of Final is within noise.
- Log-odds costs coverage when the box is not seen (phantom: −2.32 / −1.74 m²)
  and no longer helps on top of fine-tuning (−0.71 m² with three boxes).
