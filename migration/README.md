# Moving the experiments to another server

The run queue of the lab server was stopped on 12/5 2026, 14:30 KST, because the GPUs had to be handed over: no new
line starts there (limit `fv_cap.txt` = 0, no GPU listed). The four runs alive at that moment finish on the old server
and their results are committed as usual. Everything else continues on a new server from this folder.

Files here (copies of the live queue files, with the projects folder of the old server written `@PROJECTS@`):

| file | what |
|---|---|
| `fv_queue.sh` | the queue runner (one run per GPU, limits from `fv_cap.txt` / `fv_gpus.txt`, never retries a line) |
| `fv_queue.txt` | the full queue: `NAME \| DIR \| RESULT \| COMMAND`, in order, including the finished lines and their comments |
| `fv_queue.log` | the runner's log up to the stop |
| `queue_status.txt` | the state of every line at the stop: done (152), evaluated by an `_evalonly` line (3), running (4), not started (95) |
| `environment.yml` | the conda environment `transparent-dp` (`conda env export --no-builds`) |

## 1. Code

Every local branch is contained in `exp/demo-scale`; pushing that branch is enough. The queue runs in four worktrees,
recreated at these commits (the tips at the stop; later result commits only add result folders):

| worktree folder | branch | commit |
|---|---|---|
| `multimodal-transparent-object-manipulation` (main checkout) | `exp/demo-scale` | latest |
| `bench-v2-worktree` | `exp/bench-v2` | 34cc3e3 or later |
| `grid-bench-worktree` | `exp/grid-bench` | 4e829b3 |
| `place-bench-worktree` | `exp/place-bench` | c4a7687 |
| `fusion-vis-worktree` (holds the queue in `data/runs/`) | `exp/fusion-vis` | 3ee625e |

```
git worktree add -b exp/bench-v2 ../bench-v2-worktree <commit>     # and so on for the others
```

`diffusion_policy` is the upstream repository, unmodified, at commit `5ba07ac`, cloned next to the worktrees
(`../diffusion_policy` from each of them).

## 2. Data that is not in git (copy, do not regenerate)

| what | where (in each worktree) | size | needed for |
|---|---|---|---|
| demos (zarr) | `results/data/` of the main checkout (26 GB; the worktrees link to it), `bench-v2-worktree` (16 GB), `grid-bench-worktree` (1.9 GB), `place-bench-worktree` (1.3 GB) | ~45 GB | every remaining line |
| fitted cue networks | `data/hcue/` of `bench-v2-worktree` (4.6 GB), `grid-bench-worktree` (6.9 GB), `place-bench-worktree` (0.6 GB) | ~12 GB | every remaining `cue` / one-network line; fitting again gives other cue networks, so the runs would not continue the finished ones |
| restored-depth network | `bench-v2-worktree/data/dr/` | 1.5 GB | the three `dr_imagenet` lines |
| checkpoints of the second version | `bench-v2-worktree/data/runs/` (evaluation-only copies) | ~100 GB | the consensus and oracle runs on T1, any later evaluation |
| first-version `cue` checkpoints | `grid-bench-worktree/data/runs/L0_vis_rgbdt_700demos_hcg_cue{,_seed43,_seed44}` | 4.5 GB | the three first-version oracle evaluations |
| queue state | `fusion-vis-worktree/data/runs/fv_started/` (markers) | <1 MB | so that the runner does not start finished lines again |

Kept for the record only (not needed to continue): the other first-version checkpoints (`grid-bench-worktree/data/runs`
~100 GB, `place-bench-worktree/data/runs` 11 GB), the fusion runs (`fusion-vis-worktree/data`, 25 GB), the level sweep of
11/7–11/9 (main checkout `data/sweep`, 48 GB) and the real sensor datasets the levels were calibrated on (~27 GB).

Symbolic links in `results/data/` of the worktrees point to the main checkout by absolute path; recreate them.

## 3. Settings that belong to the server

- `fv_queue.sh`: `EGL_OF` maps a CUDA GPU number to the EGL device number. On the old server they differed
  (EGL 0,1,2,3 = GPU 2,3,1,0). Find the mapping of the new server before the first run (start a rendering job and see
  which GPU it lands on in `nvidia-smi`).
- `fv_queue.txt` / `fv_queue.log`: replace `@PROJECTS@` with the new projects folder
  (`sed -i "s#@PROJECTS@#$HOME/Projects#" fv_queue.txt`).
- `fv_gpus.txt` (GPU numbers, space separated) and `fv_cap.txt` (runs at once). One training takes 14–16 GB of RAM; the
  old server (123 GB) ran four at most. The runner also waits for 30 GB of free RAM and 40 GB of free disk.
- Copy `fv_started/` along with the queue; a line with a marker is never started again.

## 4. Before continuing: the same numbers on the new machine

Move the result folder of one finished run aside, run its queue command again (`scripts/run_experiment.sh` skips a
finished training and evaluates only), and compare the new `episodes.json` with the committed one. If successes differ,
runs of the two servers must not be pooled as seeds; record the date of the move in the benchmark README either way.

## 5. State at the stop

Running, finishing on the old server (times KST):

| run | GPU | ends |
|---|---|---|
| `V2b_align_rgb_630demos_imagenet_s44` | 3 | 12/5 ~16:00 (evaluating) |
| `V2b_align_rgbt_630demos_imagenet_s44` | 2 | 12/5 ~17:00 (evaluating) |
| `V2b_align_rgbdt_630demos_hcg2a_cue_s44` | 1 | 12/6 ~03:00 (epoch 62 of 201 at the stop) |
| `V2b_align_rgbdt_630demos_hcg2a_cue_early_s44` | 0 | 12/6 ~06:00 (epoch 31 of 201 at the stop) |

With these, T2 has all its main runs. Not started (95 lines, in queue order): T3 (19), T1 comparison runs (MulSA,
sensor dropout, second policy with and without the cue, MS-Bot, single-sensor experts, restored depth: 24), T1
left-out cells (9), first-version left-out sets (7), first-version place seeds (10), first-version second policy (6),
first-version oracle (4), first-version demo curve (12), the warm-content sensitivity runs of the draft level (4).

## 6. Steps after groups of runs (done by hand on the old server)

- T2 and T3 complete: `PYTHONPATH=$PWD:$PWD/policy python policy/readout_v2_full.py > results/hard_scenario/v2/readout.txt`
  (bench-v2 worktree); it only reports a run once all its seeds are evaluated.
- The six single-sensor experts of T1 done: add the three consensus lines,
  `GROUP=v2 NEVAL=660 TEST_SETS="j_cells11 k_cells11_heldout l_cells15_new m_cells15_new_heldout u_cells11_unseen" bash scripts/run_consensus.sh V2b_place 700 <seed>`
  for seeds 42, 43, 44.
- T1 left-out cells done: `policy/readout_v2_leaveout.py`. First-version left-out sets done:
  `policy/readout_leaveout.py` in the grid-bench worktree.
- Oracle cue on T1 of the second version (true grasp point as the cue): planned, not yet listed in the README; list the
  commands and the start test there before queueing.
- After a run's evaluations are written, its checkpoint is replaced by an evaluation-only copy:
  `CUDA_VISIBLE_DEVICES= python policy/slim_checkpoint.py <checkpoint>`.
- Results are committed per run (never `results/data/` or `data/runs/`).
