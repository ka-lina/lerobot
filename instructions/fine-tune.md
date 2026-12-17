# Fine-tune SmolVLA on the simulated two-cube stacking task

End-to-end guide: generate a randomized expert dataset in MuJoCo → fine-tune
`lerobot/smolvla_base` → evaluate the policy closed-loop in the same scene →
record GIFs of the rollouts.

**Current state of this workspace:** dataset complete at
`/mnt/e/lerobot/stack_task` (**100 episodes, 46,600 frames, 466 frames/episode,
10 Hz, raw-radian units**); an earlier training run stopped at its first
checkpoint (`outputs/smolvla_stack/checkpoints/002912`, step 2912 of ~29k) and
can be resumed (see §2.5).

TL;DR pipeline:

```bash
source /home/ka-lina/lerobot/.venv/bin/activate
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 50 --seed 0 --overwrite        # 1. prepare data (§1)
python sim/check_stack_dataset.py --root /mnt/e/lerobot/stack_task
bash sim/train_smolvla_stack.sh                   # 2. fine-tune (§2)
python sim/eval_stack_smolvla.py \                # 3. evaluate + visualize (§3, §4)
  --checkpoint outputs/smolvla_stack/checkpoints/last/pretrained_model \
  --episodes 20 --seed 900000 \
  --save-gif-dir outputs/smolvla_stack/gifs --gif-cams both
```

## 0. Setup

- Python environment: this repo's venv (`/home/ka-lina/lerobot/.venv`, lerobot
  0.6.2, torch with CUDA). Activate it or call `.venv/bin/python` directly;
  there is no `pip` binary in this venv (uv-managed).
- GPU: RTX 5070 (12 GB) in the setup used here. SmolVLA fine-tuning at
  batch 8 fits with the vision encoder frozen (the default).
- Helper scripts created for this task:

| File | Purpose |
|---|---|
| `sim/generate_stack_dataset.py` | Randomized expert demonstrations → LeRobot v3 dataset (pre-existing) |
| `sim/check_stack_dataset.py` | Preflight: asserts episodes > 0, prints counts/task/features, detects rad vs adapter units |
| `sim/train_smolvla_stack.sh` | Fine-tune launcher (venv, preflight, auto step count, checkpoint cadence) |
| `sim/eval_stack_smolvla.py` | Closed-loop MuJoCo eval + optional GIF/PNG capture |

## 1. Prepare the dataset

### 1.1 Generate (fresh) or append (resume)

```bash
source /home/ka-lina/lerobot/.venv/bin/activate

# Fresh dataset of 50 verified episodes (deletes --root first):
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 50 --seed 0 --overwrite

# Append 40 more episodes to the existing dataset (different seed =
# disjoint placements; task seeds derive from --seed):
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 40 --seed 100 --resume
```

Each episode randomizes both cube poses/yaws and the red-target position
inside the main-camera frustum and reachable workspace, plans and executes a
stack in MuJoCo, and is written **only if the stack verifier passes**. Useful
options:

| Option | Default | Notes |
|---|---|---|
| `--num-episodes N` | 10 | verified episodes to collect in this run |
| `--seed S` | 0 | placement RNG; episode task seeds are `S * 1_000_003 + i` |
| `--workers N` | `min(8, cpus//4)` | parallel render/collect processes |
| `--resume` / `--overwrite` | — | required when `--root` is non-empty (generator refuses otherwise); `--overwrite` deletes the root |
| `--adapter` | off | store state/action in course adapter units instead of radians — **leave off** unless you deploy through the adapter; eval has a matching `--adapter` flag |
| `--control-hz`, `--image-width/height` | 10, 480×360 | baked into the dataset; changing them breaks `--resume` compatibility |
| `--cube-color` / `--cube2-color` / `--target-color` | `42,96,171` / `69,129,214` / `202,50,60` | base colours for cube 1 (darker blue, as measured), cube 2 (lighter blue), target (ints 0–255) |
| `--color-hue-deg` / `--color-sat-jitter` / `--color-val-jitter` | `10` / `0.20` / `0.25` | per-episode HSV jitter around the base colours (see §1.1.1) |
| `--fixed-colors` | off | disable jitter: every episode uses the base colours exactly |

Rendering is CPU llvmpipe (~0.25 s/frame/camera), so collection takes
minutes per episode single-process; `--workers` parallelizes it. Only
successful stacks reach the dataset. Per-episode provenance (placements,
verifier metrics) lands in `<root>/stack_dataset_provenance.json` and planned
trajectories in `<root>/trajectories/episode_*.json` (used for expert GIF
replays, §4.3).

**How many episodes?** 10 is a smoke test only. Aim for ≥50; the current
dataset has 100.

#### 1.1.1 Colour randomization (cubes + target)

Each episode the cube/target geom colours (`model.geom_rgba`, set at runtime —
the XML is untouched) are sampled in **HSV** around the measured real colours.
The two real cubes are **different blues**: cube 1 (bottom of stack, first in
`--cubes`) is the darker `rgb(42,96,171)` you measured, cube 2 the slightly
lighter `rgb(69,129,214)` (derived from cube 1 in HSV: same hue, value ×1.25,
saturation ×0.90 — override with `--cube2-color` once you measure it), target
`rgb(202,50,60)`. Both cubes share **one** episode jitter draw (hue ±10°,
saturation ×U(0.8, 1.2), value ×U(0.75, 1.25) — common lighting), so cube 2 stays
lighter than cube 1 in every episode, plus a small independent per-cube jitter
(±3°, ±8%/±8%) so they are never pixel-identical. Jittering in HSV
(not per-channel RGB) keeps blue recognizably blue and red recognizably red
while covering dye, lighting, and exposure differences between sim and the
real camera — the policy must locate cubes/target by hue family, not by one
exact pixel colour. Sampled colours are logged per attempt
(`cube_rgb=[...] target_rgb=(...)`), recorded per episode in
`<root>/stack_dataset_provenance.json` (`colors`) and in each trajectory
JSON's meta (`cubes_rgb255`/`target_rgb255`, honoured by
`generate_stack_trajectory.py --replay`). Colour RNG derives from the task
seed independently of placements, so changing jitter never shifts the
placement sequence for a given `--seed`.

```bash
# defaults (real-centred jitter) — just run as before
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 50 --seed 0 --overwrite

# fixed real colours every episode
... --fixed-colors

# wider/narrower variation, or different centres (cube2 = lighter blue)
... --color-hue-deg 20 --color-val-jitter 0.4
... --cube-color 20,80,180 --cube2-color 40,110,210 --target-color 180,40,40 --fixed-colors

# reproduce the legacy pure scene colours exactly
... --cube-color 0,0,255 --cube2-color 0,0,255 --target-color 255,0,0 --fixed-colors
```

Note: the existing 100-episode dataset at `/mnt/e/lerobot/stack_task` was
generated with the legacy fixed pure blue/red, so it has **no colour
variation**. Regenerate (`--overwrite`) for a fully randomized dataset, or
`--resume` with a new `--seed` to append randomized episodes (old episodes
stay fixed-colour; per-episode `colors` in the provenance tells them apart).
Eval mirrors this: colours default to the fixed real bases; add
`--randomize-colors` for per-episode jittered eval (§3).

### 1.2 Verify before training

```bash
python sim/check_stack_dataset.py --root /mnt/e/lerobot/stack_task
```

Expected (abridged) for the current dataset:

```
info.json:   root=/mnt/e/lerobot/stack_task episodes=100 frames=46600 fps=10
episodes:    100  frames: 46600  fps: 10
robot_type:  so101_follower
tasks:       Stack the two blue cubes on the red target: place one cube on the target, then stack the second cube on top of it.
observation.state: shape=[6] dtype=float32
observation.images.main_cam: shape=[360, 480, 3] dtype=image
observation.images.wrist_cam: shape=[360, 480, 3] dtype=image
frames/episode: min=466 max=466 mean=466
units:       rad
OK: dataset is usable for training.
```

Exit codes: `0` usable; `2` empty **or still being generated** (episode
metadata flushes only when the generator finalizes — a mid-generation root
can otherwise trigger a confusing Hugging Face 401 for `local/...` repos;
wait for the generator to exit, then re-run); `1` other load error. The
checker also reports `units: adapter` if the data is not in radians — if so,
pass `--adapter` to the eval script, and never train/eval across a units
mismatch.

Current dataset facts: task string exactly
`Stack the two blue cubes on the red target: place one cube on the target, then stack the second cube on top of it.`
— keep this string identical everywhere (training data, eval `--task`, real
robot deployment), since the policy is conditioned on it.

## 2. Fine-tune SmolVLA

### 2.1 Flag adaptations for lerobot 0.6.2 (verified by parse test)

The model-card snippet does not run as-is on this version:

- `--policy.path=lerobot/smolvla_base` → **`--policy.pretrained_path=lerobot/smolvla_base`** (plus `--policy.type=smolvla`)
- `--policy.gradient_checkpointing=true` → **omit** (not a `SmolVLAConfig` field in 0.6.2; parse error)
- `--policy.push_to_hub=false --policy.repo_id=local/smolvla-so101-stack` → required, else validation aborts with "repo_id missing"

### 2.2 Launch

```bash
bash sim/train_smolvla_stack.sh                    # defaults: 5 epochs, batch 8
EPOCHS=10 bash sim/train_smolvla_stack.sh          # longer
STEPS=60000 bash sim/train_smolvla_stack.sh        # explicit step count
BATCH_SIZE=4 bash sim/train_smolvla_stack.sh       # if OOM
UNFREEZE_VISION=1 bash sim/train_smolvla_stack.sh  # train vision encoder too (slower, more VRAM)
bash sim/train_smolvla_stack.sh --policy.optimizer_lr=5e-5   # extra lerobot-train flags pass through
```

Environment variables understood by the launcher:

| Variable | Default | Meaning |
|---|---|---|
| `DATASET_ROOT` | `/mnt/e/lerobot/stack_task` | dataset root |
| `DATASET_REPO_ID` | `local/so101-stack-2cube` | must match generation repo-id |
| `OUTPUT_DIR` | `<repo>/outputs/smolvla_stack` | checkpoints + logs (keep off `/mnt/e` NTFS — faster and safer on the Linux filesystem) |
| `BATCH_SIZE` | `8` | per-step batch |
| `EPOCHS` | `5` | used only to derive `STEPS` (see §2.3) |
| `STEPS` | derived | explicit steps override `EPOCHS` |
| `POLICY_PATH` | `lerobot/smolvla_base` | base checkpoint (Hub id or local dir) |
| `UNFREEZE_VISION` | `0` | `1` adds `--policy.freeze_vision_encoder=false --policy.train_expert_only=false` |

The launcher runs the preflight checker first (aborts on an empty or
mid-generation dataset instead of failing deep inside training), then:

```bash
lerobot-train \
  --dataset.repo_id=local/so101-stack-2cube --dataset.root=/mnt/e/lerobot/stack_task \
  --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base \
  --policy.repo_id=local/smolvla-so101-stack --policy.push_to_hub=false \
  --policy.dtype=bfloat16 --policy.device=cuda \
  --policy.scheduler_warmup_steps=582 --policy.scheduler_decay_steps=29125 \
  --output_dir=outputs/smolvla_stack --job_name=smolvla_stack \
  --steps=29125 --batch_size=8 --num_workers=4 \
  --log_freq=50 --save_freq=2912 --seed=0
```

(values shown for the current 100-episode dataset at defaults). The first run
downloads `lerobot/smolvla_base` (~2 GB) to the HF cache; the
unauthenticated-request warning is harmless. Watch `step_s` in the log for
steady-state throughput (first steps include warmup).

### 2.3 Steps ↔ epochs

```
steps_per_epoch = ceil(total_frames / batch_size)
total_steps     = EPOCHS × steps_per_epoch
save_freq       = max(250, total_steps / 10)     # ~10 checkpoints per run
warmup          = max(100, total_steps / 50)
```

Worked example (current dataset, defaults): 46,600 frames, batch 8 →
5,825 steps/epoch → **5 epochs = 29,125 steps**, `save_freq=2912`,
`warmup=582`, and the cosine LR schedule decay is scaled to the full run
(`scheduler_decay_steps=steps`) so the LR actually decays — do not shorten
`--steps` without also scaling the scheduler (AGENT_GUIDE §7.5).

### 2.4 Checkpoints

```
outputs/smolvla_stack/checkpoints/
├── 002912/{pretrained_model,training_state}   # step 2912 (~0.5 epoch)
├── 005825/...
├── ...
├── 029125/...                                  # final step
└── last -> 029125                              # symlink to latest step
```

- Saving is **step-based, not epoch-based**: every `save_freq` steps plus
  the final step. Convert: `epoch ≈ step / steps_per_epoch`.
- `pretrained_model/` is the deployable policy (+ processors + `train_config.json`);
  `training_state/` holds optimizer/scheduler state for resuming.
- Evaluate several checkpoints in sim (§3), not just `last` — imitation
  policies often peak before the final step. Override cadence with
  `bash sim/train_smolvla_stack.sh --save_freq=1000`.

### 2.5 Resume an interrupted run

Checkpoints include optimizer state, so a stopped run can continue exactly:

```bash
lerobot-train \
  --config_path=outputs/smolvla_stack/checkpoints/002912/pretrained_model/train_config.json \
  --resume=true
```

(`--config_path` pointing at a checkpoint's `train_config.json` resolves the
checkpoint directory; remaining flags come from the saved config.) The run
that produced step 002912 was stopped with no process attached — resume it
this way, or start fresh with a new `OUTPUT_DIR`.

### 2.6 Memory knobs

- Default (frozen vision encoder, batch 8, bf16) is the safe 12 GB setting.
- OOM → `BATCH_SIZE=4` (steps/epoch and total steps recompute automatically).
- `UNFREEZE_VISION=1` usually helps task performance substantially
  (AGENT_GUIDE §7.6) but raises VRAM and step time; combine with batch 2–4
  first, confirm it fits, then scale up.

## 3. Evaluate

There is no `lerobot-eval` environment for this custom scene, so evaluation
is a closed-loop MuJoCo rollout (`sim/eval_stack_smolvla.py`) reusing the
generator's own scene, placement sampler, rendering, and stack verifier:

```bash
python sim/eval_stack_smolvla.py \
  --checkpoint outputs/smolvla_stack/checkpoints/last/pretrained_model \
  --episodes 20 --seed 900000 \
  --results-json outputs/smolvla_stack/eval_last.json
```

How it works: each episode samples a fresh randomized placement from
held-out seeds (`--seed + episode_index`; training used
`gen_seed * 1_000_003 + i`, so `--seed 900000` is disjoint), then at 10 Hz
renders both cameras, predicts action chunks via the policy processors,
clips to joint limits, and steps MuJoCo. **Success** = the verifier sees
both cubes stacked on the red target (rollout stops once the stack holds
for 1 s). `cube1_placed` is reported separately so partial progress (first
cube placed, second missed) is visible.

| Flag | Default | Effect |
|---|---|---|
| `--checkpoint` | required | `pretrained_model` dir (or Hub id). Must be a **fine-tuned** checkpoint — raw `lerobot/smolvla_base` fails with "All image features are missing" because it expects `camera1/2/3` feature names |
| `--episodes` | 20 | rollouts per eval |
| `--seed` | 900000 | held-out placement seed base; **use the same seed set for every checkpoint you compare** |
| `--max-steps` | 600 | 60 s cap at 10 Hz (expert episodes ≈46 s) |
| `--n-action-steps` | checkpoint value (50) | execute fewer chunk steps before replanning; try `10` if grasps look imprecise (tighter closed loop, slower inference) |
| `--cube-color` / `--cube2-color` / `--target-color` | `42,96,171` / `69,129,214` / `202,50,60` | fixed cube 1 (darker) / cube 2 (lighter) / target colours (the real measured colours by default); override to match a differently-coloured real setup |
| `--randomize-colors` (+ `--color-hue-deg/-sat-jitter/-val-jitter`) | off (fixed) | sample per-episode HSV-jittered colours (same distribution as generation) for a colour-robustness eval; sampled colours are recorded per episode in the results JSON |
| `--adapter` | off | only if the dataset was generated with `--adapter` |
| `--results-json` | — | summary + per-episode detail (success, offsets in mm, steps) |

Cost: rendering-bound at ~0.6 s/step, so a full episode is ~6 min —
start with `--episodes 10`. Exit code is 0 when the eval completes; judge by
the printed `success_rate`.

Comparing checkpoints fairly: same `--seed`, ≥10–20 episodes (success rate
on 10 episodes has ±15% noise), and record step + flags next to each
`eval_*.json`. A useful minimal table:

| Checkpoint | Steps | Epochs | n_action_steps | Success | Cube-1 only |
|---|---|---|---|---|---|
| `checkpoints/002912` | 2912 | 0.5 | 50 | … | … |
| `checkpoints/last` | 29125 | 5.0 | 50 | … | … |
| `checkpoints/last` | 29125 | 5.0 | 10 | … | … |

## 4. Visualize eval results

### 4.1 Rollout GIFs (policy POV)

```bash
python sim/eval_stack_smolvla.py \
  --checkpoint outputs/smolvla_stack/checkpoints/last/pretrained_model \
  --episodes 1 --seed 900000 \
  --save-gif-dir outputs/smolvla_stack/gifs --gif-cams both
```

One GIF per episode, named `epNNN_seed<seed>_success.gif` or `_fail.gif`
(e.g. the existing `outputs/smolvla_stack/gifs/ep000_seed900000_fail.gif`).
Capture reuses frames already rendered for inference — no extra render cost.

| Flag | Default | Effect |
|---|---|---|
| `--save-gif-dir DIR` | off | enables GIF capture |
| `--gif-cams main\|both` | `main` | `both` stitches wrist_cam beside main_cam (what the policy actually sees) |
| `--gif-every N` | `2` | one frame per N control steps; 2 @ 10 Hz = 0.2 s/frame, real-speed playback |
| `--gif-width` | `640` | GIF width px |

Sweep workflow: run `--episodes 10 --save-gif-dir ...`, open the
`_success` GIFs to confirm behavior, then open a `_fail` GIF and cross-check
its seed in the results JSON (`offsets_mm`, steps) to classify the failure
(grasp miss vs place miss vs stack knock-over). To re-record one known seed
at higher quality: `--seed <that seed> --episodes 1 --gif-every 1 --gif-width 960`.

### 4.2 Still frames

`--save-renders DIR` writes per-episode `epNNN_first.png` / `epNNN_final.png`
(main_cam) — quick before/after inspection without playing GIFs.

### 4.3 Expert reference GIFs (planner, not VLA)

For comparison footage of the expert that generated the training data:

```bash
python sim/generate_stack_trajectory.py --gif sim/scene/blender_export/stack.gif

# Replay a specific recorded training episode:
python sim/generate_stack_trajectory.py \
  --replay /mnt/e/lerobot/stack_task/trajectories/episode_0000.json \
  --gif sim/scene/blender_export/stack_ep0.gif
```

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Train/eval aborts: repo `local/...` not found (401) | Dataset root mid-generation or empty — metadata flushes only at generator exit. Wait for `generate_stack_dataset.py` to finish, run `sim/check_stack_dataset.py`, then retry |
| `Parquet magic bytes not found` reading dataset | Same as above: a parquet file is mid-write. Never train/read while generation is running |
| `All image features are missing` in eval | Checkpoint expects `camera1/2/3` (raw base model) — evaluate a fine-tuned checkpoint, whose config binds `main_cam`/`wrist_cam` |
| `The fields 'gradient_checkpointing' are not valid for SmolVLAConfig` | 0.6.2 has no such field for SmolVLA — omit the flag (§2.1) |
| `'repo_id' argument missing` at train start | Add `--policy.repo_id=... --policy.push_to_hub=false` (launcher already does) |
| CUDA OOM | `BATCH_SIZE=4` (or 2 with `UNFREEZE_VISION=1`); steps recompute automatically |
| Policy acts in wrong units / ignores sim | Train/eval units mismatch — check `units:` from the checker; use eval `--adapter` iff dataset was generated with `--adapter` |
| Policy trained in sim misses cubes/target on the real robot | Colour gap: the legacy dataset is fixed pure blue/red with no variation — regenerate/append with the default real-centred colour jitter (§1.1.1) and eval at the fixed real colours (`--cube-color/--cube2-color/--target-color`), or use eval `--randomize-colors` to measure colour robustness in sim first |
| Grasps imprecise but approach correct | Try eval `--n-action-steps 10`; if still poor, more training data/epochs before more tuning (§2.3, §1.1) |
| Jittery motion, closes gripper just beside cube | Executing the full 50-step chunk open-loop (5 s at 10 Hz) + per-chunk sampling noise. Use `--n-action-steps 10` or `--temporal-ensemble 5`, `--action-smoothing 0.6` (§7) |
| Policy grasps on training placements but not held-out | Coverage/generalization gap: append targeted data (§7: `--edge-bias`, `--grasp-duration-scale`), evaluate with `--train-placements` to confirm the split |
| Eval success 0% with sane-looking motion | Wrong `--task` string or swapped cameras; task must match training exactly (§1.2) |

## 6. Cheat sheet

```bash
source /home/ka-lina/lerobot/.venv/bin/activate

# Data (skip if already generated):
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 50 --seed 0 --overwrite
python sim/check_stack_dataset.py --root /mnt/e/lerobot/stack_task

# Train (defaults: 5 epochs, batch 8, checkpoints every ~2912 steps):
bash sim/train_smolvla_stack.sh
# Resume the stopped run instead:
lerobot-train --config_path=outputs/smolvla_stack/checkpoints/002912/pretrained_model/train_config.json --resume=true

# Evaluate + record:
python sim/eval_stack_smolvla.py \
  --checkpoint outputs/smolvla_stack/checkpoints/last/pretrained_model \
  --episodes 20 --seed 900000 \
  --results-json outputs/smolvla_stack/eval_last.json \
  --save-gif-dir outputs/smolvla_stack/gifs --gif-cams both
```

## 7. Grasp-precision fixes (jittery motion, missed grasps)

Symptom addressed: correct task sequence (cube 1 → target → cube 2 →
target) but constant jitter and gripper closing beside the cube.

**Diagnosis on the existing run2 checkpoint** (`sim/diag_policy.py`, offline
open-loop error vs expert actions on training episodes 0–1, 34 probes):

| Metric | Value | Reading |
|---|---|---|
| MAE @ horizon 0 | 0.011 rad (descend stage 0.007) | policy *did* learn grasps on training frames |
| MAE @ horizon 10 | 0.023 rad (0.018 with `--num-steps 20`) | error doubles within the executed chunk |
| chunk jitter mean \|Δpred\| | 0.0109 vs expert 0.0063 | predictions 1.7× jitterier than expert |
| executed chunk | `n_action_steps=50` = 5 s open-loop | no visual feedback through descend+grasp (2.5 s + 1.5 s) |

So this is primarily an **execution/chunking + generalization** problem,
not a broken pipeline. Also found: both earlier runs froze the vision
encoder, and run2 used batch 32 with the batch-8 LR (1e-4).

### 7.1 Eval-time fixes (no retraining — try these first on run2)

```bash
# tighter closed loop only:
python sim/eval_stack_smolvla.py --checkpoint outputs/smolvla_stack_run2/checkpoints/last/pretrained_model \
  --episodes 10 --seed 900000 --n-action-steps 10

# + temporal ensembling (average last K chunks covering each step) + EMA smoothing:
... --temporal-ensemble 5 --action-smoothing 0.6 --log-actions outputs/diag_actions

# step-1 split test: exact training placements/colours (grasp there but not
# held-out => coverage problem; miss there too => precision problem):
... --train-placements /mnt/e/lerobot/stack_task/stack_dataset_provenance.json \
    --episode-indices 0,1,2 --episodes 3 --n-action-steps 10

# offline numeric diagnostic (no rollout rendering):
.venv/bin/python sim/diag_policy.py \
  --checkpoint outputs/smolvla_stack_run2/checkpoints/last/pretrained_model \
  --episodes 0,1,2 --stride 10 --output-json outputs/diag_run2.json
# add --num-steps 20 to compare flow-matching steps on identical probes
```

Eval now warns when executing ≥30 steps open-loop, records per-episode
`cube_lifted` (did each cube leave the table?) and raw/executed jitter
stats, and `--log-actions DIR` saves action traces for jitter analysis.
Note temporal ensembling costs one policy inference per control step
(rendering still dominates in sim; on the real robot budget for it).

### 7.2 Targeted data (append; existing 100 episodes stay)

```bash
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 50 --seed 200 --resume \
    --grasp-duration-scale 1.6 --recovery-fraction 0.25 --edge-bias 0.3
python sim/check_stack_dataset.py --root /mnt/e/lerobot/stack_task
```

- `--grasp-duration-scale 1.6`: descend/grasp/lower/release stages run
  1.6× longer → ~28% more frames in the precision phases, slower close.
- `--recovery-fraction 0.25`: 25% of episodes start each grasp with a
  scripted miss (offset +x, default 40 mm — physics-verified to clear the
  cube; 20 mm pushes it ~25 mm and breaks the re-grasp), retreat, reopen,
  then grasp normally. Verified episodes only; `recovery` is recorded in
  the provenance. Limitation: clean-miss recovery only — a finger that
  *nudges* the cube is not re-targeted by the open-loop planner.
- `--edge-bias 0.3`: 30% of sampled target/cube coordinates are pushed
  into an outer 20% workspace band (the 5×5 grasp-coverage audit of the
  original 100 episodes showed empty edge cells).

Audit your own coverage any time from the provenance:
`settled_cube_m` / `stage_goals` give every grasp xy (and `colors`).

### 7.3 Retrain: GRASP_FIX preset

```bash
GRASP_FIX=1 bash sim/train_smolvla_stack.sh
# = UNFREEZE_VISION=1, BATCH_SIZE=4, EPOCHS=10, --policy.num_steps=20,
#   --policy.n_action_steps=10 (saved in checkpoint config), LR scaled by
#   batch (1e-4 @ batch 8 sqrt rule; explicit LR=/pass-through wins)
# -> outputs/smolvla_stack_graspfix/
# OOM with unfrozen vision? BATCH_SIZE=2 GRASP_FIX=1 bash sim/train_smolvla_stack.sh
```

Evaluate several checkpoints on the **same** seed set, three ways each:
default (uses saved `n_action_steps=10`), `--temporal-ensemble 5
--action-smoothing 0.6`, and record `success_rate` + `cube1_lifted_rate`
from the results JSON.

### 7.4 Fallback: ACT on the same data

```bash
bash sim/train_act_stack.sh            # 30 epochs, batch 32, chunk 50
python sim/eval_stack_smolvla.py \
  --checkpoint outputs/act_stack/checkpoints/last/pretrained_model \
  --episodes 20 --seed 900000
```

`sim/train_act_stack.sh` mirrors the SmolVLA launcher (preflight, derived
steps, pass-through flags). ACT-specifics: trained from scratch (ResNet-18
ImageNet backbone), `chunk_size=50`, built-in temporal ensembling
(`temporal_ensemble_coeff=0.01`, requires `n_action_steps=1` — the eval
script's `--temporal-ensemble` overrides it). The eval script selects the
policy class from the checkpoint config, so both checkpoint types above
evaluate with the same command. ACT step time at batch 32 is substantial;
checkpoints save every ~STEPS/10 — evaluate intermediate ones rather than
waiting for the final step.

## 8. ACT fine-tuning (detailed guide)

ACT (Action Chunking Transformer) trains **from scratch** with a ResNet-18
visual backbone (ImageNet-pretrained) and a transformer policy head.
Unlike SmolVLA fine-tuning, there is no VLM weight initialization — ACT
learns the entire vision→action mapping on your data. This makes it more
data-hungry but also more flexible for grasping tasks where the
pretrained SmolVLA features don't transfer well.

### 8.1 Why ACT for this task?

- **Built-in temporal ensembling** (ACT paper §3.4): with
  `temporal_ensemble_coeff > 0`, `select_action` averages overlapping
  action chunks across time steps, suppressing the per-chunk noise that
  causes SmolVLA's grasp jitter. The eval script's `--temporal-ensemble`
  provides a similar effect but ACT's is native and cheaper at inference
  (no extra forward passes).
- **Shorter default chunk (50 steps)** matches the grasp-phase duration
  (≈5 s at 10 Hz). SmolVLA's default 50 steps was a fine-tune inheritance;
  ACT's native 100-step chunk is 10 s, too coarse for the 2.5 s descend +
  1.5 s grasp window. Our preset overrides to 50.
- **Cleaner failure mode**: when ACT misses a grasp, the ensembled policy
  naturally re-plans rather than jittering in place — no recovery demos
  required (though they don't hurt).

### 8.2 Launch

```bash
# Default: 30 epochs, batch 32, chunk 50, temporal_ensemble_coeff=0.01
bash sim/train_act_stack.sh

# Longer run (more epochs is usually better for from-scratch):
EPOCHS=50 bash sim/train_act_stack.sh

# VRAM-limited (batch 16, 1e-5 LR scales with sqrt rule from 1e-5 @ batch 32):
BATCH_SIZE=16 bash sim/train_act_stack.sh

# Explicit step count (e.g. for a quick smoke test):
STEPS=60000 bash sim/train_act_stack.sh

# Disable built-in ensembling, use n_action_steps=10 instead (eval will
# use --temporal-ensemble or --n-action-steps as for SmolVLA):
ENSEMBLE_COEFF=off N_ACTION_STEPS=10 bash sim/train_act_stack.sh

# Custom output dir (keep multiple runs side-by-side):
OUTPUT_DIR=outputs/act_stack_run2 bash sim/train_act_stack.sh

# Pass-through flags to lerobot-train:
bash sim/train_act_stack.sh --policy.optimizer_lr=2e-5
```

**Environment variables:**

| Variable | Default | Meaning |
|---|---|---|
| `DATASET_ROOT` | `/mnt/e/lerobot/stack_task` | dataset root (same as SmolVLA) |
| `DATASET_REPO_ID` | `local/so101-stack-2cube` | must match generation |
| `OUTPUT_DIR` | `outputs/act_stack` | checkpoints + logs |
| `BATCH_SIZE` | `32` | per-step batch (ACT from-scratch needs larger batches than SmolVLA fine-tune) |
| `EPOCHS` | `30` | epochs (more is usually better) |
| `LR` | `1e-5` | optimizer LR (base for batch 32; scales with sqrt(batch/32)) |
| `CHUNK_SIZE` | `50` | prediction horizon (5 s @ 10 Hz) |
| `ENSEMBLE_COEFF` | `0.01` | ACT temporal ensembling coeff; `off` to disable, forces `N_ACTION_STEPS=10` |
| `N_ACTION_STEPS` | `1` (or `10` if `ENSEMBLE_COEFF=off`) | steps executed per replan |

### 8.3 Key differences from SmolVLA training

| Aspect | SmolVLA fine-tune | ACT from-scratch |
|---|---|---|
| **Vision init** | Frozen SigLIP (SmolVLM2) | ImageNet ResNet-18 |
| **Epochs needed** | 5–10 | 30–50+ |
| **Batch size** | 4–8 (frozen vis) / 2–4 (unfrozen) | 16–32 |
| **LR** | 1e-4 @ batch 8 → scaled | 1e-5 @ batch 32 → scaled |
| **Temporal ensembling** | Eval-time only (`--temporal-ensemble`) | Built-in (`temporal_ensemble_coeff`) + eval-time |
| **n_action_steps** | 10–20 (replan every 1–2 s) | 1 with ensembling, 10 without |
| **Data efficiency** | High (VLM prior) | Lower (needs more episodes) |
| **Grasp jitter** | High without fixes | Low with ensembling |
| **Step time (batch 32)** | ~0.5 s | ~10–15 s (from-scratch + larger net) |

### 8.4 ACT eval flags (same script, auto-detected)

The eval script `sim/eval_stack_smolvla.py` reads the checkpoint's
`config.json` to select SmolVLA vs ACT. For ACT checkpoints:

- Built-in temporal ensembling is **always on** (policy's
  `temporal_ensemble_coeff` controls it). No extra flags needed.
- To override with the uniform-chunk-averaging method:
  `--temporal-ensemble 5 --action-smoothing 0.6` (same as SmolVLA).
- If trained with `ENSEMBLE_COEFF=off` + `N_ACTION_STEPS=10`, the
  checkpoint's `n_action_steps=10` applies; use `--n-action-steps 10`
  or `--temporal-ensemble 5` in eval.
- `--num-steps` is ignored for ACT (no flow-matching).
- `--train-placements`, `--log-actions`, `--n-action-steps` work identically.

```bash
# Native ACT ensembling (default, no extra flags):
python sim/eval_stack_smolvla.py \
  --checkpoint outputs/act_stack/checkpoints/last/pretrained_model \
  --episodes 20 --seed 900000

# Override with uniform K-chunk averaging (same as SmolVLA):
... --temporal-ensemble 5 --action-smoothing 0.6
```

### 8.5 Recommended ACT workflow

1. **Start with current dataset (150 eps, including recovery)**: the
   recovery episodes + edge-biased sampling are more valuable for ACT
   (no VLM prior to lean on).
2. **Train 50 epochs, batch 32** (or 16 if OOM):
   ```bash
   EPOCHS=50 bash sim/train_act_stack.sh
   ```
   ~73k steps @ batch 32 ≈ 12–18 h on RTX 5070 (step time ~10–15 s).
3. **Evaluate multiple checkpoints** (not just `last`), same seed set:
   ```bash
   for ckpt in outputs/act_stack/checkpoints/*/pretrained_model; do
     python sim/eval_stack_smolvla.py --checkpoint "$ckpt" --episodes 15 --seed 900000
   done
   ```
   Log `success_rate` + `cube1_lifted_rate` per step.
4. **Compare against GRASP_FIX SmolVLA** on identical seeds. If ACT
   wins, switch; if SmolVLA catches up with more data/epochs, stay.
5. **If ACT still misses grasps**: add more targeted data (increase
   `--num-episodes`, raise `--recovery-fraction`, add a second seed
   batch) and retrain from scratch — ACT doesn't resume fine-tune style
   as cleanly (no pretrained weights to preserve).

### 8.6 Troubleshooting ACT

| Symptom | Cause / fix |
|---|---|
| `n_action_steps must be 1 when using temporal ensembling` | You passed `N_ACTION_STEPS > 1` with `ENSEMBLE_COEFF != off`. Use `ENSEMBLE_COEFF=off N_ACTION_STEPS=10` or keep default. |
| Training very slow (>15 s/step) | Normal for ACT from-scratch at batch 32. Reduce `BATCH_SIZE` if OOM, but don't expect <8 s/step on 12 GB. |
| Success rate flatlines at ~0% | Usually too few epochs. ACT from-scratch needs 30–50+ epochs on 150 eps. Check `cube1_lifted_rate` — if >0, the approach works, grasp just needs more data/epochs. |
| `temporal_ensemble_coeff` not in config | Old checkpoint from before the ACT preset. Regenerate with current `sim/train_act_stack.sh`. |
| Eval warns "executing ≥30 steps open-loop" | You trained with `ENSEMBLE_COEFF=off` but eval uses default (built-in ensembling). Use `--temporal-ensemble 5` in eval to match the intent. |
| Want to resume ACT mid-training | `lerobot-train --config_path outputs/act_stack/checkpoints/012345/pretrained_model/train_config.json --resume=true` works, but ACT doesn't benefit from "fine-tune resume" semantics like SmolVLA (no VLM weights to preserve). Fresh run with more epochs is usually simpler. |
