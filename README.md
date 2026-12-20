# SO-101 in MuJoCo: expert trajectories, dataset generation, and SmolVLA fine-tuning

Для реальной руки SO-101: [установка, камеры и различия веток](instructions/robot-runtime-setup.md).
Ветки `act`, `smolvla` и `auto-real` содержат отдельные сценарии запуска.
Для двух новых моделей real44: [что изменено, где взять веса и как запускать](instructions/real44-model-comparison.md).

This repo is a personal workspace for training a LeRobot SO-101 follower in
simulation instead of (only) on real hardware. A ManiSkill/SAPIEN tabletop
scene (registered to a real camera photo) is converted to MuJoCo — ManiSkill
does not render reliably under WSL2/llvmpipe here, MuJoCo's CPU renderer does —
the SO-101 arm is inserted into that scene, and scripted Cartesian experts
plan pick-and-place / two-cube stacking trajectories in it. Those experts
generate randomized expert demonstrations as a LeRobot v3 dataset, which is
used to fine-tune SmolVLA (`lerobot/smolvla_base`); the trained policy is then
evaluated closed-loop in the same MuJoCo scene.

The long, verified how-tos live in [`instructions/`](instructions/) — this
README is the map and the short version. Start there for anything beyond the
examples below.

For real SO-101 planner collection, see [`instructions/auto-real.md`](instructions/auto-real.md).
The `auto-real` profile records physical teaching poses, plans smooth pick/place
and reset routes, and writes verified dual-camera LeRobot episodes for later
fine-tuning. Collection, training and deployment each have a separate config.

## Pipeline at a glance

```
sim/scene/scene.json + GLBs ──(manual Blender export)──► sim/convert_json_to_mujoco.py
    ──► sim/scene/blender_export/scene.xml
so101-pick-place/ (URDF + configs/default.json) ──► sim/add_so101_to_scene.py
    ──► sim/scene/blender_export/scene_with_robot.xml   (+ sim/robot/so101/so101.xml)
sim/generate_trajectory.py        single-cube pick-and-place expert (plan / execute / replay / GIF)
sim/generate_stack_trajectory.py  two-cube stacking expert (same machinery, per-level stack)
sim/generate_stack_dataset.py     randomized placements → verified LeRobot v3 episodes
sim/train_smolvla_stack.sh        fine-tune SmolVLA (lerobot-train, lerobot 0.6.2 flags)
sim/eval_stack_smolvla.py         closed-loop MuJoCo eval + rollout GIFs
```

## Repo layout

| Path | What |
|---|---|
| `lerobot/` | Upstream [huggingface/lerobot](https://github.com/huggingface/lerobot) as a **git submodule** (v0.6.2). SO-101 hardware support, dataset recording, training. Installed editable into `.venv` (see Installation). |
| `so101-pick-place/` | Local copy of the `so101-pick-place` module from [wingrune/multimodal-vla-course](https://github.com/wingrune/multimodal-vla-course) (see below). Source of the SO-101 URDF/meshes, `configs/default.json` (home pose, gripper angles, servo gains/effort limits, rad↔adapter transform), and the kinematics/expert/recording conventions the `sim/` scripts mirror. |
| `sim/` | All custom code: scene conversion, robot insertion, trajectory planners, dataset generator, training launcher, evaluator. |
| `sim/scene/`, `sim/robot/` | Converted scene XML/OBJs and the MJCF robot model. **Generated/local — gitignored**, regenerate as described under Usage. |
| `instructions/` | Long-form guides (indexed below). |
| `.venv/` | uv-managed Python 3.12 venv for everything. **Gitignored.** There is no `pip` binary in it — use `uv pip ...` or just run the scripts. |
| `data/`, `outputs/` | Local real-robot recordings (`data/record-test_*`) and training runs (`outputs/smolvla_stack/checkpoints/…`). **Gitignored.** The stacking dataset itself defaults to `/mnt/e/lerobot/stack_task` (WSL2 path on this machine; override with `--root` / `DATASET_ROOT`). |
| `SO-101/` | Local SO-101 reference material. **Gitignored.** |

### Where `so101-pick-place/` came from

```bash
git clone https://github.com/wingrune/multimodal-vla-course ../multimodal-vla-course
cp -r ../multimodal-vla-course/so101-pick-place .   # → ./so101-pick-place
```

It is **not** tracked by this repo (`.gitignore: so101-pick-place/`). Only
parts of it are used here, in this repo's `.venv`:

- `data/robot/Simulation/SO101/so101_new_calib.urdf` + STLs — translated to
  MJCF by `sim/add_so101_to_scene.py` (pinned in `so101-pick-place/sources.lock.json`;
  if missing, fetch the pinned assets per `so101-pick-place/README.md`).
- `configs/default.json` — home pose, gripper open/closed angles, approach
  clearance, control rate, servo stiffness/damping/effort limits.
- `so101_lab/kinematics.py`, `so101_lab/expert.py`, `so101_lab/recording.py` —
  conventions (multistart IK, approach→descend→grasp→lift→transfer→lower→
  release→retreat→settle staging, frame-*i*-observation-before-action-*i*
  timing). The `sim/` planners re-implement this against the MuJoCo model
  itself (IK on the `tcp` site); they do not import `so101_lab`.

The course module's own Isaac Sim/Docker workflow (`so101-pick-place/README.md`,
`Dockerfile`, `scripts/run.sh`) is **not** used in this workspace.

### Tracked vs local files

Tracked in git: `.gitmodules`, `instructions/`, the `lerobot` submodule
pointer, and `sim/*.py` / `sim/train_smolvla_stack.sh`. Everything else
(`.venv/`, `so101-pick-place/`, `SO-101/`, `sim/scene/`, `sim/robot/`,
`data/`, `outputs/`, `*.zip`, `*.png`, `*.glb`, `connections.txt`) is
gitignored local state — a fresh clone does **not** contain the scene XMLs,
robot meshes, datasets, or checkpoints. Regenerate them with the commands
below / in `instructions/`.

## Installation

Tested on this machine: Python 3.12.9, lerobot 0.6.2, mujoco 4.1.0,
numpy 2.2.6, scipy 1.18.1, Pillow 12.3.0, RTX 5070 12 GB for training.
Simulation/rendering is CPU (llvmpipe) and slow (~0.25 s/frame/camera);
the GPU is only needed for SmolVLA training.

```bash
git clone <this-repo> lerobot-workspace   # or work in an existing checkout
cd lerobot-workspace
git submodule update --init               # brings in lerobot/

# 1. Python 3.12 venv (uv) + system ffmpeg, per the LeRobot install docs:
#    https://huggingface.co/docs/lerobot/main/en/installation
uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
sudo apt install ffmpeg

# 2. LeRobot (editable, from the submodule) — robot workflows, training, all:
uv pip install -e "./lerobot[core_scripts]"   # recording, replaying, calibrate
uv pip install -e "./lerobot[training]"       # training policies
uv pip install -e "./lerobot[all]"            # everything (supersedes the two lines above)

# 3. MuJoCo, into the same venv (no pip binary in a uv venv — use uv pip):
uv pip install mujoco
```

Verify the environment:

```bash
source .venv/bin/activate
python -c "import mujoco, lerobot; print(mujoco.__version__, lerobot.__version__)"
# 4.1.0 0.6.2
```

If you also need the `so101-pick-place` robot assets, copy the module as
shown above and fetch its pinned files (see `so101-pick-place/README.md`);
you need at least `data/robot/…/so101_new_calib.urdf` + STLs and
`configs/default.json` for `sim/add_so101_to_scene.py`.

Blender (5.3.1 here) is only needed if you re-export the scene meshes by
hand — see [`instructions/convert_maniskill_scene_to_mujoco.md`](instructions/convert_maniskill_scene_to_mujoco.md).

## Usage

All commands run from the repo root, in the venv (or call
`.venv/bin/python …` directly — no activation needed).
Joint order everywhere: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
wrist_roll, gripper`, in URDF **radians** (`data.ctrl` / dataset state+action),
unless a dataset was generated with `--adapter`.

### 0. Regenerate the scene + robot (only if the XMLs are missing)

```bash
# scene.xml from scene.json + manually exported OBJs (Blender step is manual):
python sim/convert_json_to_mujoco.py
python sim/mujoco_save_png.py --xml sim/scene/blender_export/scene.xml

# robot-only model + scene_with_robot.xml (base at (-0.32, -0.26), yaw -90°):
python sim/add_so101_to_scene.py

# smoke test: home pose, optional pan, renders main_cam/wrist_cam PNGs:
python sim/run_with_robot.py --pan-deg 40 --seconds 2
```

Details: [`instructions/convert_maniskill_scene_to_mujoco.md`](instructions/convert_maniskill_scene_to_mujoco.md),
[`instructions/add_so101_to_mujoco_scene.md`](instructions/add_so101_to_mujoco_scene.md).

### 1. Single-cube pick-and-place expert

```bash
python sim/generate_trajectory.py --plan-only          # compute + save JSON, nothing moves
python sim/generate_trajectory.py --gif sim/scene/blender_export/pick_place.gif
python sim/generate_trajectory.py \                    # replay a saved plan (no replanning)
    --replay sim/scene/blender_export/pick_place_trajectory.json
python sim/generate_trajectory.py --no-render --out /tmp/check.json   # fast headless check
```

Details (including the 4 cm-cube grasp/render fixes): [`instructions/generate_trajectory.md`](instructions/generate_trajectory.md).

### 2. Two-cube stacking expert

```bash
python sim/generate_stack_trajectory.py --plan-only
python sim/generate_stack_trajectory.py --gif sim/scene/blender_export/stack.gif
python sim/generate_stack_trajectory.py \
    --replay sim/scene/blender_export/stack_trajectory.json
```

Details: [`instructions/generate_stack_trajectory.md`](instructions/generate_stack_trajectory.md).

### 3. End-to-end: dataset → fine-tune SmolVLA → evaluate

```bash
source .venv/bin/activate

# 3a. Randomized expert dataset (only verifier-passing stacks are kept).
#     --root defaults are machine-specific scripts-wise; pass it explicitly.
python sim/generate_stack_dataset.py --root /mnt/e/lerobot/stack_task \
    --num-episodes 50 --seed 0 --overwrite        # fresh; drop --overwrite + use --resume to append
python sim/check_stack_dataset.py --root /mnt/e/lerobot/stack_task

# 3b. Fine-tune lerobot/smolvla_base (defaults: 5 epochs, batch 8, ~10 checkpoints).
#     Env knobs: EPOCHS / STEPS / BATCH_SIZE / UNFREEZE_VISION / DATASET_ROOT / OUTPUT_DIR
bash sim/train_smolvla_stack.sh

# 3c. Closed-loop eval in MuJoCo (held-out seeds) + optional rollout GIFs
python sim/eval_stack_smolvla.py \
    --checkpoint outputs/smolvla_stack/checkpoints/last/pretrained_model \
    --episodes 20 --seed 900000 \
    --results-json outputs/smolvla_stack/eval_last.json \
    --save-gif-dir outputs/smolvla_stack/gifs --gif-cams both
```

Details (colour randomization, lerobot 0.6.2 flag adaptations, checkpoint
resume, memory knobs, troubleshooting): [`instructions/fine-tune.md`](instructions/fine-tune.md).

### 4. Real-hardware workflows

Recording, calibration, and replay on a physical robot use the upstream
LeRobot commands from the submodule (installed by `[core_scripts]`/`[all]`):
`lerobot-calibrate`, `lerobot-record`, `lerobot-replay`, `lerobot-setup-motors`,
etc. — see the [LeRobot docs](https://huggingface.co/docs/lerobot/main/en/installation).
Note the unit difference: hardware `<joint>.pos` is degrees in your calibrated
frame; sim/dataset values are URDF radians (sim zero = URDF zero).

## Long-form instructions (`instructions/`)

| Doc | Covers |
|---|---|
| [`instructions/convert_maniskill_scene_to_mujoco.md`](instructions/convert_maniskill_scene_to_mujoco.md) | ManiSkill/GLB scene → MuJoCo `scene.xml`: manual Blender OBJ export, `sim/convert_json_to_mujoco.py`, camera/coordinate-frame conversion, verification renders. |
| [`instructions/add_so101_to_mujoco_scene.md`](instructions/add_so101_to_mujoco_scene.md) | Adding the SO-101 (URDF→MJCF, servos from `so101-pick-place/configs/default.json`) to the scene; controlling it via `data.ctrl`; integrator/angle-unit/finger-collider gotchas. |
| [`instructions/generate_trajectory.md`](instructions/generate_trajectory.md) | `sim/generate_trajectory.py`: single-cube Cartesian planner + MuJoCo IK, execution/replay/GIFs, all CLI options, the 4 cm-cube grasp fixes. |
| [`instructions/generate_stack_trajectory.md`](instructions/generate_stack_trajectory.md) | `sim/generate_stack_trajectory.py`: two-cube stacking planner, scene derivation, CLI options, the `wrist_flex` limit note. |
| [`instructions/fine-tune.md`](instructions/fine-tune.md) | End-to-end SmolVLA fine-tuning: dataset generation (incl. HSV colour randomization), `sim/train_smolvla_stack.sh`, closed-loop eval/GIFs, troubleshooting cheat sheet. |

## Gotchas worth knowing before you start

- **Keep the task string identical everywhere** (dataset, eval `--task`, real
  robot): `Stack the two blue cubes on the red target: place one cube on the
  target, then stack the second cube on top of it.` The policy is conditioned on it.
- **Radians vs adapter units:** datasets are raw URDF radians by default.
  `--adapter` (dataset gen) / `--adapter` (eval) switch to the course adapter
  units from `so101-pick-place/configs/default.json`. Never train/eval across
  a mismatch — `sim/check_stack_dataset.py` prints the detected units.
- **Don't train while generation is running:** episode metadata/parquet only
  flush when `generate_stack_dataset.py` exits; a mid-generation root looks
  like a Hub 401 error for `local/…` repos.
- **Evaluate several checkpoints**, not just `last` — imitation policies often
  peak before the final step. Use the same held-out `--seed` set for every
  checkpoint you compare.
- **Rendering is the bottleneck** in sim (CPU llvmpipe, minutes/episode).
  Use `--workers` in dataset generation, `--plan-only`/`--no-render` for fast
  checks, and start evals with `--episodes 10`.
- Scene XMLs live under `sim/scene/blender_export/` (`scene.xml`,
  `scene_with_robot.xml`, derived `scene_with_robot_2cubes.xml`); older
  experiments are archived under `sim/archive/` and `sim/scene/archive/` —
  don't treat those as the pipeline.

## References

- LeRobot: <https://github.com/huggingface/lerobot> ·
  install docs: <https://huggingface.co/docs/lerobot/main/en/installation>
- Course module this workspace borrows kinematics/robot/config from:
  <https://github.com/wingrune/multimodal-vla-course> (`so101-pick-place/`)
- Base policy: <https://huggingface.co/lerobot/smolvla_base>
- MuJoCo: <https://mujoco.readthedocs.io>
