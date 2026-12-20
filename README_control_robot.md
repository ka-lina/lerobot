# Safe ACT Policy Deployment on Real Robot

This directory contains `control_robot.py` - a comprehensive script for deploying a trained ACT policy (LeRobot checkpoint) on a real SO-101 robot for the cube-stacking task.

## ⚠️ SAFETY FIRST

**READ THIS BEFORE RUNNING:**

1. **PHYSICAL E-STOP REQUIRED**: A hardware emergency stop button MUST be wired to cut motor power independently of software. Test it before every session.

2. **SOFTWARE E-STOP IS SECONDARY**: The spacebar E-stop in this script is a convenience, not a replacement for physical E-stop.

3. **DEFAULT IS DRY_RUN**: The script defaults to `--mode dry_run` which logs actions but NEVER sends commands to the robot. Use this to validate everything first.

4. **NEVER RUN UNVERIFIED**: Always verify joint limits, home pose, camera feeds, and policy loading in dry-run mode before attempting scaled or full execution.

5. **CONFIRMATION REQUIRED**: Both `scaled` and `full` modes require `--i-understand-risk` flag AND an interactive Enter prompt.

## Quick Start

```bash
# 1. Activate environment
source /home/ka-lina/lerobot/.venv/bin/activate

# 2. Copy and edit config
cp configs/example.yaml configs/my_robot.yaml
# Edit configs/my_robot.yaml - REPLACE ALL "REPLACE_ME" VALUES

# 3. Dry run (safe - no robot commands)
python control_robot.py --config configs/my_robot.yaml --mode dry_run

# 4. Scaled execution (reduced speed)
python control_robot.py --config configs/my_robot.yaml --mode scaled --action-scale 0.3 --i-understand-risk

# 5. Full execution (full speed - DANGEROUS)
python control_robot.py --config configs/my_robot.yaml --mode full --i-understand-risk
```

## Configuration

All settings are in a YAML config file. See `configs/example.yaml` for a template with all required fields marked `REPLACE_ME`.

### Required Config Sections

| Section | Description |
|---------|-------------|
| `robot` | Robot type, port, home pose, joint limits, velocities, gripper range, calibration_dir |
| `cameras` | Camera configs - names MUST match training keys (`main_cam`, `wrist_cam`) |
| `camera_preprocess` | **NEW** - Frame preprocessing: crop, resize, undistort, color/range conversion |
| `policy` | Checkpoint path, device, inference parameters |
| `safety` | Workspace bounds, action delta limits, timeouts, E-stop key |
| `episode` | Max steps per episode, number of episodes |
| `logging` | Log directory, video/parquet saving |
| `control_hz` | **Must match training FPS** (10Hz for this task) |
| `mode` | `dry_run` (default), `scaled`, or `full` |
| `action_scale` | For `scaled` mode: multiplier in (0, 1] |
| `task_string` | **Must match training exactly** |

### Critical Values That Must Match Training

| Parameter | Training Value | Where to Find |
|-----------|----------------|---------------|
| `control_hz` | 10 | Dataset `info.json` fps |
| Camera names | `main_cam`, `wrist_cam` | Dataset features |
| Camera resolution | 480×360 | Dataset features |
| Action space | `joint_position` | Policy config |
| Action units | `rad` | Policy config |
| Task string | Exact string | Dataset `info.json` |
| Joint order | shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper | Robot config |
| Camera preprocess | crop_then_resize (160,0,960,720) → 480×360 | `camera_preprocess` config |
| Undistort | `none` (sim) or `opencv` (real) | **Must match training** |
| Color order | RGB or BGR | **Must match training** |
| Value range | uint8_0_255 / float32_0_1 / float32_neg1_1 / imagenet_norm | **Must match training** |

## Camera Preprocessing

The policy expects 480×360 images, but the LifeCam captures at 1280×720 (16:9 vs 4:3 aspect ratio).
The `camera_preprocess` config section handles the transformation:

```yaml
camera_preprocess:
  source_width: 1280          # Native camera resolution
  source_height: 720
  target_width: 480           # Policy input resolution (must match training)
  target_height: 360
  aspect_strategy: crop_then_resize  # Only supported strategy
  crop_x0: 160                # Crop rect in source/undistorted coordinates
  crop_y0: 0
  crop_w: 960
  crop_h: 720
  undistort: "none"           # "none" | "opencv" — MUST match training
  calibration_path: "lifecam.json"  # Required if undistort == "opencv"
  resize_interpolation: "INTER_AREA"
  target_color_order: "RGB"   # "RGB" | "BGR" — MUST match training
  target_value_range: "float32_0_1"  # "uint8_0_255" | "float32_0_1" | "float32_neg1_1" | "imagenet_norm"
  imagenet_mean: [0.485, 0.456, 0.406]
  imagenet_std:  [0.229, 0.224, 0.225]
```

### Pipeline Order (CRITICAL - must match training)

1. **Read raw frame** at 1280×720
2. **Undistort** (if `undistort: "opencv"`) — applied to FULL frame before crop
3. **Crop** to 960×720 (centered, full height) — removes 25% horizontal FOV
4. **Resize** 960×720 → 480×360 (scale 0.5, no distortion)
5. **Color order** conversion
6. **Value range** conversion (e.g., [0,255] → [0,1] float32)

**Undistortion must match training**: If training used sim images (no distortion), set `undistort: "none"`. If training used real camera frames with undistortion, set `undistort: "opencv"` and provide `calibration_path`.

**All config keys are required** — `REPLACE_ME` values will cause startup failure.

## Modes

### `dry_run` (Default, Safe)
- Full pipeline runs: observation → inference → safety checks → logging
- **No commands sent to robot**
- Use for: validating config, checking observation shapes, verifying policy loads, measuring latency
- Supports `--replay-obs` for fully offline testing with recorded dataset

### `scaled` (Reduced Speed)
- Actions executed with `action_scale` multiplier (e.g., 0.3 = 30% speed)
- If robot supports velocity scaling, applies to motor speed too
- Requires: `--i-understand-risk` + Enter prompt
- Use for: first physical tests, slow approach verification

### `full` (Full Speed)
- Actions executed at 1.0 scale
- Requires: `--i-understand-risk` + Enter prompt
- **Only use after successful scaled runs**

## CLI Reference

```bash
python control_robot.py \
  --config configs/my_robot.yaml \
  --mode dry_run|scaled|full \
  --num-episodes 1 \
  --max-steps 300 \
  --action-scale 0.3 \
  --i-understand-risk \
  --log-dir logs/run_$(date +%Y%m%d_%H%M%S) \
  --replay-obs /path/to/dataset \
  --check-only \
  --auto-home \
  --auto-home-anywhere
```

| Argument | Description |
|----------|-------------|
| `--config` | **Required** Path to YAML config file |
| `--mode` | Execution mode (default: `dry_run`) |
| `--num-episodes` | Override episodes from config |
| `--max-steps` | Override max steps from config |
| `--action-scale` | Override action_scale for `scaled` mode |
| `--i-understand-risk` | **Required** for `scaled`/`full` modes |
| `--log-dir` | Override log directory |
| `--replay-obs` | Offline mode: read observations from dataset instead of cameras |
| `--check-only` | Run startup checks only, exit |
| `--auto-home` | Auto-move to home pose at startup (USE WITH CAUTION) |
| `--auto-home-anywhere` | Slow joint-space move from any configured pose; requires clear-path confirmation and does not check collisions |

## Startup Sequence

The script performs these checks before entering the control loop:

1. **Config validation** - All required keys present (including `camera_preprocess` section)
2. **Safety banner** - Prints mode, robot, cameras, limits, preprocessing config
3. **Mode confirmation** - Interactive prompt for `scaled`/`full`
4. **Policy load** - Loads checkpoint, verifies action dim, obs keys, shapes
5. **Robot connect** - Connects to SO-101, reads initial state
6. **Home pose verify** - Checks robot at `home_pose` within tolerance (default 5°)
7. **Gripper verify** - Checks gripper at open position
8. **Camera verify** - Captures raw frames, checks non-black, correct shape (1280×720), dtype
9. **Preprocessing verify** - Creates `startup_preprocess_check_<cam>.png` showing raw | crop | preprocessed panels; user MUST inspect before first episode
10. **Dummy inference** - Runs one inference on preprocessed frames, logs latency, verifies < timeout
11. **E-stop listener** - Starts keyboard listener (spacebar by default)
12. **Control loop** - Enters main loop at `control_hz`

If any check fails, script exits with error. **No robot movement occurs without explicit confirmation.**

### Startup Preprocess Check Image

The `--check-only` flag (or normal startup) writes `logs/startup_preprocess_check_main_cam.png` and `logs/startup_preprocess_check_wrist_cam.png` showing three panels:
- **Left**: Raw frame (1280×720) with red crop rectangle
- **Middle**: Cropped frame (960×720)
- **Right**: Final preprocessed frame (480×360) in target color/range

**User MUST inspect these images** before running real episodes to verify:
- Crop rectangle is positioned correctly
- No distortion in resized image
- Colors look correct (not swapped)
- Brightness/contrast matches training data

## Safety Measures Implemented

| Measure | Description |
|---------|-------------|
| **Joint limit clamp** | Every action clamped to `joint_limits` before send |
| **Action delta clamp** | Scales delta vector proportionally if per-joint delta exceeds `max_action_delta` |
| **Velocity limit** | Converts delta to velocity (delta × control_hz), clamps to `max_joint_velocity` |
| **Workspace bounds** | Optional EE-space bounds checking (requires FK) |
| **Inference timeout** | Aborts if policy inference exceeds `inference_timeout_s` |
| **Camera freshness** | Rejects observations with frames older than `camera_stale_timeout_s` |
| **Loop overrun handling** | Logs overruns, aborts after `max_loop_overruns` consecutive |
| **Software E-stop** | Spacebar (configurable) triggers hold + open gripper + exit |
| **Physical E-stop reminder** | Printed at startup, documented in banner |
| **Cleanup on exception** | `try/finally` ensures hold + open gripper + disconnect on any error |
| **No silent normalization** | Uses checkpoint's exact preprocessor/postprocessor |
| **No silent defaults** | All config values required, no guessing |

## Logging

Each episode creates a directory: `logs/episode_XXXX/`

| File | Description |
|------|-------------|
| `episode.parquet` | Structured step data (if `save_parquet=true`) |
| `main_cam.mp4` | Main camera video (if `save_video=true`) |
| `wrist_cam.mp4` | Wrist camera video (if `save_video=true`) |

### Parquet Columns

| Column | Description |
|--------|-------------|
| `step` | Step index within episode |
| `episode` | Episode index |
| `timestamp` | Wall clock time |
| `obs_keys` | List of observation keys |
| `raw_action` | Normalized action from policy (chunk) |
| `denormalized_action` | After unnormalization |
| `clamped_action` | After all safety clamps |
| `prev_action` | Previous step's clamped action |
| `latency_inference_ms` | Policy inference time |
| `latency_loop_ms` | Full loop iteration time |
| `safety_flags` | List of triggered safety flags |
| `mode` | Execution mode |
| `action_scale` | Scale factor |
| `joint_state` | Actual robot state after send |

### Safety Flags

| Flag | Meaning |
|------|---------|
| `joint_clamped` | Action hit joint limits |
| `delta_clamped` | Action delta exceeded `max_action_delta` |
| `velocity_clamped` | Implied velocity exceeded `max_joint_velocity` |
| `workspace_clamped` | Action outside workspace bounds |
| `loop_overrun` | Loop iteration exceeded `1/control_hz` |
| `camera_stale:<name>` | Camera frame too old |
| `inference_timeout` | Policy inference too slow |

## Offline Validation (`--replay-obs`)

Test the full pipeline without any hardware:

```bash
python control_robot.py \
  --config configs/my_robot.yaml \
  --mode dry_run \
  --replay-obs /mnt/e/lerobot/stack_task \
  --num-episodes 2 \
  --max-steps 50
```

This reads observations from a LeRobot dataset instead of live cameras/robot. Useful for:
- Verifying observation building matches training
- Checking policy loads and runs correctly
- Measuring inference latency
- Validating safety clamps on real data

## Calibration & Home Pose

### Finding Home Pose

1. Physically move robot to a safe "home" position (arm up, gripper open)
2. Run a quick script to read joint positions:
```python
from lerobot.robots.so_follower.so_follower import SO101Follower
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

config = SOFollowerRobotConfig(port="/dev/ttyUSB0", id="so101", cameras={}, use_degrees=False)
robot = SO101Follower(config)
robot.connect(calibrate=False)
obs = robot.get_observation()
print({k: v for k, v in obs.items() if k.endswith('.pos')})
robot.disconnect()
```
3. Copy values to `home_pose` in config (in RADIANS)

### Joint Limits

For STS3215 motors in degree mode, typical limits:
- shoulder_pan: [-180°, 180°] → [-3.14, 3.14] rad
- shoulder_lift: [-115°, 30°] → [-2.0, 0.5] rad
- elbow_flex: [-30°, 180°] → [-0.5, 3.14] rad
- wrist_flex: [-180°, 180°] → [-3.14, 3.14] rad
- wrist_roll: [-180°, 180°] → [-3.14, 3.14] rad
- gripper: [0, 100] (raw units, 0=open, 100=close)

**Measure your specific robot's limits** - these are examples.

### Max Joint Velocity

Conservative defaults for SO-101:
- All arm joints: ~3.14 rad/s (180°/s)
- Gripper: ~50 raw units/s

Adjust based on your motor specs and safety requirements.

## Troubleshooting

### "Config validation failed: Missing required config keys"
Fill in all `REPLACE_ME` values in your config YAML.

### "Robot not at home pose!"
Manually move robot to the `home_pose` position before starting. The script will not auto-move unless `--auto-home` is used (not recommended for first runs).

### "Camera X: frame appears black"
Check camera connection, index/serial, and lighting. Verify camera works with `cv2.VideoCapture` directly.

### "Inference timeout"
Policy inference taking longer than `inference_timeout_s`. Try:
- Reduce model size / use smaller checkpoint
- Use `device: "cuda"` if GPU available
- Increase `inference_timeout_s` in config

### "Action delta clamped" every step
`max_action_delta` too conservative. Increase values or check if `control_hz` matches training.

### "Missing observation key: observation.images.main_cam"
Camera name in config must exactly match training: `main_cam` and `wrist_cam`.

### "Shape mismatch for observation.images.main_cam"
Camera resolution in config must match training: 480×360 (width×height).

### "Camera preprocess validation failed"
- `crop_x0 + crop_w > source_width` or similar: Crop rectangle exceeds source bounds
- `crop_w / crop_h` doesn't match `target_w / target_h`: Aspect ratio mismatch (>1%)
- `undistort: REPLACE_ME` or `target_color_order: REPLACE_ME`: All `camera_preprocess` keys required
- `calibration_path` missing when `undistort: "opencv"`: Provide path to `lifecam.json`

### "Startup preprocess check image looks wrong"
- **Crop rectangle in wrong place**: Check `crop_x0`, `crop_y0` — canonical is (160, 0) for centered crop
- **Image distorted (stretched/squashed)**: Crop aspect doesn't match target 4:3; verify `crop_w / crop_h = 4/3`
- **Colors swapped (red/blue)**: Wrong `target_color_order` — must match training exactly
- **Too dark/bright/washed out**: Wrong `target_value_range` — must match training normalization
- **Black borders or missing content**: Crop rectangle may be wrong; compare `startup_preprocess_check_*.png` with expected

### "Policy loads but actions look wrong"
- Verify `task_string` matches training exactly
- Check normalization stats loaded correctly (policy_preprocessor.json + safetensors)
- Verify action space is `joint_position` and units `rad`
- Check `camera_preprocess` settings match training (color order, value range, undistort)
- Inspect `startup_preprocess_check_*.png` — if preprocessed image doesn't look like training data, policy will fail

## Calibration

### Robot Calibration

The SO-101 follower uses motor calibration files to map raw motor positions to joint angles. The script uses LeRobot's default calibration location:

```
~/.cache/huggingface/lerobot/calibration/robots/so_follower/{robot_id}.json
```

Where `robot_id` is the `id` field in your config (default: `so101`).

**If your calibration file has a different name** (e.g., `my_awesome_follower_arm.json`), you have two options:

1. **Rename the file** to match your robot ID:
   ```bash
   cp ~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json \
      ~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101.json
   ```

2. **Specify a custom calibration directory** in config:
   ```yaml
   robot:
     calibration_dir: "/path/to/your/calibration/directory"
     id: "so101"  # Still used as filename within that directory
   ```

The calibration file should contain motor calibration data (homing offsets, direction, etc.) for all 6 motors.

### Camera Calibration & Preprocessing

The `lifecam.json` file contains camera intrinsic parameters (K matrix, distortion coefficients) for the LifeCam at 1280×720 resolution:

```json
{
  "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "distortion": [k1, k2, p1, p2, k3],
  "size_wh": [1280, 720]
}
```

**Important notes:**

- The policy was trained on 480×360 images (from the simulation dataset)
- The camera calibration is for 1280×720 (different resolution and aspect ratio: 16:9 vs 4:3)
- The preprocessing pipeline (`camera_preprocess.py`) handles:
  1. **Undistortion** (if `undistort: "opencv"`) — applied to FULL 1280×720 frame before crop
  2. **Crop** to 960×720 (centered, full height) — converts 16:9 → 4:3
  3. **Resize** 960×720 → 480×360 (scale 0.5, no distortion)
  4. **Color order** and **value range** conversion
- Intrinsics are automatically rescaled through the same geometric chain for any downstream use
- **Undistortion must match training**: If training used sim images (no distortion), set `undistort: "none"`. If training used real camera frames with undistortion, set `undistort: "opencv"` and provide `calibration_path: "lifecam.json"`.

The `calibration_file` field in the `cameras` section is deprecated; use `camera_preprocess.calibration_path` instead.

## Files

```
control_robot.py          # Main deployment script
camera_preprocess.py      # Camera preprocessing pipeline (crop, resize, undistort, color/range)
configs/
  example.yaml            # Template config with REPLACE_ME placeholders
README_control_robot.md   # This file
```

## Checkpoint Compatibility

This script is designed for ACT checkpoints trained with LeRobot 0.6.2+ that include:
- `config.json` - Policy configuration
- `policy_preprocessor.json` + `policy_preprocessor_step_3_normalizer_processor.safetensors` - Input normalization
- `policy_postprocessor.json` + `policy_postprocessor_step_0_unnormalizer_processor.safetensors` - Output unnormalization
- `model.safetensors` - Model weights

The script uses LeRobot's `load_pretrained_policy_processors` to load the exact pre/post processors from the checkpoint, ensuring normalization matches training exactly.

## License

Part of LeRobot project. See LICENSE in repository root.
