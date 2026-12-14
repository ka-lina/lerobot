# `sim/generate_trajectory.py` — pick-and-place trajectory generation & execution

Plans a Cartesian pick-and-place for the SO-101 in the MuJoCo tabletop scene
(`scene_with_robot.xml`), solves IK against the MuJoCo model itself, saves the
result as a JSON joint trajectory, and can execute/replay it in simulation with
PNG renders and/or an animated GIF. This document describes how it works, the
fixes that made it able to grasp the **4 cm scene cube**, and command examples.

Related docs: `instructions/add_so101_to_mujoco_scene.md` (how the robot got
into the scene), `sim/add_so101_to_scene.py` (converter, finger colliders).

## Files involved

| File | Role |
|---|---|
| `sim/generate_trajectory.py` | This script: planning, IK, execution, rendering, verification |
| `sim/scene/blender_export/scene_with_robot.xml` | Default scene + robot (base at (−0.32, −0.26), yaw −90°). Contains `blue_cube` (40 mm, half-size 0.02, mass 0.05 kg, has a freejoint) and `red_target` (150×150×2 mm) |
| `sim/robot/so101/so101.xml` | Standalone robot-only model (same pads/fix; floor at z=0) |
| `so101-pick-place/configs/default.json` | Source of defaults: home pose, gripper open/closed angles, approach clearance, control rate |
| `sim/scene/blender_export/pick_place_trajectory.json` | Output trajectory (meta + waypoints), overwritten on each plan unless `--out` is given |
| `sim/scene/blender_export/pick_place_renders/` | Per-stage PNGs from executed runs (not written when `--gif` is used) |
| `sim/scene/blender_export/pick_place.gif` | Optional GIF of an execution |

Everything is simulation-only and **open-loop**: waypoints are precomputed from
the cube/target poses read at plan time and then played through MuJoCo's
position servos. There is no feedback or replanning during execution, so a
cube disturbed during grasping stays disturbed — grasp geometry has to be
right (see “The 4 cm cube” below).

## Command examples

Run from the repo root (`/home/ka-lina/lerobot`) in the project venv. Either
activate it or call its python directly:

```bash
source /home/ka-lina/lerobot/.venv/bin/activate
python sim/generate_trajectory.py --help
# equivalently, without activating:
# /home/ka-lina/lerobot/.venv/bin/python sim/generate_trajectory.py --help
```

### 1. Plan only (compute + save trajectory, nothing moves)

```bash
python sim/generate_trajectory.py --plan-only
```

### 2. Plan, execute, save stage renders + trajectory JSON

```bash
python sim/generate_trajectory.py
```

Writes per-stage `main_cam` PNGs (descend/grasp/lift/lower/release/settle) plus
a final `wrist_cam` PNG under `pick_place_renders/`, prints
`RESULT: cube is on the target` on success (exit code 0; 2 if verification
fails).

### 3. Plan, execute, and render a GIF (the usual way to watch a run)

```bash
python sim/generate_trajectory.py --gif sim/scene/blender_export/pick_place.gif
```

Bare `--gif` (no path) defaults to that same path
(`sim/generate_trajectory.py:438`). GIF defaults: capture every 2 control
steps (200 ms/frame at 10 Hz), 640 px wide, rendered from `main_cam` at
1280×720 and downscaled. When `--gif` is given, the per-stage PNGs are
skipped (the GIF frames replace them). Tunables: `--gif-every N`,
`--gif-width PX`.

```bash
python sim/generate_trajectory.py --gif /tmp/run.gif --gif-every 1 --gif-width 960
```

### 4. Your previously saved run settings

These were the non-default parameters in the earlier
`pick_place_trajectory.json` meta; with the fixes below, defaults also work,
and these still place successfully:

```bash
python sim/generate_trajectory.py \
    --gripper-force 0.25 --grasp-z-offset -0.005 \
    --gif sim/scene/blender_export/pick_place.gif
```

`--gripper-force` is a **runtime-only** override of the gripper actuator's
force limit (scene XML unchanged); it is recorded in the trajectory meta and
re-applied automatically on replay unless overridden again on the command line.

### 5. Replay a saved trajectory (no replanning)

```bash
python sim/generate_trajectory.py \
    --replay sim/scene/blender_export/pick_place_trajectory.json

# …and render that replay as a GIF:
python sim/generate_trajectory.py \
    --replay sim/scene/blender_export/pick_place_trajectory.json \
    --gif sim/scene/blender_export/pick_place.gif
```

Replay uses the saved home pose and (if present) saved gripper-force override
from the JSON meta, executes the saved waypoints in the **current** model, and
verifies the result. Trajectories saved before the pad fix replay correctly
with the fixed model (verified) — the arm plan did not change, only contact
geometry did.

### 6. Fast headless check (simulate, no images)

```bash
python sim/generate_trajectory.py --no-render --out /tmp/kilo/check.json
```

Use `--out` to avoid overwriting the saved trajectory while experimenting.

## How it works

### Defaults (`load_defaults`, `sim/generate_trajectory.py:58`)

Home pose, gripper open (0.8 rad) / closed (−0.02 rad), approach clearance
(0.06 m), and control rate (10 Hz) are read from
`so101-pick-place/configs/default.json` if present, with hardcoded fallbacks
if it is missing/unreadable. Command-line flags override them (table below).

### Scene loading (`ensure_dynamic_cube` :74, `Scene` :113)

- If the cube body has no joint, MuJoCo welds it to the world and it can never
  be picked up. The script then writes `scene_with_robot_dynamic.xml` next to
  the input (same directory, so mesh paths still resolve) with a `<freejoint>`
  inserted and the home keyframe `qpos` expanded to lead with the cube pose,
  and uses that copy (with a printed warning). The current
  `scene_with_robot.xml` already has the freejoint, so it is used as-is.
- Joints/actuators are addressed **by name** (`shoulder_pan, shoulder_lift,
  elbow_flex, wrist_flex, wrist_roll, gripper`), so `qpos` ordering in the XML
  does not matter. Joint limits come from the model; the `tcp` site (emitted
  by the converter on `gripper_link`) is required.
- Cube/target positions and half-sizes are read from the model — nothing is
  hardcoded — so moving them in the XML changes the plan automatically.

### Planning (`plan_trajectory` :266)

Stage sequence, mirroring the course expert in
`so101-pick-place/so101_lab/expert.py` (durations at `--duration-scale 1`):

| Stage | Goal | Gripper | Duration |
|---|---|---|---|
| approach | above grasp point (+clearance) | open | 3.0 s |
| descend | grasp point | open | 2.5 s |
| grasp | grasp point | closed | 1.5 s |
| lift | above grasp point | closed | 2.5 s |
| transfer | above place point | closed | 3.5 s |
| lower | place point | closed | 2.5 s |
| release | place point | open | 1.5 s |
| retreat | above place point | open | 2.5 s |
| settle | above place point | open | 2.0 s |

Key points:

- **Grasp point** = cube centre + `--grasp-z-offset` in z (default 0).
  **Place point** = target xy, z = target top + cube half-height −
  grasp-z-offset + `--place-extra` (default 0.002 m), so the cube centre ends
  one half-height above the target top face.
- **Grasp point for IK is the finger-pad gap centre**, not the TCP site:
  `measure_gap_offset` (:209) measures the midpoint of the two pad-geom
  centres relative to the `tcp` site in the site frame (currently
  ≈ [−0.0143, −0.0001, −0.0172] m, jaw open) and freezes it for the whole
  plan, so jaw closing doesn't make the arm chase the moving jaw. In `fk`
  (:190) the aimed point is `tcp + R·gap_offset` in xy but **tcp's own z** —
  aiming the 3D gap centre at the cube centre would drive the pads into the
  table; the pads grip the upper part of the cube faces.
- Between stage endpoints the script interpolates position, gripper angle,
  and tool approach axis (toward straight down, `DOWN = [0,0,−1]`) with a
  smoothstep (zero velocity/acceleration at stage ends), sampling at
  `--control-hz`.
- **IK** (:225) is bounded `scipy.least_squares` over the 5 arm joints,
  seeded at the previous sample's solution for continuity. Residuals:
  gap-point position error, 0.07 × tool-Z-axis error, 0.002 × distance to the
  seed, plus 0.02 × (`wrist_roll − roll_pref`) to keep the roll on the home
  branch (position + axis alone leave roll free; if it drifts ~90° the pads
  close along the transfer direction and the cube squeezes out sideways).
  If position error exceeds 2 mm it retries from 8 random seeds; if still
  failing it raises. A warning is printed if any joint step exceeds 0.35 rad.

### Output trajectory JSON

`{meta, waypoints}`: meta records the effective XML path, cube/target names
and positions, control rate, home pose, gripper force/angles, duration scale,
joint order, and per-stage goals; each waypoint is
`{t, stage, ctrl_rad[6], tcp_m}` in URDF radians at the control rate
(215 samples / 21.5 s at defaults).

### Execution (`execute` :353)

The robot settles at home (`--settle-s`, default 0.5 s — stepped once before
planning and again inside `execute`), then each waypoint's six joint targets
are written to the position-servo actuators and stepped for
`1/control_hz ÷ model timestep` physics substeps (50 at defaults: 10 Hz
control, 0.002 s timestep). Stage-end poses are printed; PNGs/GIF are
captured as described above. Rendering hides geom **group 2** (the finger pad
colliders — see rendering fix below), so the STL fingers show.

### Verification (`verify` :409)

Passes (exit 0) iff at the end: |dx|, |dy| ≤ (target half − cube half + 5 mm)
per axis and cube z is within 10 mm of its rest height on the target
(target top + cube half). Otherwise exit 2 with a “try …” hint. Note the hint
suggests slower motion first — for the 4 cm cube squeeze-out, slower was
actually worse (see below); the real fix was geometry.

## Command-line options

| Option | Default | Effect |
|---|---|---|
| `--xml` | `sim/scene/blender_export/scene_with_robot.xml` | Scene XML to load (converter output) |
| `--cube` / `--target` | `blue_cube` / `red_target` | Body names to grasp / place on |
| `--plan-only` | off | Compute + save trajectory only; do not simulate |
| `--replay JSON` | — | Execute a saved trajectory instead of planning |
| `--out` | `<xml dir>/pick_place_trajectory.json` | Trajectory JSON output path |
| `--no-render` | off | Skip stage PNGs (GIF capture is separate) |
| `--gif [PATH]` | off (bare flag: `sim/scene/blender_export/pick_place.gif`) | Also save a `main_cam` GIF of the execution |
| `--gif-every` | 2 | GIF frame every N control steps |
| `--gif-width` | 640 | GIF width in px |
| `--control-hz` | 10 (config) | Waypoint rate |
| `--clearance` | 0.06 m (config) | Approach height above grasp/place points |
| `--grasp-z-offset` | 0.0 | TCP z relative to cube centre at grasp |
| `--place-extra` | 0.002 m | Extra height above target top at placing |
| `--open-rad` / `--closed-rad` | 0.8 / −0.02 (config) | Gripper stage targets (URDF rad). Actual qpos stalls on the cube; see below |
| `--duration-scale` | 1.0 | Multiply all stage durations |
| `--roll-pref` | 0.0 | Preferred `wrist_roll` for IK (home branch) |
| `--gripper-force` | scene value (0.5 N·m) | Runtime-only gripper force-limit override |
| `--settle-s` | 0.5 | Home settle time before planning/executing |

## The 4 cm cube: problem and fixes

The scene cube is 40 mm (`scene_with_robot.xml:42`), wider than the 30 mm
course cube. With the original finger pads the cube **slipped/squeezed out of
the grasp during lift/transfer** even though descend and arm tracking were
clean. Instrumented replays (venv, saved trajectory) showed:

1. During `grasp`, the moving jaw contacted first, shoved the cube ~15 mm
   toward the fixed pad and yaw-rotated it −21° on the table. The gripper
   stalled at actual q ≈ 0.33 rad (target −0.02 rad; servo saturated at its
   force limit, ~5 N per pad, ~2–2.5 mm contact penetration).
2. At that stall angle the moving pad face was **19.1° off-parallel** to the
   fixed pad (its normal's z-component +0.328). Only the top edge of the
   moving pad touched the cube (contacts at cube-frame z ≈ +16…20 mm; fixed
   pad full face). The wedge component pushed the cube **downward with
   ≈1.3 N** (0.25 N·m ÷ 0.064 m/rad ≈ 3.9 N normal × 0.328) vs its 0.49 N
   weight.
3. During `lift` the cube slid down through the pinch (cube-to-TCP z
   +6.9 → −14.3 mm), pitched to −10°, contacts migrated to the top edge, and
   during `transfer` it rotated back and popped out entirely, landing beside
   the target. Contributors: the closing axis sits ~20° off the cube's face
   normal at this grasp (pan ≈ 0.311 rad), and the pad-face midpoint shifts
   ~10 mm toward the fixed pad as the jaw closes (the open-jaw gap centre the
   IK aims at is not the closed-jaw face midpoint).

### Fix 1 (gripping): pre-rotate the moving pad — `sim/add_so101_to_scene.py:60`

```python
"moving_jaw_so101_v1": ("moving_jaw_so101_v1_link", (-0.002, -0.064, 0.0195),
                        (0.006, 0.018, 0.0075), (0.987227, 0.0, 0.0, -0.159318)),
```

The quat rotates the moving pad **−0.32 rad about the jaw-link Z (gripper
axis)** so its face is parallel to the fixed pad at the stall angle (≈0.3 rad
for a 40 mm cube). The same quat is in both generated XMLs
(`moving_jaw_so101_v1_link_pad`; grep to confirm) and is emitted by the
converter at `sim/add_so101_to_scene.py:223`–`:234`. Retune for very different object
widths with `angle ≈ −(expected stall grip + 0.02)`.

Verified (instrumented replays + full script runs):

- Lift slip +6.9 → **+0.6…+2.3 mm** (was −14.3 mm), pitch ≤ ~2° (was −10°),
  stall q ≈ 0.29 (0.25 N·m) / 0.26–0.27 (0.5 N·m)
- Fresh default run, saved-params run, and replay of a pre-fix trajectory all
  end with `RESULT: cube is on the target` (dx ≈ −5 mm, dy ≈ +12 mm,
  z = rest height)
- Pre-rotations −16°…−20° edge cases and cube sizes 30/40/50 mm all placed in
  replay tests — the plateau is wide

Residual quirks (not fixed, not blocking): the grasp still shoves the cube
~13–15 mm toward the fixed pad and rotates it ~−21° while closing (the
~20° axis misalignment above), and the placed cube ends yaw-rotated ~21° on
the target (it rotates with the pan swing during transfer). Centre-on-target
verification passes; axis-aligned placement would need an additional
cube-yaw/`--roll-pref` alignment change.

**Regeneration caveat:** the converter now emits the quat (and group below),
but regenerating the *merged* scene from `scene.xml` drops the hand-added
`blue_cube`/`red_target` bodies (they are not in `scene.xml`). The current
`scene_with_robot.xml`/`so101.xml` were patched directly — if you regenerate,
re-add the cube/target (the script's `ensure_dynamic_cube` will restore a
missing freejoint into a `*_dynamic.xml` copy) and grep the effective XML for
`moving_jaw_so101_v1_link_pad` to confirm the quat is present. The trajectory
meta records which XML was actually used.

### Fix 2 (rendering): hide the pad boxes — group 2

The rigid pad boxes protrude past the tapered STL fingertips (e.g. fixed-pad
box x ∈ [−28,−8] mm vs mesh tip x ∈ [−18,…] mm in the link frame), so renders
showed crude slabs instead of the detailed fingers. The pads are now
`group="2"` in the converter (`sim/add_so101_to_scene.py:230`) and both XMLs,
and `generate_trajectory.py` hides group 2 in its PNG/GIF rendering
(`_render_option`, :332; used at :346 and :371). Group is visibility-only —
collision/physics are unchanged. Other tools (MuJoCo viewer,
`sim/run_with_robot.py`, etc.) still show the pads unless they disable
geom group 2; the STL finger meshes were always present underneath
(visual-only geoms, ~14k verts/28k faces each).

### Things that did *not* fix the slip (tested)

- `--duration-scale 2.0`: worse — cube squeezed out during lift itself
  (quasi-static wedge force, not transfer inertia)
- Gripper force 0.5 N·m (scene default) or 0.1 N·m: both slip (0.5 N·m more);
  force scales the wedge component too
- Pre-rotating the cube −21° to align with the pads: still slipped out in
  transfer (misalignment is secondary; the wedge tilt remains)
- Pad friction ×3, `condim` 4/6: worse — prevents the cube from rotating into
  alignment during grasp, jams/tumbles
- `--grasp-z-offset −0.008`: still dropped in transfer
- Trajectory knobs alone (`--open-rad`, `--closed-rad`, `--duration-scale`)
  cannot fix it: the stall angle is set by cube width vs face gap, and the
  saturated servo drives the wedge force regardless of where closing starts

## Troubleshooting

| Symptom | Likely cause / check |
|---|---|
| `IK failed for target … position error … mm` | Cube/target pose unreachable from the base placement (joint limits), or `--clearance`/`--grasp-z-offset` pushes the goal out of reach. Move cube/target in the XML or the base (converter `--pos/--yaw-deg`) |
| `missing arm joints` / `no 'tcp' site` / `cube/target bodies not found` | Wrong `--xml` (needs converter output with the six named joints and `tcp` site) or wrong `--cube`/`--target` names |
| Warning: cube had no joint, dynamic copy written | Cube body lacked a freejoint and was welded/static. Keep using the generated `scene_with_robot_dynamic.xml` (the script returns it automatically) or add the freejoint to the source XML |
| Cube slips in lift/transfer again | Check the *effective* XML (see `meta.xml` in the trajectory JSON, or the startup prints) actually contains the pad `quat` — stale pre-fix XML/dynamic copies won't have it. Also check a saved `gripper_force` in replay meta isn't being re-applied unintentionally |
| Cube knocked/rotated during grasp | Expected to a degree (~15 mm shove, ~21° rotation at this pan angle). Reduce with cube-yaw alignment or `--roll-pref`; widen `--open-rad` if pads clip the cube on descend |
| No GIF file | `--gif` requires execution — it is ignored with `--plan-only`. With `--replay` it renders the replay |
| No per-stage PNGs | By design when `--gif` is given, and with `--no-render` |
| `WARNING […] large joint step` | IK branch discontinuity between samples; try `--roll-pref`, or check the goal poses are reachable without a branch flip |
| Actual gripper qpos ≠ closed target during hold | Expected: the jaw stalls on the cube (~0.26–0.29 rad for 40 mm) and the force-limited servo saturates. Judge grasp quality by cube motion/contacts, not by qpos reaching −0.02 |
