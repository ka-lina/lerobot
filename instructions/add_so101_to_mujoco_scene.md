# Adding the LeRobot SO-101 to the converted MuJoCo scene

The SO-101 follower (the URDF in `so101-pick-place/data/robot/`, pinned in
`so101-pick-place/sources.lock.json`) is added to the tabletop scene from
`sim/scene/blender_export/scene.xml` by `sim/add_so101_to_scene.py`. It
translates the URDF link/joint tree to MJCF (STLs, inertial, hinge joints,
position servos with the gains/effort limits from
`so101-pick-place/configs/default.json`), welds the base onto the tabletop,
and merges everything into a new scene file. The ManiSkill→MuJoCo assets and
the original `scene.xml` are untouched.

## Files

| File | Role |
|---|---|
| `sim/robot/so101/assets/*.stl` | Copied pinned STL meshes (self-contained) |
| `sim/robot/so101/so101.xml` | Standalone robot-only model (floor plane, base at origin) |
| `sim/scene/blender_export/scene_with_robot.xml` | **Tabletop scene + robot** (use this) |
| `sim/add_so101_to_scene.py` | Converter/merger (regenerates the two XMLs + assets) |
| `sim/run_with_robot.py` | Example: reset to home, step, render `main_cam`/`wrist_cam` |

Inputs it reads: the pinned URDF+STLs under `so101-pick-place/data/robot/`
(fetch once with the course `fetch`, see `so101-pick-place/README.md`), the
course `configs/default.json` (gains, effort limits, home pose, tool offset,
wrist camera), and `sim/scene/scene.json` (`groundplane_in_sim` tabletop
height, z = 0.279653).

## Regenerate / reposition

```bash
source /home/ka-lina/lerobot/.venv/bin/activate
.venv/bin/python sim/add_so101_to_scene.py                       # defaults below
.venv/bin/python sim/add_so101_to_scene.py --pos -0.32 -0.26 --yaw-deg -90
```

Defaults: base at `(-0.32, -0.26, tabletop)` (base bottom computed from the
STL bounds, +0.5 mm epsilon), yaw −90° so the arm reaches toward the camera
(robot +X → world −Y). Table footprint is x ∈ [-0.704, 0.211],
y ∈ [-0.639, -0.165]; keep the whole base footprint inside it. The base body
`so101_base` has no joint (welded); there is deliberately still no ground
plane, so objects fall off the table edges.

## Controlling it

Joint/actuator order (model order = LeRobot SO-101 order):

```
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
```

`data.ctrl` takes six absolute joint-position targets in **URDF radians**
(position servos, force-limited). Hardware LeRobot `<joint>.pos` values are
degrees in your calibrated frame: `rad = deg * pi/180`, minus your
calibration zero offset (sim zero = URDF zero). A `home` keyframe holds the
course home pose `[0, -0.7, 0.8, 0.5, 0, 0.8]`:

```python
import mujoco
from PIL import Image

model = mujoco.MjModel.from_xml_path("sim/scene/blender_export/scene_with_robot.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)   # home pose + ctrl
data.ctrl[:] = [0, -0.7, 0.8, 0.5, 0, 0.8]    # radians, order above
for _ in range(500):
    mujoco.mj_step(model, data)

tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")  # tool point, world m
print(data.qpos, data.site_xpos[tcp])

renderer = mujoco.Renderer(model, height=720, width=1280)
renderer.update_scene(data, camera="main_cam")   # or "wrist_cam" (on gripper_link)
Image.fromarray(renderer.render()).save("render.png")
```

Robot geoms use `contype=2, conaffinity=1`: they collide with the table and
objects (1/1) but not with each other (no self-collision jitter at joints).

## Gotchas baked into the converter (don't undo casually)

- **Integrator**: the merged scene switches `scene.xml`'s RK4 to
  `implicitfast`. RK4 limit-cycles with these stiff servos on the tiny link
  inertias (measured: wrist/gripper oscillation, no tracking).
- **Angle units**: `scene.xml` compiles with `angle="degree"`, so the merged
  robot's joint ranges/`ctrlrange` are emitted in degrees; the standalone
  `so101.xml` is radians. Runtime `qpos`/`ctrl` are always radians. Mixing
  this up clamps joints to ±2°.
- **Armature**: distal joints get reflected rotor inertia
  (`wrist_roll`/`gripper` 0.002); without it ω·dt > 1 at dt=0.002.
- **Finger collision**: fingers use fitted box pad colliders
  (`FINGER_COLLIDERS` in the converter); single convex hulls bridge the
  L-shaped brackets and shove cubes away on descent. Meshes remain visual.
  The moving pad is pre-rotated −0.32 rad about the jaw axis so its face is
  parallel to the fixed pad at the stall angle on a cube (tuned for the
  40 mm scene cube, grip ≈ 0.3 rad). Without it the moving face is ~19°
  off parallel at stall, catches only the cube's top edge, and wedge-squeezes
  the cube out during lift/transfer. Verified placing for 30/40/50 mm cubes
  at gripper force limits 0.25/0.5 N·m — the plateau is wide, but very
  different object widths will sit off-parallel again. The pad boxes are
  `group="2"` (collision-only): `sim/generate_trajectory.py` hides group 2 in
  its PNG/GIF renders so the tapered STL fingers show instead of the boxes;
  other scripts/viewers still display them unless they disable group 2.

## Verified (this machine, `.venv`, mujoco 4.1.0)

- FK vs `so101-pick-place` URDF kinematics: ≤ 3.4e-7 m TCP error, random q.
- Home/pan servo tracking: steady-state error ≤ 0.009 rad (gravity/kp).
- Course expert (IK in `so101_lab/`) picks up a 3 cm cube in the standalone
  model. Full pick-and-place of the 40 mm scene cube works with
  `sim/generate_trajectory.py` (default and `--gripper-force 0.25
  --grasp-z-offset -0.005` runs, and replaying older trajectory JSONs):
  cube ends on the target (dx ≈ −5 mm, dy ≈ +12 mm). The placed cube is
  yaw-rotated ~21° on the target because it aligns to the pads at grasp and
  rotates with the pan swing during transfer.
- `wrist_cam` at the home pose looks past the front table edge (black);
  raise/rotate the arm to use it over the table.
