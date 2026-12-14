# `sim/generate_stack_trajectory.py` — two-cube stacking trajectory generation & execution

Plans a Cartesian pick-and-place **stack** for the SO-101 in the MuJoCo
tabletop scene: the first blue 4 cm cube is placed on the red target, then
the second blue 4 cm cube is placed exactly on top of the first. It solves IK
against the MuJoCo model itself, saves the result as a JSON joint trajectory,
and can execute/replay it with PNG renders and/or an animated GIF.

This is the two-cube sibling of `sim/generate_trajectory.py` (single cube,
untouched). Everything shared with it — pad-gap-centre IK aiming, the 4 cm
cube grasp fix (pre-rotated moving pad), group-2 render hiding, open-loop
execution model — is documented once in
`instructions/generate_trajectory.md` and not repeated here; this document
covers only what stacking adds or changes. Read that doc first if any of
“pad-gap centre”, “stall angle”, or “group 2” are unfamiliar.

Related docs: `instructions/generate_trajectory.md` (single-cube script,
grasp/render fixes), `instructions/add_so101_to_mujoco_scene.md` (how the
robot got into the scene).

## Files involved

| File | Role |
|---|---|
| `sim/generate_stack_trajectory.py` | This script: two-cube scene derivation, stacking planner, IK, execution, rendering, verification |
| `sim/scene/blender_export/scene_with_robot.xml` | Default input scene + robot (base at (−0.32, −0.26), yaw −90°). Contains **one** cube (`blue_cube`, 40 mm) and `red_target` (150×150×2 mm) |
| `sim/scene/blender_export/scene_with_robot_2cubes.xml` | Derived two-cube scene written by this script (see below); regenerated from the input on every run |
| `so101-pick-place/configs/default.json` | Source of defaults: home pose, gripper open/closed angles, approach clearance, control rate (shared with the single-cube script) |
| `sim/scene/blender_export/stack_trajectory.json` | Output trajectory (meta + waypoints), overwritten on each plan unless `--out` is given |
| `sim/scene/blender_export/stack_renders/` | Per-stage PNGs from executed runs (not written when `--gif` is used) |
| `sim/scene/blender_export/stack.gif` | Optional GIF of an execution (default path for a bare `--gif`) |

## Command examples

Run from the repo root (`/home/ka-lina/lerobot`) in the project venv:

```bash
source /home/ka-lina/lerobot/.venv/bin/activate
python sim/generate_stack_trajectory.py --help
# equivalently, without activating:
# /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_trajectory.py --help
```

### 1. Plan only (compute + save trajectory, nothing moves)

```bash
python sim/generate_stack_trajectory.py --plan-only
```

465 samples / 46.5 s at defaults. Watch for IK failures here first — a plan
that cannot be solved tool-down fails fast, before any simulation.

### 2. Plan, execute, save stage renders + trajectory JSON

```bash
python sim/generate_stack_trajectory.py
```

Writes per-stage `main_cam` PNGs (both cubes' descend/grasp/lift/lower/
release/settle stages) plus a final `wrist_cam` PNG under `stack_renders/`,
prints `RESULT: all cubes stacked on the target` on success (exit code 0;
2 if verification fails).

### 3. Plan, execute, and render a GIF (the usual way to watch a run)

```bash
python sim/generate_stack_trajectory.py --gif sim/scene/blender_export/stack.gif
```

Bare `--gif` (no path) defaults to that same path. GIF defaults match the
single-cube script: every 2 control steps (200 ms/frame at 10 Hz), 640 px
wide, from `main_cam`. When `--gif` is given, the per-stage PNGs are skipped.
Tunables: `--gif-every N`, `--gif-width PX`.

### 4. Your own two-cube scene / cube names / pick order

```bash
python sim/generate_stack_trajectory.py \
    --xml sim/scene/blender_export/my_2cube_scene.xml \
    --cubes blue_cube,blue_cube_2
```

`--cubes` is a comma-separated list in **placement order**: first listed =
bottom of the stack, second listed = top (N ≥ 1 works; the stack logic is
per-level). If the XML already contains all listed cubes as dynamic bodies,
it is used as-is.

### 5. Replay a saved trajectory (no replanning)

```bash
python sim/generate_stack_trajectory.py \
    --replay sim/scene/blender_export/stack_trajectory.json
```

Replay re-applies the saved home pose and gripper-force override from the
JSON meta. **Caveat:** cube names/positions are *not* restored from meta —
replay builds the scene from the current `--xml`/`--cubes`, so pass the same
flags you planned with if you used a custom scene.

### 6. Fast headless check (simulate, no images)

```bash
python sim/generate_stack_trajectory.py --no-render --out /tmp/kilo/check.json
```

Use `--out` to avoid overwriting the saved trajectory while experimenting.

## How it works

### Two-cube scene (`ensure_cube_scene`, `sim/generate_stack_trajectory.py:138`)

A body without a joint is welded to the world in MuJoCo and can never be
picked up. If any listed cube is missing or static:

- Missing cubes are **cloned from the first cube's body block** (same geom,
  so the same 40 mm size; freejoint/geom names renamed) and inserted right
  after it. The clone's start position is `--second-cube-pos` if given, else
  `cube1_pos + --second-cube-offset` (default `(-0.09, 0, 0)` =
  (−0.47, −0.48, 0.299653) in the stock scene; see the `wrist_flex` note
  below for why west, and why not toward the base).
- Static cubes get a `<freejoint name="<cube>_free"/>` inserted.
- The home keyframe `qpos` is rebuilt as `[cube poses in body order, arm]`
  (qpos order follows body order; arm joints trail in this scene, and
  `reset_home` also sets every cube/arm qpos explicitly).
- The result is written to `scene_with_robot_2cubes.xml` next to the input
  (same directory, so relative mesh paths resolve; the input is never
  modified), then reloaded and validated: every cube must have a freejoint,
  and keyframe-vs-body position drift is reported.

If all cubes are already present and dynamic, the input XML is used
unchanged and nothing is written. **Regeneration caveat:** the derived
`_2cubes.xml` is rebuilt from the input on every run, so after regenerating
`scene_with_robot.xml` just re-run this script — or add the second cube to
your source XML and pass it with `--xml`.

### Planning (`plan_trajectory` :404)

Per cube, in `--cubes` order (durations at `--duration-scale 1`):

| Stage | Goal | Gripper | Duration |
|---|---|---|---|
| transit (cube ≥ 2 only) | above this cube's grasp, at safe height | open | 3.0 s |
| approach | above grasp point (+clearance) | open | 3.0 s |
| descend | grasp point | open | 2.5 s |
| grasp | grasp point | closed | 1.5 s |
| lift | carry point (grasp xy, carry z) | closed | 2.5 s |
| transfer | above place point (place xy, carry z) | closed | 3.5 s |
| lower | place point | closed | 2.5 s (3.5 s above level 0) |
| release | place point | open | 1.5 s (2.0 s above level 0) |
| retreat | above place point (carry z) | open | 2.5 s |
| settle (between cubes 1.0 s; final 2.0 s) | above place point | open | — |

Stage names are prefixed per cube (`c1_approach`, `c2_lower`, …); render
capture in `execute` keys on the suffix after the last underscore. Key points:

- **Place point per level:** `support_top` starts at the target top face and
  grows by each placed cube's full height. Cube *i*'s place z =
  `support_top + cube_half_z − grasp_z_offset + place_extra` (same convention
  as the single-cube script), xy = target centre. Level 0 is therefore
  identical to the single-cube plan; level 1 places one cube-height higher.
- **Carry height** (:425): `max(grasp_z + clearance, place_z + carry_margin)`
  with `--carry-margin` default 0.02 m. Lift is vertical at the grasp xy,
  transfer is horizontal at carry z, lower is vertical — the held cube is
  clear of its neighbour and of the stack before any lateral motion.
  (`place_z + clearance` like the single-cube script would put cube 2's
  carry at 0.404 m, which is unreachable tool-down; see below.)
- **Transit between cubes** (:439): empty gripper moves from the previous
  cube's above-place point to above the next grasp at
  `max(prev carry, this carry, above-grasp) + --transit-extra` (default
  extra 0). Finger tips sit ~10 mm below tcp, so even at carry height the
  transit clears the placed stack (top ≈ 0.322 m) and the waiting cube.
- Interpolation, smoothstep, pad-gap-centre aiming, and tool-down axis
  blending are identical to the single-cube script (`fk` :321,
  `measure_gap_offset` :340). Cube start poses are read after the home
  settle when executing (a `NOTE` is printed if a cube settles >3 mm from
  its authored pose, and planning uses the settled pose).

### IK (`Scene.ik` :356)

Same bounded `least_squares` over the 5 arm joints, chained seed, home
`wrist_roll` branch preference as the single-cube script, with two
robustness tweaks:

- Multistart retries use 16 random seeds (was 8).
- If still above the 2 mm tolerance but ≤ 4 mm after all attempts, the best
  solution is accepted with a `WARNING: IK target … accepted at … mm`
  print instead of aborting. Grasp/place points chained from neighbours
  converge to ≪1 mm when reachable; the fallback only absorbs marginal
  mid-transit points. Above 4 mm it still raises.

### Output trajectory JSON

`{meta, waypoints}` like the single-cube script, with meta extended:
`cubes: [{name, start_m}]` (placement order), `place_extra`,
`second_cube_pos`, `second_cube_offset`; per-stage goals in `meta` carry
`cube` and `level` fields, and each waypoint adds a `cube` field.
465 samples / 46.5 s at defaults (both cubes).

### Execution (`execute` :526)

Identical mechanics to the single-cube script (settle, 10 Hz control →
50 physics substeps of 0.002 s, group-2-hidden rendering). Differences:
both cubes' start/max-z are tracked and printed at every stage end, stage
PNGs/GIF capture keys on the stage-name suffix (`*_descend`, …), and renders
go to `stack_renders/` (the single-cube `pick_place_renders/` is untouched).

### Verification (`verify` :588)

Passes (exit 0) iff for every cube: its z is within 10 mm of its expected
rest height (target top + heights of cubes below + own half-height), **and**
cube 1 is on the target (|dx|, |dy| ≤ target half − cube half + 5 mm per
axis) while each higher cube's centre is within `--stack-tol` (default
12 mm) planar offset of the cube below it. `--stack-tol` only widens the
pass check; placement precision comes from the plan/execution, not the tol.

## The `wrist_flex` limit: why the defaults look like this

Stacking forces tool-down poses higher and closer-in than single pick-and-
place, and `wrist_flex` (limit ±95° = 1.658 rad) binds before reach does —
measured with chained-IK scans against this scene (home-roll branch):

- Cube 2's carry at `place_z + clearance` = 0.404 m over the target is
  **unreachable tool-down** (best ≈4.4 mm error, wrist saturated). Hence
  `--carry-margin 0.02`: the held cube only needs its bottom ~20 mm above
  the stack top (0.322 m) during transfer.
- A second cube close to the base, e.g. at (−0.38, −0.39), fails mid-transit
  (error grows 2 mm → 27 mm toward the transit endpoint, wrist pinned at
  1.66): closer-in ⇒ more folded elbow ⇒ more `wrist_flex` needed to keep
  the tool down. The default cloned spot (−0.47, −0.48) — same row as
  cube 1/target, farther out — solves the whole cube-2 sequence (transit →
  descend → lift → transfer → lower) at 0.00 mm worst error, reusing the
  proven target-row corridor. Its carry wrist angle is 1.63 rad, near but
  inside the limit.
- Raising `--transit-extra` or `--clearance` pushes back toward the limit;
  if IK then fails mid-transit, lower them or move the cube start farther
  from the base (`--second-cube-pos`), not closer.

## Command-line options

| Option | Default | Effect |
|---|---|---|
| `--xml` | `sim/scene/blender_export/scene_with_robot.xml` | Scene XML to load (one-cube input is auto-upgraded, see above) |
| `--cubes` | `blue_cube,blue_cube_2` | Cube body names, comma separated, in placement order (first = bottom of stack) |
| `--second-cube-pos` | — | Absolute start `X,Y,Z` for an auto-cloned 2nd cube (overrides `--second-cube-offset`) |
| `--second-cube-offset` | `-0.09,0,0` | Start offset of an auto-cloned 2nd cube rel. to cube 1 |
| `--target` | `red_target` | Target body name |
| `--plan-only` | off | Compute + save trajectory only; do not simulate |
| `--replay JSON` | — | Execute a saved trajectory instead of planning |
| `--out` | `<xml dir>/stack_trajectory.json` | Trajectory JSON output path |
| `--no-render` | off | Skip stage PNGs (GIF capture is separate) |
| `--gif [PATH]` | off (bare flag: `sim/scene/blender_export/stack.gif`) | Also save a `main_cam` GIF of the execution |
| `--gif-every` | 2 | GIF frame every N control steps |
| `--gif-width` | 640 | GIF width in px |
| `--control-hz` | 10 (config) | Waypoint rate |
| `--clearance` | 0.06 m (config) | Approach height above grasp point |
| `--carry-margin` | 0.02 m | Carry height above the place point (when that exceeds grasp+clearance) |
| `--transit-extra` | 0.0 m | Extra height of the empty-gripper transit between cubes (keep small; see `wrist_flex` note) |
| `--grasp-z-offset` | 0.0 | TCP z relative to cube centre at grasp |
| `--place-extra` | 0.002 m | Extra height above the support top at placing |
| `--stack-tol` | 0.012 m | Max planar offset between stacked cubes for verification to pass |
| `--open-rad` / `--closed-rad` | 0.8 / −0.02 (config) | Gripper stage targets (URDF rad); actual qpos stalls on the cube (see single-cube doc) |
| `--duration-scale` | 1.0 | Multiply all stage durations |
| `--roll-pref` | 0.0 | Preferred `wrist_roll` for IK (home branch) |
| `--gripper-force` | scene value (0.5 N·m) | Runtime-only gripper force-limit override |
| `--settle-s` | 0.5 | Home settle time before planning/executing |

## Verified (this machine, `.venv`)

- `--plan-only`, execution, and `--replay` of the saved JSON all succeed
  (exit 0) at defaults; replay reproduces the executed result exactly.
- Execution end state: cube1 (−0.38,−0.48,0.2996) → (−0.246,−0.4699,0.3015)
  (on target, dx −6.0 mm / dy +10.1 mm vs centre, rest z 0.3017 expected);
  cube2 (−0.47,−0.48,0.2996) → (−0.2505,−0.4708,0.3414) (4.6 mm planar
  offset vs cube below, rest z 0.3417 expected). Stage renders in
  `stack_renders/` show cube 1 placed with cube 2 waiting, then the stack.
- Cube-1 stage goals match the proven single-cube trajectory's joint
  targets (e.g. grasp q `[0.3111, −0.103, 0.6036, 1.0702, 0, …]`), as
  expected since level 0 is the same plan.
- Inherited quirks from the single-cube doc still apply: grasp shoves the
  cube ~13–15 mm and yaw-rotates it ~21° (closing-axis misalignment at this
  pan angle), so placed cubes end yaw-rotated; planar centre checks pass
  regardless. Stacking amplifies the consequence — cube 2 is placed at the
  *target centre*, not on cube 1's achieved (offset/yawed) pose, since the
  plan is open-loop. The 12 mm stack tolerance absorbs the observed
  ~5 mm placement scatter; if cube-1 placement scatter grows, fix cube-1
  grasp alignment first (single-cube doc), not `--stack-tol`.

## Troubleshooting

| Symptom | Likely cause / check |
|---|---|
| `IK failed for target …` during `c2_transit`/`c2_lift`/`c2_transfer` | `wrist_flex` limit at high tool-down points (see above). Lower `--carry-margin`/`--transit-extra`/`--clearance`, or move the cube-2 start farther from the base with `--second-cube-pos` |
| `WARNING: IK target … accepted at … mm` | Marginal mid-path point near a joint limit; acceptable if execution verifies. Persistent warnings at grasp/place points mean the pose is effectively unreachable |
| Second cube appears somewhere unexpected | Auto-clone position: `--second-cube-pos` wins over `--second-cube-offset` (rel. cube 1). Note the derived scene is regenerated from `--xml` each run |
| `first cube body … not found` | `--cubes` first entry must exist in `--xml` (cloning needs a source cube). Check names against the XML bodies |
| Cube 2 knocks cube 1 (or cube 1 knocks cube 2 at grasp) | Start cubes too close: faces need ≥ ~40–50 mm gap for the open fingers. Increase separation via `--second-cube-offset`/`--second-cube-pos` along a reachable row |
| Stack topples at `c2_lower`/`c2_release` | Placement scatter + yaw inherited from grasp (see Verified). Try `--duration-scale 1.5`, slightly larger `--place-extra`, or `--grasp-z-offset` tuning from the single-cube doc |
| `verify` fails on stack offset but cubes look stacked | Check the printed per-cube offsets vs `--stack-tol`; tol is a check, not a control gain — improve placement (above) rather than widening it |
| Replay behaves differently / wrong cubes | Replay uses current `--xml`/`--cubes`, not meta cube names. Pass the same scene flags used at plan time |
| No GIF / no PNGs | `--gif` needs execution (ignored with `--plan-only`); per-stage PNGs are skipped by design when `--gif` is given, and with `--no-render` |
| Stale `_2cubes` scene after regenerating the base scene | Re-run this script (it re-derives the file from `--xml`), or supply your own two-cube XML with `--xml` |
