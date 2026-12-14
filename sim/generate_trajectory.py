"""Generate (and optionally execute) a pick-and-place trajectory for the SO-101.

The robot added by ``sim/add_so101_to_scene.py`` is driven by six absolute
joint-position targets in URDF radians (model order: ``shoulder_pan,
shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper``).  This script
plans that trajectory in Cartesian space and solves IK against the MuJoCo
model itself (the ``tcp`` site), so the base placement / yaw baked into
``scene_with_robot.xml`` is honoured automatically -- no separate URDF frame
bookkeeping.  The stage sequence mirrors the privileged expert in
``so101-pick-place/so101_lab/expert.py``:

    approach -> descend -> grasp -> lift -> transfer -> lower -> release
    -> retreat -> settle

Trajectory generation (plan only, nothing moves)::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_trajectory.py --plan-only

Generate and execute it in the scene (blue cube -> red target), saving
``pick_place_trajectory.json`` next to the scene XML and renders under
``pick_place_renders/``::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_trajectory.py \
        --gif sim/scene/blender_export/pick_place.gif

Replay a previously saved trajectory::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_trajectory.py \
        --replay sim/scene/blender_export/pick_place_trajectory.json

Useful tunables if the cube is knocked or squeezes out: ``--open-rad``
(wider gripper opening), ``--grasp-z-offset`` (TCP height relative to the
cube centre), ``--duration-scale`` (slower = gentler), ``--place-extra``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XML = ROOT / "sim/scene/blender_export/scene_with_robot.xml"
DEFAULT_CONFIG = ROOT / "so101-pick-place/configs/default.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")
HOME_FALLBACK = np.array([0.0, -0.7, 0.8, 0.5, 0.0, 0.8])
DOWN = np.array([0.0, 0.0, -1.0])  # desired tool approach (site +Z) when grasping


def load_defaults() -> dict:
    """Gripper/home/expert defaults from the pinned course config, if present."""
    d = {"home": HOME_FALLBACK.copy(), "open_rad": 0.8, "closed_rad": -0.02,
         "clearance": 0.06, "control_hz": 10}
    try:
        cfg = json.loads(DEFAULT_CONFIG.read_text())
        d["home"] = np.array(cfg["robot"]["home_rad"], dtype=float)
        d["open_rad"] = float(cfg["robot"]["open_rad"])
        d["closed_rad"] = float(cfg["robot"]["closed_rad"])
        d["clearance"] = float(cfg["expert"]["clearance"])
        d["control_hz"] = int(cfg["control_hz"])
    except Exception:
        pass
    return d


def ensure_dynamic_cube(xml_path: Path, cube_name: str) -> Path:
    """Return an XML path in which the cube body is dynamic (has a freejoint).

    A body without a joint is welded to the world in MuJoCo, so a cube added
    as a bare ``<body>`` can never be picked up.  If the joint is missing,
    write ``scene_with_robot_dynamic.xml`` next to the input (same directory,
    so the relative mesh paths still resolve) with a freejoint inserted and
    the home keyframe ``qpos`` expanded to lead with the cube pose -- qpos
    order follows body order, and the arm follows the cube in this scene.
    """
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_name)
    if cid < 0:
        raise ValueError(f"body '{cube_name}' not found in {xml_path}")
    jntnum = int(model.body_jntnum[cid]) if hasattr(model, "body_jntnum") else 0
    if jntnum > 0:
        return xml_path

    text = xml_path.read_text()
    m = re.search(rf'(<body[^>]*\bname="{re.escape(cube_name)}"[^>]*>)', text)
    if not m:
        raise RuntimeError(f"could not locate body '{cube_name}' tag in {xml_path}")
    pos_m = re.search(r'pos="([^"]*)"', m.group(1))
    cube_pos = pos_m.group(1) if pos_m else "0 0 0"
    text = text[:m.end(1)] + f'<freejoint name="{cube_name}_free"/>' + text[m.end(1):]

    def _expand_keyframe(km: re.Match) -> str:
        return (f'{km.group(1)}{cube_pos} 1 0 0 0 {km.group(2)}"')

    text, n = re.subn(r'(<key[^>]*\bqpos=")([^"]*)"', _expand_keyframe, text, count=1)
    out = xml_path.parent / "scene_with_robot_dynamic.xml"
    out.write_text(text)
    print(f"WARNING: '{cube_name}' had no joint (welded/static); wrote a dynamic "
          f"copy with a freejoint:\n  {out}\n"
          f"  (keyframe expanded: {bool(n)}; keep this file if you regenerate "
          f"the scene, or add the freejoint to the source XML yourself)")
    return out


class Scene:
    """MuJoCo model plus name-based joint/actuator addressing (qpos-order safe)."""

    def __init__(self, xml_path: Path, cube_name: str, target_name: str,
                 gripper_force: float | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        m = self.model
        self.jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        if any(i < 0 for i in self.jnt_ids):
            raise ValueError(f"missing arm joints, ids={self.jnt_ids}")
        self.arm_qadr = np.array([m.jnt_qposadr[i] for i in self.jnt_ids])
        self.act_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in JOINTS]
        if any(i < 0 for i in self.act_ids):
            raise ValueError(f"missing actuators, ids={self.act_ids}")
        if gripper_force is not None:
            # Runtime-only override (scene XML unchanged); bake an equivalent
            # change into configs/default.json + regenerate to persist it.
            m.actuator_forcerange[self.act_ids[5]] = [-gripper_force, gripper_force]
            print(f"Gripper force limit overridden to ±{gripper_force} N·m (runtime only)")
        self.lo = m.jnt_range[self.jnt_ids, 0] + 1e-4
        self.hi = m.jnt_range[self.jnt_ids, 1] - 1e-4
        self.tcp_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        if self.tcp_id < 0:
            raise ValueError("no 'tcp' site in scene (converter emits one on gripper_link)")
        self.cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cube_name)
        self.target_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, target_name)
        if self.cube_id < 0 or self.target_id < 0:
            raise ValueError(f"cube/target bodies not found: {cube_name}={self.cube_id}, "
                             f"{target_name}={self.target_id}")
        self.cube_half = self._geom_half_size(self.cube_id)
        self.target_half = self._geom_half_size(self.target_id)
        self.cube_init = m.body_pos[self.cube_id].copy()  # parent is world => world pos
        self.cube_jnt = int(m.body_jntadr[self.cube_id]) if int(m.body_jntnum[self.cube_id]) else -1
        self.pad_geoms = [gi for gi in range(m.ngeom)
                          if "pad" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or "")]
        self.gap_offset = np.zeros(3)  # site-frame pad-gap centre rel. to tcp (set in plan)

    def _geom_half_size(self, body_id: int) -> np.ndarray:
        m = self.model
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] == body_id:
                return m.geom_size[gi].copy()
        raise ValueError(f"body {body_id} has no geom")

    # -- state helpers -----------------------------------------------------
    def set_arm(self, data: mujoco.MjData, q6: np.ndarray) -> None:
        data.qpos[self.arm_qadr] = q6

    def set_cube_initial(self, data: mujoco.MjData) -> None:
        if self.cube_jnt >= 0 and self.model.jnt_type[self.cube_jnt] == mujoco.mjtJoint.mjJNT_FREE:
            adr = self.model.jnt_qposadr[self.cube_jnt]
            data.qpos[adr:adr + 3] = self.cube_init
            data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]

    def set_ctrl(self, q6: np.ndarray) -> None:
        for act, val in zip(self.act_ids, q6):
            self.data.ctrl[act] = val

    def reset_home(self, home: np.ndarray) -> None:
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        # Explicit state too: a keyframe authored before the cube freejoint
        # existed cannot be trusted to address qpos/ctrl correctly.
        self.set_arm(self.data, home)
        self.set_cube_initial(self.data)
        mujoco.mj_forward(self.model, self.data)
        self.set_ctrl(home)

    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def body_pos(self, body_id: int) -> np.ndarray:
        return self.data.xpos[body_id].copy()

    # -- kinematics --------------------------------------------------------
    def fk(self, q5: np.ndarray, gripper: float):
        """(grasp point, tool Z axis, tcp position, tcp rotation) for arm joints q5.

        The grasp point is the finger-pad gap centre: ``tcp + R @ gap_offset``
        in xy, but tcp's own z (aiming the 3-D gap centre at the cube centre
        would drive the pads into the table; pads grip the upper cube face).
        ``gap_offset`` is frozen at the OPEN gripper value so jaw closing
        during the grasp stage does not make the planned arm pose chase it.
        """
        s = self.scratch
        self.set_arm(s, np.r_[q5, gripper])
        self.set_cube_initial(s)
        mujoco.mj_forward(self.model, s)
        rot = s.site_xmat[self.tcp_id].reshape(3, 3)
        tcp = s.site_xpos[self.tcp_id].copy()
        point = tcp + rot @ self.gap_offset
        point[2] = tcp[2]
        return point, rot[:, 2].copy(), tcp, rot

    def measure_gap_offset(self, q5: np.ndarray, gripper_open: float) -> np.ndarray:
        """Site-frame offset of the pad-gap centre from the tcp site (open jaw)."""
        if len(self.pad_geoms) != 2:
            print(f"WARNING: expected 2 pad geoms, found {self.pad_geoms}; "
                  "aiming the tcp site instead of the pad-gap centre")
            return np.zeros(3)
        s = self.scratch
        self.set_arm(s, np.r_[q5, gripper_open])
        self.set_cube_initial(s)
        mujoco.mj_forward(self.model, s)
        rot = s.site_xmat[self.tcp_id].reshape(3, 3)
        tcp = s.site_xpos[self.tcp_id].copy()
        mid = np.mean([s.geom_xpos[gi] for gi in self.pad_geoms], axis=0)
        self.gap_offset = rot.T @ (mid - tcp)
        return self.gap_offset

    def ik(self, target: np.ndarray, seed5: np.ndarray, gripper: float,
           desired_axis: np.ndarray, tol: float = 0.002,
           roll_pref: float = 0.0) -> np.ndarray:
        """Bounded least-squares IK seeded at the previous solution (continuity).

        ``roll_pref`` biases wrist_roll toward the home branch: position +
        approach-axis constraints alone leave roll free, and the chained
        solution can drift ~90 deg, rotating the finger pads so they close
        along the direction of transfer travel (cube held by friction only
        and squeezes out sideways).  Preferring the home roll keeps the pads
        closing across the pan direction.
        """
        def residual(x):
            pos, z, _, _ = self.fk(x, gripper)
            reg = 0.002 * (x - seed5)
            reg[4] = 0.02 * (x[4] - roll_pref)
            return np.r_[pos - target, 0.07 * (z - desired_axis), reg]

        def attempt(x0):
            r = least_squares(residual, np.clip(x0, self.lo[:5] + 1e-6, self.hi[:5] - 1e-6),
                              bounds=(self.lo[:5], self.hi[:5]), max_nfev=250,
                              ftol=1e-10, xtol=1e-10, gtol=1e-10)
            pos, z, _, _ = self.fk(r.x, gripper)
            err = np.linalg.norm(pos - target) + 0.07 * np.linalg.norm(z - desired_axis)
            return r.x, err, np.linalg.norm(pos - target)

        best_x, best_score, best_err = attempt(seed5)
        if best_err > tol:  # rare: multistart like so101_lab.kinematics.solve
            rng = np.random.default_rng(0)
            for guess in rng.uniform(self.lo[:5], self.hi[:5], (8, 5)):
                x, score, err = attempt(guess)
                if score < best_score:
                    best_x, best_score, best_err = x, score, err
                if best_err <= tol:
                    break
        if best_err > tol:
            raise RuntimeError(f"IK failed for target {np.round(target, 4).tolist()}: "
                               f"position error {best_err * 1e3:.1f} mm")
        return best_x


def plan_trajectory(scene: Scene, home: np.ndarray, cube_xyz: np.ndarray,
                    target_xyz: np.ndarray, args, defaults: dict) -> tuple[list[dict], list[dict]]:
    """Cartesian stage plan -> per-control-step joint targets (URDF radians)."""
    control_hz = args.control_hz
    grasp = cube_xyz + np.array([0.0, 0.0, args.grasp_z_offset])
    # TCP at cube centre when grasping, so at placing the cube centre is one
    # cube half-height (+ margin) above the target's top face.
    target_top_z = target_xyz[2] + scene.target_half[2]
    place = np.array([target_xyz[0], target_xyz[1],
                      target_top_z + scene.cube_half[2] - args.grasp_z_offset + args.place_extra])
    above_grasp = grasp + np.array([0.0, 0.0, args.clearance])
    above_place = np.array([place[0], place[1], above_grasp[2]])
    opened, closed = args.open_rad, args.closed_rad

    scale = args.duration_scale
    stages = [
        ("approach", above_grasp, opened, 3.0 * scale),
        ("descend",  grasp,       opened, 2.5 * scale),
        ("grasp",    grasp,       closed, 1.5 * scale),
        ("lift",     above_grasp, closed, 2.5 * scale),
        ("transfer", above_place, closed, 3.5 * scale),
        ("lower",    place,       closed, 2.5 * scale),
        ("release",  place,       opened, 1.5 * scale),
        ("retreat",  above_place, opened, 2.5 * scale),
        ("settle",   above_place, opened, 2.0 * scale),
    ]

    gap_off = scene.measure_gap_offset(home[:5], opened)
    print(f"Pad-gap centre offset from tcp (site frame, jaw open): "
          f"{np.round(gap_off, 4).tolist()} m -- IK aims this point at the cube/target xy")
    start_xyz, start_axis, _, _ = scene.fk(home[:5], home[5])
    prev_xyz, prev_axis = start_xyz.copy(), start_axis.copy()
    prev_grip = float(home[5])
    prev_q = home.copy()
    waypoints: list[dict] = []
    goals: list[dict] = []

    for name, goal, grip_goal, duration in stages:
        stage_start_xyz, stage_start_axis, stage_start_grip = prev_xyz.copy(), prev_axis.copy(), prev_grip
        n = max(2, round(duration * control_hz))
        for i in range(1, n + 1):
            f = i / n
            smooth = f * f * (3.0 - 2.0 * f)  # smoothstep: zero vel/acc at stage ends
            xyz = (1 - smooth) * stage_start_xyz + smooth * goal
            grip = (1 - smooth) * stage_start_grip + smooth * grip_goal
            axis = (1 - smooth) * stage_start_axis + smooth * DOWN
            axis = axis / np.linalg.norm(axis)
            q5 = scene.ik(xyz, prev_q[:5], grip, axis, roll_pref=args.roll_pref)
            q6 = np.r_[q5, grip]
            if np.max(np.abs(q6 - prev_q)) > 0.35:
                print(f"  WARNING [{name}] large joint step "
                      f"{np.max(np.abs(q6 - prev_q)):.2f} rad at t={len(waypoints) / control_hz:.1f}s")
            _, _, tcp, _ = scene.fk(q5, grip)
            waypoints.append({"t": round(len(waypoints) / control_hz, 4), "stage": name,
                              "ctrl_rad": [round(float(v), 6) for v in q6],
                              "tcp_m": [round(float(v), 6) for v in tcp]})
            prev_q = q6
        goals.append({"stage": name, "goal_m": [round(float(v), 4) for v in goal],
                      "gripper_rad": round(float(grip_goal), 3),
                      "duration_s": duration,
                      "q_rad": [round(float(v), 4) for v in prev_q]})
        prev_xyz, prev_grip = goal.copy(), grip_goal
        _, prev_axis, _, _ = scene.fk(prev_q[:5], grip_goal)
    return waypoints, goals


def _render_option() -> mujoco.MjvOption:
    """Scene option hiding geom group 2 (finger collision pad boxes).

    The pads are collision-only proxies protruding past the tapered STL
    fingertips; hiding them shows the detailed finger meshes. Collision
    during simulation is unaffected (group is visibility-only).
    """
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    return opt


def render(scene: Scene, camera: str, out_dir: Path, label: str) -> Path:
    r = mujoco.Renderer(scene.model, height=720, width=1280)
    r.update_scene(scene.data, camera=camera, scene_option=_render_option())
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}_{camera}.png"
    Image.fromarray(r.render()).save(path)
    return path


def execute(scene: Scene, waypoints: list[dict], args, settle_s: float) -> dict:
    """Run planned joint targets through the position servos in MuJoCo."""
    m = scene.model
    nsub = max(1, round((1.0 / args.control_hz) / m.opt.timestep))
    for _ in range(round(settle_s / m.opt.timestep)):
        mujoco.mj_step(m, scene.data)
    cube_start = scene.body_pos(scene.cube_id)
    print(f"Settled cube at {np.round(cube_start, 4).tolist()} m; executing "
          f"{len(waypoints)} control steps ({(1 / args.control_hz) * 1e3:.0f} ms, {nsub} substeps)")

    gif_frames: list[Image.Image] = []
    gif_renderer = None
    if getattr(args, "gif", None):
        gif_renderer = mujoco.Renderer(m, height=720, width=1280)

        gif_option = _render_option()

        def capture_gif() -> None:
            gif_renderer.update_scene(scene.data, camera="main_cam", scene_option=gif_option)
            img = Image.fromarray(np.array(gif_renderer.render(), copy=True))
            h = round(img.height * args.gif_width / img.width)
            gif_frames.append(img.resize((args.gif_width, h), Image.LANCZOS))

        capture_gif()  # opening frame (home, after settle)

    capture_stages = {"descend", "grasp", "lift", "lower", "release", "settle"}
    render_dir = scene.xml_parent / "pick_place_renders"
    cube_z_max = float(cube_start[2])
    for i, wp in enumerate(waypoints):
        scene.set_ctrl(np.array(wp["ctrl_rad"]))
        for _ in range(nsub):
            mujoco.mj_step(m, scene.data)
        cube_z_max = max(cube_z_max, float(scene.body_pos(scene.cube_id)[2]))
        if gif_renderer is not None and (i % args.gif_every == 0 or i + 1 == len(waypoints)):
            capture_gif()
        if wp["stage"] in capture_stages and (i + 1 == len(waypoints) or waypoints[i + 1]["stage"] != wp["stage"]):
            print(f"  [{wp['t']:>5.1f}s] end {wp['stage']:<9s} "
                  f"tcp={np.round(scene.data.site_xpos[scene.tcp_id], 3).tolist()} "
                  f"cube={np.round(scene.body_pos(scene.cube_id), 3).tolist()}")
            if not args.no_render and not getattr(args, "gif", None):
                print(f"    saved {render(scene, 'main_cam', render_dir, f'end_{wp['stage']}')}")
        if (wp["stage"] == "settle" and i + 1 == len(waypoints) and not args.no_render
                and not getattr(args, "gif", None)):
            print(f"    saved {render(scene, 'wrist_cam', render_dir, 'final')}")
    if gif_renderer is not None:
        del gif_renderer
        out = Path(args.gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        duration_ms = round(1000 * args.gif_every / args.control_hz)
        gif_frames[0].save(out, save_all=True, append_images=gif_frames[1:],
                           duration=duration_ms, loop=0)
        print(f"Saved GIF {out} ({len(gif_frames)} frames, {duration_ms} ms/frame, "
              f"{out.stat().st_size / 1e6:.1f} MB)")
    return {"cube_start": cube_start, "cube_z_max": cube_z_max}


def verify(scene: Scene, info: dict, label: str) -> bool:
    cube_end = scene.body_pos(scene.cube_id)
    target_xyz = scene.body_pos(scene.target_id)
    target_top_z = float(target_xyz[2] + scene.target_half[2])
    rest_z = target_top_z + float(scene.cube_half[2])
    dx, dy = float(cube_end[0] - target_xyz[0]), float(cube_end[1] - target_xyz[1])
    on_target = (abs(dx) <= float(scene.target_half[0] - scene.cube_half[0]) + 0.005
                 and abs(dy) <= float(scene.target_half[1] - scene.cube_half[1]) + 0.005
                 and abs(float(cube_end[2]) - rest_z) < 0.01)
    print(f"\n{label} cube start {np.round(info['cube_start'], 4).tolist()} -> "
          f"end {np.round(cube_end, 4).tolist()} m (max z {info['cube_z_max']:.4f} m)")
    print(f"  target centre {np.round(target_xyz, 4).tolist()} m, planar error "
          f"dx={dx * 1e3:+.1f} mm dy={dy * 1e3:+.1f} mm, expected rest z={rest_z:.4f} m")
    print("  RESULT:", "cube is on the target" if on_target else
          "cube is NOT stably on the target -- try --duration-scale 1.5, a "
          "different --grasp-z-offset / --open-rad, or check pick_place_renders/")
    return on_target


def main() -> int:
    defaults = load_defaults()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default=str(DEFAULT_XML))
    ap.add_argument("--cube", default="blue_cube")
    ap.add_argument("--target", default="red_target")
    ap.add_argument("--plan-only", action="store_true", help="compute + save the trajectory, do not simulate it")
    ap.add_argument("--replay", metavar="JSON", help="execute a previously saved trajectory JSON")
    ap.add_argument("--out", default=None, help="trajectory JSON path (default: <scene dir>/pick_place_trajectory.json)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--gif", nargs="?", const="sim/scene/blender_export/pick_place.gif",
                    default=None, metavar="PATH",
                    help="also save an animated main_cam GIF of the execution")
    ap.add_argument("--gif-every", type=int, default=2,
                    help="capture a GIF frame every N control steps (default 2 = 0.2 s)")
    ap.add_argument("--gif-width", type=int, default=640, help="GIF width in pixels")
    ap.add_argument("--control-hz", type=int, default=defaults["control_hz"])
    ap.add_argument("--clearance", type=float, default=defaults["clearance"], help="approach height above grasp point, m")
    ap.add_argument("--grasp-z-offset", type=float, default=0.0, help="TCP z relative to cube centre at grasp, m")
    ap.add_argument("--place-extra", type=float, default=0.002, help="extra height above target top at placing, m")
    ap.add_argument("--open-rad", type=float, default=defaults["open_rad"])
    ap.add_argument("--closed-rad", type=float, default=defaults["closed_rad"])
    ap.add_argument("--duration-scale", type=float, default=1.0, help="multiply all stage durations (slower)")
    ap.add_argument("--roll-pref", type=float, default=0.0, help="preferred wrist_roll, rad (0 = home branch)")
    ap.add_argument("--gripper-force", type=float, default=None,
                    help="override gripper actuator force limit, N·m (default: scene value)")
    ap.add_argument("--settle-s", type=float, default=0.5, help="home settle time before planning/executing, s")
    args = ap.parse_args()

    xml_path = ensure_dynamic_cube(Path(args.xml), args.cube)
    scene = Scene(xml_path, args.cube, args.target, gripper_force=args.gripper_force)
    scene.xml_parent = xml_path.parent
    home = defaults["home"]
    out_path = Path(args.out) if args.out else xml_path.parent / "pick_place_trajectory.json"

    if args.replay:
        traj = json.loads(Path(args.replay).read_text())
        waypoints = traj["waypoints"] if isinstance(traj, dict) else traj
        meta = traj.get("meta", {}) if isinstance(traj, dict) else {}
        if meta.get("gripper_force") is not None and args.gripper_force is None:
            f = float(meta["gripper_force"])
            scene.model.actuator_forcerange[scene.act_ids[5]] = [-f, f]
            print(f"Applying saved gripper force override ±{f} N·m from trajectory meta")
        scene.reset_home(np.array(meta.get("home_rad", home)))
        info = execute(scene, waypoints, args, args.settle_s)
        return 0 if verify(scene, info, "Replay result:") else 2

    scene.reset_home(home)
    if not args.plan_only:
        m = scene.model
        for _ in range(round(args.settle_s / m.opt.timestep)):
            mujoco.mj_step(m, scene.data)
    cube_xyz = scene.body_pos(scene.cube_id)
    target_xyz = scene.body_pos(scene.target_id)
    print(f"Cube {np.round(cube_xyz, 4).tolist()} m (half sizes {scene.cube_half.tolist()}), "
          f"target {np.round(target_xyz, 4).tolist()} m (half sizes {scene.target_half.tolist()})")

    waypoints, goals = plan_trajectory(scene, home, cube_xyz, target_xyz, args, defaults)
    print("\nPlanned stage goals (joint targets in URDF radians, "
          "order: " + ", ".join(JOINTS) + "):")
    for g in goals:
        print(f"  {g['stage']:<9s} -> {g['goal_m']} gripper={g['gripper_rad']:+.2f} "
              f"({g['duration_s']:.1f}s) q={g['q_rad']}")
    print(f"Trajectory: {len(waypoints)} samples @ {args.control_hz} Hz "
          f"({len(waypoints) / args.control_hz:.1f} s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": {"xml": str(xml_path), "cube": args.cube, "target": args.target,
                 "control_hz": args.control_hz, "home_rad": home.tolist(),
                 "cube_m": cube_xyz.tolist(), "target_m": target_xyz.tolist(),
                 "gripper_force": args.gripper_force,
                 "grasp_z_offset": args.grasp_z_offset,
                 "open_rad": args.open_rad, "closed_rad": args.closed_rad,
                 "duration_scale": args.duration_scale,
                 "joint_order": list(JOINTS), "stage_goals": goals},
        "waypoints": waypoints}, indent=2))
    print(f"Saved trajectory to {out_path}")

    if args.plan_only:
        print("Plan-only: not simulated. Run without --plan-only to execute it, "
              "or --replay the JSON.")
        return 0
    info = execute(scene, waypoints, args, args.settle_s)
    return 0 if verify(scene, info, "Execution result:") else 2


if __name__ == "__main__":
    sys.exit(main())
