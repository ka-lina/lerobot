"""Generate a randomized LeRobot dataset for the two-cube stacking task.

Builds on ``sim/generate_stack_trajectory.py`` (same Scene/planner/verifier,
imported, not copied): for each episode the two cube start poses, their yaws
and the target position are randomized on the table (inside the main-camera
frustum and the tool-down reachable region, pre-checked with IK probes), a
stacking trajectory is planned and executed in MuJoCo, and only executions
that pass the stack verifier are written to a LeRobot v3 dataset (``root``)
with per-frame joint state/action and ``main_cam`` + ``wrist_cam`` images --
ready to fine-tune SmolVLA.

Timing convention (same as ``so101-pick-place/so101_lab/recording.py``):
frame *i* holds the observation *before* action *i* is applied.
``observation.state`` is the measured arm qpos at that instant, ``action`` is
the planned 6-joint ctrl target (``shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll, gripper``) stepped that control interval, and the
images are rendered from the same pre-action state. One extra terminal frame
(state/action = final hold, ``next.done=True``) closes each episode.

Units: raw URDF radians by default.  ``--adapter`` instead applies the
course adapter (``configs/default.json``: ``state' = state*scale+offset``) so
the data matches the pinned SmolVLA checkpoint's input convention instead.

Colours: each episode's cube/target geom colours are randomized in HSV
around the measured real colours -- cube 1 (darker) ``rgb(42,96,171)``,
cube 2 (lighter) ``rgb(69,129,214)``, target ``rgb(202,50,60)`` -- hue
+/-10 deg, saturation xU(0.8,1.2), value xU(0.75,1.25), plus a small
independent per-cube jitter.  The two cubes share one episode jitter draw
(common lighting), so cube 2 stays lighter than cube 1 in every episode,
matching the real pair of distinct blues; the policy must find the
cubes/target by hue family rather than one exact pixel colour.  Tune with
``--cube-color/--cube2-color/--target-color R,G,B``,
``--color-hue-deg``, ``--color-sat-jitter``, ``--color-val-jitter``;
``--fixed-colors`` disables jitter (use ``--cube-color 0,0,255
--cube2-color 0,0,255 --target-color 255,0,0 --fixed-colors`` to reproduce
the legacy fixed colours).  Sampled colours are recorded per episode in
the provenance JSON (``colors``) and trajectory meta.  Colour RNG derives
from the task seed independently of placements, so jitter does not shift
placements.

Generate (10 successful episodes to /mnt/e/lerobot/stack_task)::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_dataset.py \
        --root /mnt/e/lerobot/stack_task --num-episodes 10 --seed 0

Continue an existing dataset (appends; placements derive from --seed)::

    ... --root /mnt/e/lerobot/stack_task --num-episodes 10 --seed 100 --resume

Then fine-tune, e.g.::

    lerobot-train --dataset.repo_id=local/so101-stack-2cube \
        --dataset.root=/mnt/e/lerobot/stack_task --policy.type=smolvla \
        --output_dir=/mnt/e/lerobot/stack_smolvla_run

Speed note: this scene renders through Mesa llvmpipe (CPU) at ~0.25 s/frame,
so one episode takes minutes single-process.  ``--workers N`` (default:
``min(8, cpus//4)``) runs episode collection in N processes (each with its
own scene/renderer; the parent alone writes the dataset, in completion
order).  Frames are buffered raw (``--workers 1`` keeps them in RAM); failed
attempts never reach the dataset.  Per-episode provenance (sampled/settled
placements, verifier metrics, planner settings) is appended to
``<root>/stack_dataset_provenance.json`` after every accepted episode;
planned trajectories are kept per episode under ``<root>/trajectories/`` and
failed attempts (with --keep-failures) under ``<root>/failures/``.
Exit 0 = requested number of verified episodes collected; 2 = not reached.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_stack_trajectory as gst  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
JOINTS = gst.JOINTS
DOWN = gst.DOWN
DEFAULT_TASK = ("Stack the two blue cubes on the red target: place one cube "
                "on the target, then stack the second cube on top of it.")
CAMS = ("main_cam", "wrist_cam")


@dataclass
class Placement:
    target_xy: tuple[float, float]
    cube_xys: list[tuple[float, float]]
    cube_yaws: list[float]


def _yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


class Sampler:
    """Rejection sampler for placements inside the visible+reachable rect."""

    def __init__(self, scene: gst.Scene, args) -> None:
        self.scene = scene
        self.args = args
        m = scene.model
        base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "so101_base")
        self.base_xy = (m.body_pos[base_id][:2].copy() if base_id >= 0
                        else np.array([-0.32, -0.26]))
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "main_cam")
        self.cube_half_diag = float(np.hypot(scene.cubes[0]["half"][0],
                                             scene.cubes[0]["half"][1]))
        self.cube_z = float(scene.cubes[0]["init"][2])
        self.target_z_top = float(m.body_pos[scene.target_id][2]
                                  + scene.target_half[2])

    def _ndc(self, p: np.ndarray) -> np.ndarray:
        d = self.scene.data
        rot = d.cam_xmat[self.cam_id].reshape(3, 3)
        pc = rot.T @ (p - d.cam_xpos[self.cam_id])
        depth = -pc[2]
        if depth <= 1e-6:
            return np.array([9.0, 9.0])
        fovy = np.deg2rad(float(self.scene.model.cam_fovy[self.cam_id]))
        tan_v = np.tan(fovy / 2)
        tan_h = tan_v * (self.args.image_width / self.args.image_height)
        return np.array([pc[0] / depth / tan_h, pc[1] / depth / tan_v])

    def _visible(self, xy, z: float, margin: float) -> bool:
        n = self._ndc(np.array([xy[0], xy[1], z]))
        return bool(np.max(np.abs(n)) <= margin)

    def sample(self, rng: np.random.Generator) -> Placement | None:
        a = self.args
        lo = np.array([a.x_min, a.y_min]); hi = np.array([a.x_max, a.y_max])
        target_half = self.scene.target_half[:2]
        edge_bias = float(getattr(a, "edge_bias", 0.0))

        def draw_xy() -> np.ndarray:
            # Targeted coverage: with prob. edge_bias, push one coordinate
            # into an outer 20% band (workspace edges are under-sampled by
            # visibility/base-clearance rejection and hardest to reach).
            xy = rng.uniform(lo, hi)
            if edge_bias > 0 and rng.random() < edge_bias:
                axis = int(rng.integers(0, 2))
                frac = rng.uniform(0.0, 0.2)
                if rng.random() < 0.5:
                    frac = 1.0 - frac
                xy[axis] = lo[axis] + frac * (hi[axis] - lo[axis])
            return xy

        def far_from_base(xy) -> bool:
            return float(np.linalg.norm(np.asarray(xy) - self.base_xy)) >= a.base_clearance

        for _ in range(200):
            target_xy = draw_xy()
            if not far_from_base(target_xy) or not self._visible(
                    target_xy, self.target_z_top, a.target_vis_margin):
                continue

            def target_clear(cxy) -> bool:
                d = np.abs(np.asarray(cxy) - target_xy)
                ext = target_half + self.cube_half_diag + a.target_margin
                return bool(d[0] >= ext[0] or d[1] >= ext[1])

            cubes: list[tuple[float, float]] = []
            ok = True
            for _i in range(2):
                placed = None
                for _try in range(100):
                    cxy = draw_xy()
                    if not far_from_base(cxy) or not target_clear(cxy):
                        continue
                    if not self._visible(cxy, self.cube_z, a.vis_margin):
                        continue
                    if cubes and float(np.linalg.norm(
                            cxy - np.asarray(cubes[0]))) < a.min_cube_sep:
                        continue
                    placed = (float(cxy[0]), float(cxy[1]))
                    break
                if placed is None:
                    ok = False; break
                cubes.append(placed)
            if ok:
                yaws = [float(rng.uniform(-a.cube_yaw_max, a.cube_yaw_max))
                        for _ in cubes]
                return Placement(
                    target_xy=(float(target_xy[0]), float(target_xy[1])),
                    cube_xys=cubes, cube_yaws=yaws)
        return None


def apply_placement(scene: gst.Scene, placement: Placement, home: np.ndarray,
                    settle_s: float) -> tuple[list[np.ndarray], np.ndarray]:
    """Move target/cubes to the sampled pose, settle, return settled xyzs.

    The target body is static (no joint), so its model ``body_pos`` is moved;
    cubes are freejoint bodies whose ``init`` (used by reset_home and by the
    IK scratch) and model ``body_pos`` are updated, then yaw quats applied.
    """
    m = scene.model
    orig_target_z = float(m.body_pos[scene.target_id][2])
    m.body_pos[scene.target_id] = [placement.target_xy[0], placement.target_xy[1],
                                    orig_target_z]
    for cube, (x, y) in zip(scene.cubes, placement.cube_xys):
        cube["init"] = np.array([x, y, float(cube["init"][2])])
        m.body_pos[cube["id"]] = cube["init"]
    scene.reset_home(home)
    for cube, yaw in zip(scene.cubes, placement.cube_yaws):
        adr = cube["qadr"]
        scene.data.qpos[adr + 3:adr + 7] = _yaw_quat(yaw)
    mujoco.mj_forward(m, scene.data)
    scene.set_ctrl(home)
    for _ in range(round(settle_s / m.opt.timestep)):
        mujoco.mj_step(m, scene.data)
    cube_xyzs = [scene.cube_pos(c) for c in scene.cubes]
    target_xyz = scene.body_pos(scene.target_id)
    for cube, (x, y), xyz in zip(scene.cubes, placement.cube_xys, cube_xyzs):
        if abs(float(xyz[0]) - x) > 0.004 or abs(float(xyz[1]) - y) > 0.004 \
                or abs(float(xyz[2]) - float(cube["init"][2])) > 0.004:
            raise RuntimeError(
                f"cube settled far from sample: {np.round(xyz, 4).tolist()} vs {(x, y)}")
    return cube_xyzs, target_xyz


def probe_ok(scene: gst.Scene, home: np.ndarray,
             cube_xyzs: list[np.ndarray], target_xyz: np.ndarray, pargs) -> bool:
    """Cheap IK pre-check at grasp / place / carry points (home-seeded).

    The full chained plan is still attempted afterwards; this only rejects
    regions that are hopeless before spending time on a full plan, or on
    physics that will certainly fail verification.
    """
    target_top = float(target_xyz[2] + scene.target_half[2])
    support = target_top
    points: list[np.ndarray] = []
    for cube, xyz in zip(scene.cubes, cube_xyzs):
        half = float(cube["half"][2])
        grasp = xyz + np.array([0.0, 0.0, pargs.grasp_z_offset])
        place = np.array([target_xyz[0], target_xyz[1],
                          support + half - pargs.grasp_z_offset + pargs.place_extra])
        carry_z = max(grasp[2] + pargs.clearance, place[2] + pargs.carry_margin)
        points += [grasp,
                   np.array([grasp[0], grasp[1], grasp[2] + pargs.clearance]),
                   np.array([place[0], place[1], carry_z]),
                   place]
        support += 2.0 * half
    for pt in points:
        try:
            scene.ik(pt, home[:5], pargs.open_rad, DOWN, tol=0.002)
        except RuntimeError:
            return False
    return True


def execute_and_record(scene: gst.Scene, waypoints: list[dict], args,
                       renderer) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Play ctrl waypoints at control_hz, buffering frames in RAM.

    Returns (info, states_rad, actions_rad, frames) where frames[cam] is a
    uint8 (N, H, W, 3) stack including a trailing terminal frame.  States
    are measured qpos *before* each action; the terminal action holds state.
    """
    m = scene.model
    nsub = max(1, round((1.0 / args.control_hz) / m.opt.timestep))
    info = {"cube_start": {c["name"]: scene.cube_pos(c) for c in scene.cubes},
            "cube_z_max": {c["name"]: float(scene.cube_pos(c)[2]) for c in scene.cubes}}
    option = gst._render_option()
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    frames: dict[str, list[np.ndarray]] = {c: [] for c in CAMS}

    def capture() -> None:
        states.append(scene.arm_qpos())
        for cam in CAMS:
            renderer.update_scene(scene.data, camera=cam, scene_option=option)
            frames[cam].append(np.array(renderer.render(), copy=True))

    for wp in waypoints:
        ctrl = np.array(wp["ctrl_rad"], dtype=float)
        capture()
        actions.append(ctrl)
        scene.set_ctrl(ctrl)
        for _ in range(nsub):
            mujoco.mj_step(m, scene.data)
        for c in scene.cubes:
            info["cube_z_max"][c["name"]] = max(
                info["cube_z_max"][c["name"]], float(scene.cube_pos(c)[2]))
    capture()
    actions.append(states[-1].copy())  # terminal hold
    stacked = {c: np.stack(f) for c, f in frames.items()}
    return info, np.array(states), np.array(actions), stacked


def assess(scene: gst.Scene, info: dict, stack_tol: float) -> tuple[bool, dict]:
    target_xyz = scene.body_pos(scene.target_id)
    target_top = float(target_xyz[2] + scene.target_half[2])
    metrics: dict = {"target_m": np.round(target_xyz, 4).tolist(), "cubes": []}
    ok = True
    below = None
    support = target_top
    for level, cube in enumerate(scene.cubes):
        end = scene.cube_pos(cube)
        half = cube["half"]
        rest_z = support + float(half[2])
        dx, dy = float(end[0] - target_xyz[0]), float(end[1] - target_xyz[1])
        if level == 0:
            placed = (abs(dx) <= float(scene.target_half[0] - half[0]) + 0.005
                      and abs(dy) <= float(scene.target_half[1] - half[1]) + 0.005
                      and abs(float(end[2]) - rest_z) < 0.01)
            offset = float(np.hypot(dx, dy))
        else:
            offset = float(np.linalg.norm(end[:2] - below[:2]))
            placed = abs(float(end[2]) - rest_z) < 0.01 and offset <= stack_tol
        metrics["cubes"].append({
            "name": cube["name"], "level": level,
            "start_m": np.round(info["cube_start"][cube["name"]], 4).tolist(),
            "end_m": np.round(end, 4).tolist(),
            "max_z_m": round(info["cube_z_max"][cube["name"]], 4),
            "planar_dx_mm": round(dx * 1e3, 1), "planar_dy_mm": round(dy * 1e3, 1),
            "offset_mm": round(offset * 1e3, 1),
            "rest_z_m": round(rest_z, 4), "placed": bool(placed)})
        ok = ok and placed
        below, support = end, rest_z + float(half[2])
    return ok, metrics


# --- episode collection (runs in-process or in pool workers) ----------------
_W: dict = {}


def collect_one(task_seed: int, attempt_budget: int) -> dict:
    """Collect exactly one verified episode (retrying placements internally).

    Frames are returned in RAM, or -- in pool mode -- saved as raw .npy
    stacks under /tmp/stack_frames_<task_seed>/ (paths in the result).
    """
    scene, sampler, home = _W["scene"], _W["sampler"], _W["home"]
    pargs, args, defaults = _W["pargs"], _W["args"], _W["defaults"]
    rng = np.random.default_rng(task_seed)
    # Independent colour stream (derived from task_seed, not drawn from the
    # placement rng above) so enabling colour jitter never shifts the
    # placement sequence for a given --seed.
    color_rng = np.random.default_rng(
        np.random.SeedSequence([int(task_seed) % (2 ** 32), 0xC0107]))
    failures: list[dict] = []
    for attempt in range(1, attempt_budget + 1):
        placement = sampler.sample(rng)
        if placement is None:
            failures.append({"task_seed": task_seed, "attempt": attempt,
                             "reason": "sampler-exhausted", "placement": None})
            continue
        cubes_rgb, target_rgb = gst.sample_episode_colors255(
            color_rng, tuple(args.cube_color), tuple(args.target_color),
            hue_deg=args.color_hue_deg, sat_frac=args.color_sat_jitter,
            val_frac=args.color_val_jitter, fixed=args.fixed_colors,
            n_cubes=len(scene.cubes),
            cube2_base_rgb255=tuple(args.cube2_color))
        colors_rec = {"cubes_rgb255": [list(c) for c in cubes_rgb],
                      "target_rgb255": list(target_rgb)}
        t0 = time.time()
        reason = None
        waypoints = goals = info = metrics = None
        frames = None
        cube_xyzs = target_xyz = None
        try:
            cube_xyzs, target_xyz = apply_placement(
                scene, placement, home, args.settle_s)
        except RuntimeError as exc:
            reason = f"settle: {exc}"
        if reason is None:
            scene.apply_colors(cubes_rgb, target_rgb)
        if reason is None and not args.no_probe:
            if not probe_ok(scene, home, cube_xyzs, target_xyz, pargs):
                reason = "ik-probe"
        # Recovery demos: deterministic per (task_seed, attempt) stream,
        # independent of placements/colours. Mutates the worker-local pargs
        # (one collect_one runs at a time per process).
        rec_rng = np.random.default_rng(np.random.SeedSequence(
            [int(task_seed) % (2 ** 32), 0xDEC0DE, attempt]))
        recovery_this = bool(args.recovery_fraction > 0
                             and rec_rng.random() < args.recovery_fraction)
        pargs.recovery_enabled = recovery_this
        if reason is None:
            try:
                waypoints, goals = gst.plan_trajectory(
                    scene, home, cube_xyzs, target_xyz, pargs, defaults)
            except RuntimeError as exc:
                reason = f"plan: {exc}"
        if reason is None:
            info, states, actions, frames = execute_and_record(
                scene, waypoints, args, _W["renderer"])
            ok, metrics = assess(scene, info, args.stack_tol)
            if not ok:
                reason = "verify"
        print(f"[task {task_seed} attempt {attempt}] "
              f"target={np.round(placement.target_xy, 3).tolist()} "
              f"cubes={np.round(placement.cube_xys, 3).tolist()} "
              f"yaw={np.round(placement.cube_yaws, 2).tolist()} "
              f"cube_rgb={cubes_rgb} target_rgb={target_rgb} -> "
              f"{reason or 'OK'} ({time.time() - t0:.0f}s)", flush=True)
        if reason is None:
            frames_ref: dict = {}
            if _W["pool_mode"]:
                fdir = Path("/tmp") / f"stack_frames_{_W.get('run_id', os.getpid())}_{task_seed}"
                fdir.mkdir(parents=True, exist_ok=True)
                for cam in CAMS:
                    np.save(fdir / f"{cam}.npy", frames[cam])
                    frames_ref[cam] = str(fdir / f"{cam}.npy")
            else:
                frames_ref = {"arrays": frames}
            return {"ok": True, "task_seed": task_seed, "attempts_used": attempt,
                    "failures": failures,
                    "payload": {"states": states, "actions": actions,
                                "frames_ref": frames_ref, "colors": colors_rec,
                                "placement": asdict(placement),
                                "settled_cube_m": [np.round(c, 4).tolist()
                                                   for c in cube_xyzs],
                                "target_m": np.round(target_xyz, 4).tolist(),
                                "metrics": metrics, "goals": goals,
                                "waypoints": waypoints,
                                "recovery": bool(recovery_this),
                                "n_frames": int(len(states))}}
        fail_rec = {"task_seed": task_seed, "attempt": attempt, "reason": reason,
                    "placement": asdict(placement), "colors": colors_rec,
                    "metrics": metrics}
        if reason == "verify" and args.keep_failures and frames is not None:
            fdir = _W["root"] / "failures" / f"task{task_seed}_attempt{attempt}"
            fdir.mkdir(parents=True, exist_ok=True)
            n = len(waypoints)
            for cam in CAMS:
                for i in (0, n // 2, n):
                    Image.fromarray(frames[cam][i]).save(
                        fdir / f"{cam}_{i:06d}.png", compress_level=3)
            (fdir / "trajectory.json").write_text(json.dumps({
                "meta": {"placement": asdict(placement), "home_rad": home.tolist(),
                         "control_hz": args.control_hz,
                         "joint_order": list(JOINTS),
                         "gripper_force": args.gripper_force,
                         "cubes_rgb255": colors_rec["cubes_rgb255"],
                         "target_rgb255": colors_rec["target_rgb255"],
                         "stage_goals": goals},
                "waypoints": waypoints}, indent=2))
            fail_rec["kept_under"] = str(fdir)
        failures.append(fail_rec)
    return {"ok": False, "task_seed": task_seed,
            "attempts_used": attempt_budget, "failures": failures, "payload": None}


def _worker_init(pool_mode: bool) -> None:
    _W["pool_mode"] = pool_mode
    _W["renderer"] = mujoco.Renderer(_W["scene"].model,
                                     height=_W["args"].image_height,
                                     width=_W["args"].image_width)


def _frame_dirs_delete(payload: dict) -> None:
    ref = payload["frames_ref"]
    if "arrays" not in ref:
        for p in ref.values():
            shutil.rmtree(Path(p).parent, ignore_errors=True)


def main() -> int:
    defaults = gst.load_defaults()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/mnt/e/lerobot/stack_task",
                    help="LeRobot dataset root directory")
    ap.add_argument("--repo-id", default="local/so101-stack-2cube")
    ap.add_argument("--num-episodes", type=int, default=10,
                    help="successful episodes to collect in this run")
    ap.add_argument("--seed", type=int, default=0,
                    help="base RNG seed (different seed = different placements)")
    ap.add_argument("--workers", type=int, default=None,
                    help="episode-collection processes (default min(8, cpus//4); 1 = in-process)")
    ap.add_argument("--xml", default=str(gst.DEFAULT_XML))
    ap.add_argument("--cubes", default="blue_cube,blue_cube_2")
    ap.add_argument("--target", default="red_target")
    ap.add_argument("--task", default=DEFAULT_TASK)
    # sampling region: intersection of main_cam frustum + tool-down reach
    ap.add_argument("--x-min", type=float, default=-0.46); ap.add_argument("--x-max", type=float, default=-0.12)
    ap.add_argument("--y-min", type=float, default=-0.57); ap.add_argument("--y-max", type=float, default=-0.33)
    ap.add_argument("--min-cube-sep", type=float, default=0.08, help="min cube-centre distance, m")
    ap.add_argument("--base-clearance", type=float, default=0.14, help="min distance from robot base centre, m")
    ap.add_argument("--target-margin", type=float, default=0.01, help="extra cube/target footprint margin, m")
    ap.add_argument("--cube-yaw-max", type=float, default=np.pi / 4,
                    help="cube yaw randomized in +/- this, rad (default +/-45 deg)")
    ap.add_argument("--vis-margin", type=float, default=0.88, help="max |NDC| for cube centres in main_cam")
    ap.add_argument("--target-vis-margin", type=float, default=0.78, help="max |NDC| for target centre")
    # colour randomization (per episode; centred on the measured real colours)
    ap.add_argument("--cube-color", type=gst._rgb_arg, default=gst.DEFAULT_CUBE_RGB255,
                    metavar="R,G,B",
                    help="cube 1 (darker) base colour, ints 0-255 (default: real rgb(42,96,171))")
    ap.add_argument("--cube2-color", type=gst._rgb_arg, default=gst.DEFAULT_CUBE2_RGB255,
                    metavar="R,G,B",
                    help="cube 2 (lighter) base colour, ints 0-255 (default: rgb(69,129,214), derived lighter shade)")
    ap.add_argument("--target-color", type=gst._rgb_arg, default=gst.DEFAULT_TARGET_RGB255,
                    metavar="R,G,B",
                    help="base target colour, ints 0-255 (default: real rgb(202,50,60))")
    ap.add_argument("--color-hue-deg", type=float, default=10.0,
                    help="per-episode hue jitter +/- degrees in HSV (default 10)")
    ap.add_argument("--color-sat-jitter", type=float, default=0.20,
                    help="per-episode saturation scale jitter fraction (default 0.20)")
    ap.add_argument("--color-val-jitter", type=float, default=0.25,
                    help="per-episode brightness (HSV value) scale jitter fraction (default 0.25)")
    ap.add_argument("--fixed-colors", action="store_true",
                    help="disable colour jitter: every episode uses --cube-color/--cube2-color/--target-color exactly")
    # planner passthrough (same meaning/defaults as generate_stack_trajectory.py)
    ap.add_argument("--control-hz", type=int, default=defaults["control_hz"])
    ap.add_argument("--clearance", type=float, default=defaults["clearance"])
    ap.add_argument("--carry-margin", type=float, default=0.02)
    ap.add_argument("--transit-extra", type=float, default=0.0)
    ap.add_argument("--grasp-z-offset", type=float, default=0.0)
    ap.add_argument("--place-extra", type=float, default=0.002)
    ap.add_argument("--stack-tol", type=float, default=0.012)
    ap.add_argument("--open-rad", type=float, default=defaults["open_rad"])
    ap.add_argument("--closed-rad", type=float, default=defaults["closed_rad"])
    ap.add_argument("--duration-scale", type=float, default=1.0)
    ap.add_argument("--roll-pref", type=float, default=0.0)
    ap.add_argument("--grasp-duration-scale", type=float, default=1.0,
                    help="slow down precision stages (descend/grasp/lower/release) "
                         "by this factor; >1 = more frames per grasp (default 1.0)")
    ap.add_argument("--recovery-fraction", type=float, default=0.0,
                    help="fraction of episodes whose first grasp per cube is a "
                         "scripted miss + retreat + re-grasp (0 = off; try 0.2-0.3)")
    ap.add_argument("--recovery-offset", type=float, default=0.04,
                    help="recovery miss offset in +x, m (default 0.04: clears the "
                         "4 cm cube footprint so the miss closes on empty air; "
                         "0.02 was verified to push the cube instead)")
    ap.add_argument("--edge-bias", type=float, default=0.0,
                    help="prob. of pushing a sampled target/cube coordinate into "
                         "an outer 20%% workspace band (targeted edge coverage)")
    ap.add_argument("--gripper-force", type=float, default=None)
    ap.add_argument("--settle-s", type=float, default=0.5)
    # dataset / run control
    ap.add_argument("--image-width", type=int, default=480)
    ap.add_argument("--image-height", type=int, default=360)
    ap.add_argument("--adapter", action="store_true",
                    help="store state/action in course adapter units instead of raw radians")
    ap.add_argument("--no-probe", action="store_true", help="skip the cheap IK pre-check")
    ap.add_argument("--no-trajectory-json", action="store_true")
    ap.add_argument("--keep-failures", action="store_true",
                    help="keep failed attempts (sample renders + trajectory) under <root>/failures/")
    ap.add_argument("--max-attempts-per-episode", type=int, default=20)
    ap.add_argument("--resume", action="store_true", help="append to the dataset at --root")
    ap.add_argument("--overwrite", action="store_true",
                    help="delete --root first (refuses shallow paths)")
    args = ap.parse_args()

    cube_names = [n.strip() for n in args.cubes.split(",") if n.strip()]
    if len(cube_names) != 2:
        ap.error(f"this generator stacks exactly 2 cubes, got {args.cubes!r}")
    if args.num_episodes < 1:
        ap.error("--num-episodes must be >= 1")
    if not 0.0 <= args.color_hue_deg <= 180.0:
        ap.error("--color-hue-deg must be in [0, 180]")
    if not (0.0 <= args.color_sat_jitter <= 0.95 and 0.0 <= args.color_val_jitter <= 0.95):
        ap.error("--color-sat-jitter/--color-val-jitter must be in [0, 0.95]")
    if args.grasp_duration_scale < 0.5 or args.grasp_duration_scale > 4.0:
        ap.error("--grasp-duration-scale must be in [0.5, 4.0]")
    if not 0.0 <= args.recovery_fraction <= 1.0:
        ap.error("--recovery-fraction must be in [0, 1]")
    if not 0.005 <= args.recovery_offset <= 0.08:
        ap.error("--recovery-offset must be in [0.005, 0.08] m")
    if not 0.0 <= args.edge_bias <= 1.0:
        ap.error("--edge-bias must be in [0, 1]")
    workers = args.workers if args.workers is not None else max(
        1, min(8, (os.cpu_count() or 4) // 4))
    if workers < 1:
        ap.error("--workers must be >= 1")

    root = Path(args.root)
    if args.overwrite:
        if len(root.parts) < 3 or str(root) in ("/", str(Path.home())):
            ap.error(f"--overwrite refuses shallow root {root}")
        if root.exists():
            shutil.rmtree(root); print(f"--overwrite: deleted {root}")
    if root.exists() and any(root.iterdir()) and not args.resume:
        print(f"ERROR: {root} already contains a dataset. Use --resume to append, "
              f"--overwrite to delete it, or pick a new --root.", file=sys.stderr)
        return 2

    xml_path = gst.ensure_cube_scene(Path(args.xml), cube_names, None,
                                     np.array([-0.09, 0.0, 0.0]))
    scene = gst.Scene(xml_path, cube_names, args.target,
                      gripper_force=args.gripper_force)
    home = defaults["home"]
    scene.reset_home(home)
    # IK (probes and planner) aims the pad-gap centre; measure once here so
    # pre-plan probes are accurate (plan_trajectory re-measures identically).
    scene.measure_gap_offset(home[:5], args.open_rad)
    sampler = Sampler(scene, args)
    pargs = SimpleNamespace(
        control_hz=args.control_hz, open_rad=args.open_rad,
        closed_rad=args.closed_rad, duration_scale=args.duration_scale,
        grasp_z_offset=args.grasp_z_offset, place_extra=args.place_extra,
        carry_margin=args.carry_margin, transit_extra=args.transit_extra,
        clearance=args.clearance, roll_pref=args.roll_pref,
        grasp_duration_scale=args.grasp_duration_scale,
        recovery_enabled=False, recovery_offset_m=args.recovery_offset)

    # Shared worker state (inherited by fork; each process adds its renderer).
    # The pool is forked before the LeRobot image-writer threads exist.
    run_id = f"{os.getpid()}_{int(time.time()) % 100000}"
    _W.update({"scene": scene, "sampler": sampler, "home": home,
               "pargs": pargs, "args": args, "defaults": defaults,
               "root": root, "pool_mode": workers > 1, "run_id": run_id})
    pool = None
    if workers > 1:
        pool = mp.get_context("fork").Pool(
            workers, initializer=_worker_init, initargs=(True,))

    # --- dataset open/create -------------------------------------------------
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    names = [f"{j}.pos" for j in JOINTS]
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
        "observation.images.main_cam": {"dtype": "image",
            "shape": (args.image_height, args.image_width, 3),
            "names": ["height", "width", "channels"]},
        "observation.images.wrist_cam": {"dtype": "image",
            "shape": (args.image_height, args.image_width, 3),
            "names": ["height", "width", "channels"]},
    }
    scale = offset = None
    if args.adapter:
        cfg = json.loads(gst.DEFAULT_CONFIG.read_text())
        scale = np.array(cfg["adapter"]["scale_per_radian"], dtype=np.float32)
        offset = np.array(cfg["adapter"]["offset"], dtype=np.float32)
        print(f"Adapter units enabled (scale/offset from {gst.DEFAULT_CONFIG})")

    if args.resume and root.exists():
        ds = LeRobotDataset.resume(args.repo_id, root=root)
        info = json.loads((root / "meta" / "info.json").read_text())
        if int(info["fps"]) != args.control_hz or \
                tuple(info["features"]["observation.images.main_cam"]["shape"]) != \
                (args.image_height, args.image_width, 3):
            print(f"ERROR: existing dataset at {root} has fps="
                  f"{info['fps']} shape={info['features']['observation.images.main_cam']['shape']}; "
                  f"requested {args.control_hz} / {(args.image_height, args.image_width, 3)}",
                  file=sys.stderr)
            return 2
        print(f"Resuming dataset at {root}: {ds.num_episodes} episodes, "
              f"{ds.num_frames} frames")
    else:
        if root.exists():  # empty dir: create() requires a fresh path
            root.rmdir()
        # dtype "image" features are stored as PNG bytes in parquet (the
        # course export convention); use_videos only affects dtype "video".
        ds = LeRobotDataset.create(args.repo_id, fps=args.control_hz, root=root,
                                   robot_type="so101_follower", features=features,
                                   use_videos=False,
                                   image_writer_threads=2)

    prov_path = root / "stack_dataset_provenance.json"
    if args.resume and prov_path.exists():
        prov = json.loads(prov_path.read_text())
    else:
        prov = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "generator": str(Path(__file__).resolve()),
                "xml": str(xml_path), "cubes": cube_names, "target": args.target,
                "task": args.task, "fps": args.control_hz,
                "joint_order": list(JOINTS),
                "units": "adapter" if args.adapter else "rad",
                "adapter": ({"scale_per_radian": scale.tolist(),
                              "offset": offset.tolist()} if args.adapter else None),
                "image_size": [args.image_width, args.image_height],
                "colors": {"cube_base_rgb255": list(args.cube_color),
                           "cube2_base_rgb255": list(args.cube2_color),
                           "target_base_rgb255": list(args.target_color),
                           "hue_deg": args.color_hue_deg,
                           "sat_jitter": args.color_sat_jitter,
                           "val_jitter": args.color_val_jitter,
                           "fixed": bool(args.fixed_colors)},
                "workers": workers,
                "planner": {k: getattr(pargs, k) for k in
                            ("clearance", "carry_margin", "transit_extra",
                             "grasp_z_offset", "place_extra", "duration_scale",
                             "roll_pref", "open_rad", "closed_rad",
                             "grasp_duration_scale", "recovery_offset_m")},
                "sampling": {"rect_xy": [[args.x_min, args.y_min],
                                         [args.x_max, args.y_max]],
                             "min_cube_sep_m": args.min_cube_sep,
                             "base_clearance_m": args.base_clearance,
                             "cube_yaw_max_rad": args.cube_yaw_max,
                             "base_xy_m": sampler.base_xy.tolist()},
                "episodes": [], "failures": []}
    prov.setdefault("episodes", []); prov.setdefault("failures", [])

    def save_prov() -> None:
        tmp = prov_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(prov, indent=2))
        tmp.replace(prov_path)

    def conv(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        return a * scale + offset if scale is not None else a

    def write_episode(payload: dict, task_seed: int) -> None:
        ep_idx = start_episodes + accepted
        ref = payload["frames_ref"]
        arrays = ref.get("arrays")
        saves = {}
        if arrays is None:
            for cam in CAMS:
                saves[cam] = np.load(ref[cam], mmap_mode="r")
        states, actions = payload["states"], payload["actions"]
        for i in range(len(states)):
            frame = {
                "observation.state": conv(states[i]),
                "action": conv(actions[i]),
                "next.done": np.array([i == len(states) - 1], dtype=bool),
                "task": args.task,
            }
            for cam in CAMS:
                img = arrays[cam][i] if arrays is not None else saves[cam][i]
                frame[f"observation.images.{cam}"] = np.array(img, copy=True)
            ds.add_frame(frame)
        ds.save_episode()
        if arrays is None:
            _frame_dirs_delete(payload)
        if not args.no_trajectory_json:
            (traj_dir / f"episode_{ep_idx:04d}.json").write_text(json.dumps({
                "meta": {"placement": payload["placement"],
                         "settled_cube_m": payload["settled_cube_m"],
                         "target_m": payload["target_m"],
                         "home_rad": home.tolist(),
                         "control_hz": args.control_hz,
                         "joint_order": list(JOINTS),
                         "gripper_force": args.gripper_force,
                         "cubes_rgb255": payload["colors"]["cubes_rgb255"],
                         "target_rgb255": payload["colors"]["target_rgb255"],
                         "units": prov["units"],
                         "stage_goals": payload["goals"]},
                "waypoints": payload["waypoints"]}, indent=2))
        prov["episodes"].append({
            "episode_index": ep_idx, "task_seed": task_seed,
            "seed": args.seed, "colors": payload["colors"],
            "placement": payload["placement"],
            "settled_cube_m": payload["settled_cube_m"],
            "target_m": payload["target_m"], "frames": payload["n_frames"],
            "duration_s": round(len(payload["waypoints"]) / args.control_hz, 2),
            "recovery": bool(payload.get("recovery", False)),
            "metrics": payload["metrics"], "stage_goals": payload["goals"]})
        save_prov()

    traj_dir = root / "trajectories"; traj_dir.mkdir(parents=True, exist_ok=True)
    start_episodes = ds.num_episodes
    accepted = 0
    submitted = 0
    t_start = time.time()
    finalized = False

    def next_task_seed() -> int:
        nonlocal submitted
        s = args.seed * 1_000_003 + submitted
        submitted += 1
        return s

    max_tasks = args.num_episodes * 4 + 16
    try:
        if workers == 1:
            _worker_init(pool_mode=False)
            while accepted < args.num_episodes and submitted < max_tasks:
                res = collect_one(next_task_seed(),
                                  args.max_attempts_per_episode)
                prov["failures"].extend(res["failures"])
                if res["ok"]:
                    write_episode(res["payload"], res["task_seed"])
                    accepted += 1
                    print(f"  SAVED episode {start_episodes + accepted - 1}; "
                          f"{accepted}/{args.num_episodes} this run "
                          f"({time.time() - t_start:.0f}s elapsed)", flush=True)
                save_prov()
        else:
            inflight: dict = {}
            while accepted < args.num_episodes:
                while len(inflight) < workers * 2 and \
                        accepted + len(inflight) < args.num_episodes + 2 and \
                        submitted < max_tasks:
                    ts = next_task_seed()
                    inflight[pool.apply_async(
                        collect_one, (ts, args.max_attempts_per_episode))] = ts
                if not inflight:
                    break
                done = [a for a in inflight if a.ready()]
                if not done:
                    time.sleep(0.25); continue
                for a in done:
                    ts = inflight.pop(a)
                    try:
                        res = a.get(timeout=0)
                    except Exception as exc:
                        prov["failures"].append({
                            "task_seed": ts, "attempt": None,
                            "reason": f"worker-error: {exc!r}",
                            "placement": None})
                        shutil.rmtree(f"/tmp/stack_frames_{run_id}_{ts}",
                                      ignore_errors=True)
                        save_prov(); continue
                    prov["failures"].extend(res["failures"])
                    if res["ok"] and accepted < args.num_episodes:
                        write_episode(res["payload"], ts)
                        accepted += 1
                        print(f"  SAVED episode {start_episodes + accepted - 1} "
                              f"(task {ts}); {accepted}/{args.num_episodes} "
                              f"this run ({time.time() - t_start:.0f}s elapsed)",
                              flush=True)
                    elif res["ok"]:
                        _frame_dirs_delete(res["payload"])  # overshoot discard
                    save_prov()
            # Drain already-finished results so their failure records are not
            # lost when the pool terminates below.
            for a, ts in list(inflight.items()):
                if not a.ready():
                    continue
                try:
                    res = a.get(timeout=0)
                except Exception:
                    continue
                prov["failures"].extend(res["failures"])
                if res["ok"]:
                    _frame_dirs_delete(res["payload"])
            save_prov()
    finally:
        if pool is not None:
            pool.terminate(); pool.join()
            for stale in Path("/tmp").glob(f"stack_frames_{run_id}_*"):
                shutil.rmtree(stale, ignore_errors=True)
        if not finalized:
            try:
                ds.finalize(); finalized = True
            except Exception as exc:
                print(f"WARNING: finalize on exit failed: {exc}", file=sys.stderr)
    if accepted < args.num_episodes:
        print(f"\nCollected {accepted}/{args.num_episodes} episodes "
              f"({submitted} tasks) -- see provenance failures.", flush=True)
        return 2
    print(f"\nDone: +{accepted} episodes ({ds.num_episodes} total, "
          f"{ds.num_frames} frames) in {time.time() - t_start:.0f}s -> {root}")
    print(f"Provenance: {prov_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
