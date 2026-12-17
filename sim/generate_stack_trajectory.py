"""Generate (and optionally execute) a two-cube stacking trajectory for the SO-101.

Stacking variant of ``sim/generate_trajectory.py`` (which is left untouched and
still does the single-cube pick-and-place).  The task here uses **two blue
4 cm cubes**: place the first cube on the red target, then place the second
cube exactly on top of the first one.

How it works
------------
The single-cube stage sequence is run once per cube, in ``--cubes`` order
(first listed = bottom of the stack, second listed = top)::

    cube1: approach -> descend -> grasp -> lift -> transfer -> lower
           -> release -> retreat -> settle
    cube2: transit -> approach -> descend -> grasp -> lift -> transfer
           -> lower -> release -> retreat -> settle

Only the *place height* changes between cubes.  If ``support_top`` is the top
face the cube will rest on (target top for cube 1, cube-1 top for cube 2),
the TCP place point is, with the same convention as the single-cube script::

    place_z = support_top + cube_half_z - grasp_z_offset + place_extra

and the carry height (lift/transfer/retreat) is
``max(grasp_z + clearance, place_z + carry_margin)`` -- only a small margin
above the place point, because the tool-down pose at high carry points runs
into the ``wrist_flex`` joint limit (95 deg) in this scene.  The held cube
is still lifted vertically clear of its neighbour/stack before any lateral
motion, and the empty gripper transits between cubes at the higher of the
two carry heights.  Cartesian planning + MuJoCo IK (pad-gap centre,
tool-down, home wrist-roll branch) are otherwise identical to the
single-cube script.

Scene with two cubes
--------------------
If the scene XML already contains both cube bodies (dynamic freejoints), it
is used as-is.  The stock ``scene_with_robot.xml`` contains only one cube, so
in that case this script writes ``scene_with_robot_2cubes.xml`` next to the
input (inputs are never modified, relative mesh paths still resolve) with
the second cube cloned from the first (same 4 cm geom), placed at
``--second-cube-pos`` if given, else at
``cube1_pos + --second-cube-offset`` (default ``-0.09,0,0`` =
``(-0.47,-0.48,0.299653)`` in the stock scene: same tabletop height and
target row as cube 1, 50 mm clear face gap to cube 1, clear of the target
and the robot base; farther from the base than cube 1, which keeps
``wrist_flex`` inside its limit for the tool-down carry poses -- a spot
close to the base saturates it).  Any
static (welded) cube gets a freejoint and the home keyframe ``qpos`` is
rebuilt in body order.  Re-running regenerates that file from the input, so
re-run this script after regenerating the scene, or add the second cube to
your source XML yourself and pass it with ``--xml``.

Plan only (nothing moves)::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_trajectory.py --plan-only

Generate and execute it (cube 1 onto the target, cube 2 on top of it),
saving ``stack_trajectory.json`` next to the scene XML, stage renders under
``stack_renders/``, and optionally a GIF::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_trajectory.py \
        --gif sim/scene/blender_export/stack.gif

Replay a previously saved stacking trajectory::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_trajectory.py \
        --replay sim/scene/blender_export/stack_trajectory.json

Your own two-cube scene / different cube names or pick order::

    /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_trajectory.py \
        --xml sim/scene/blender_export/my_2cube_scene.xml \
        --cubes blue_cube,blue_cube_2

Useful tunables if a cube is knocked or the stack topples: ``--second-cube-pos``
/ ``--second-cube-offset`` (where the auto-cloned second cube starts),
``--open-rad`` (wider gripper opening), ``--grasp-z-offset`` (TCP height
relative to the cube centre), ``--duration-scale`` (slower = gentler, fine
descent onto the stack), ``--place-extra`` (extra height at placing).
Exit code 0 means both cubes verified on the target / stacked; 2 means not.
"""

from __future__ import annotations

import argparse
import colorsys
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

# Real-world colours (measured from the physical cubes/target, RGB 0-255):
# the two cubes are DIFFERENT blues -- cube 1 is the darker rgb(42, 96, 171),
# cube 2 a slightly lighter blue -- and the target is ~rgb(202, 50, 60).  The
# stock scene XML uses pure blue (0, 0, 255) / pure red (255, 0, 0); dataset
# generation randomizes around these real centres instead (see
# sample_color255), which also covers sim-vs-camera lighting mismatch.  Pass
# 0,0,255 / 255,0,0 with jitter off to reproduce the legacy fixed colours.
DEFAULT_CUBE_RGB255 = (42, 96, 171)     # cube 1: darker blue (as measured)
# Cube 2: slightly lighter blue.  No separate measurement was provided, so
# this is derived from cube 1 in HSV (same hue, value x1.25, saturation x0.90);
# override with --cube2-color once the lighter cube is measured.
DEFAULT_CUBE2_RGB255 = (69, 129, 214)
DEFAULT_TARGET_RGB255 = (202, 50, 60)
# Small extra per-cube jitter around each cube's per-episode colour, so the
# two physical cubes (slightly different print/dye) need not be pixel-identical.
PER_CUBE_HUE_DEG = 3.0
PER_CUBE_SAT_FRAC = 0.08
PER_CUBE_VAL_FRAC = 0.08


def parse_rgb255(text: str, what: str = "color") -> tuple[int, int, int]:
    """Parse ``R,G,B`` (ints 0-255) into an RGB tuple."""
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError(f"{what} needs 3 comma/space separated ints 0-255, got {text!r}")
    try:
        rgb = tuple(int(p) for p in parts)
    except ValueError:
        raise ValueError(f"{what} needs integer channels 0-255, got {text!r}") from None
    if any(not 0 <= c <= 255 for c in rgb):
        raise ValueError(f"{what} channels must be in 0-255, got {text!r}")
    return rgb  # type: ignore[return-value]


def _rgb_arg(text: str) -> tuple[int, int, int]:
    try:
        return parse_rgb255(text, "color")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _apply_hsv_jitter(rgb255: tuple[int, int, int], hue_deg_offset: float,
                      sat_scale: float, val_scale: float) -> tuple[int, int, int]:
    r, g, b = (c / 255.0 for c in rgb255)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = ((h * 360.0 + hue_deg_offset) % 360.0) / 360.0
    s = float(np.clip(s * sat_scale, 0.0, 1.0))
    v = float(np.clip(v * val_scale, 0.0, 1.0))
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return tuple(int(round(255.0 * float(np.clip(c, 0.0, 1.0)))) for c in (r, g, b))  # type: ignore[return-value]


def _draw_hsv_jitter(rng: np.random.Generator, hue_deg: float, sat_frac: float,
                     val_frac: float) -> tuple[float, float, float]:
    """One (hue offset deg, sat scale, val scale) draw; zero amounts draw nothing."""
    dh = float(rng.uniform(-hue_deg, hue_deg)) if hue_deg > 0 else 0.0
    ss = float(rng.uniform(1.0 - sat_frac, 1.0 + sat_frac)) if sat_frac > 0 else 1.0
    vs = float(rng.uniform(1.0 - val_frac, 1.0 + val_frac)) if val_frac > 0 else 1.0
    return dh, ss, vs


def sample_color255(rng: np.random.Generator, base_rgb255: tuple[int, int, int],
                    hue_deg: float = 10.0, sat_frac: float = 0.20,
                    val_frac: float = 0.25) -> tuple[int, int, int]:
    """Jitter ``base_rgb255`` in HSV: hue +/- ``hue_deg``, saturation/value
    scaled by ``U(1-frac, 1+frac)`` (clipped).  HSV (not per-channel RGB)
    keeps the colour recognizably the same family -- blue stays blue, red
    stays red -- while covering lighting/exposure/dye variation."""
    dh, ss, vs = _draw_hsv_jitter(rng, hue_deg, sat_frac, val_frac)
    return _apply_hsv_jitter(base_rgb255, dh, ss, vs)


def sample_episode_colors255(rng: np.random.Generator,
                             cube_base_rgb255: tuple[int, int, int],
                             target_base_rgb255: tuple[int, int, int],
                             hue_deg: float = 10.0, sat_frac: float = 0.20,
                             val_frac: float = 0.25, fixed: bool = False,
                             n_cubes: int = 2,
                             cube2_base_rgb255: tuple[int, int, int] | None = None,
                             ) -> tuple[list[tuple[int, int, int]], tuple[int, int, int]]:
    """Per-episode (cube colours, target colour).

    With ``cube2_base_rgb255`` (the two-distinct-blues case): cube 1 jitters
    around ``cube_base_rgb255`` (darker) and cube 2 around
    ``cube2_base_rgb255`` (lighter), but both share ONE episode jitter draw
    (same hue offset / sat / val scales, like common lighting), so cube 2
    stays lighter than cube 1 in every episode; a small independent
    per-cube jitter still applies.  Without it (legacy): one shared episode
    cube colour around ``cube_base_rgb255`` plus per-cube jitter.  The
    target always samples independently around its base.  ``fixed`` returns
    the bases unchanged (no RNG draws)."""
    bases = [tuple(cube_base_rgb255)] * n_cubes  # type: ignore[list-item]
    if cube2_base_rgb255 is not None and n_cubes >= 2:
        bases[1] = tuple(cube2_base_rgb255)
    if fixed:
        return bases, tuple(target_base_rgb255)  # type: ignore[arg-type]
    if cube2_base_rgb255 is not None and n_cubes >= 2:
        dh, ss, vs = _draw_hsv_jitter(rng, hue_deg, sat_frac, val_frac)
        cubes = [sample_color255(
            rng, _apply_hsv_jitter(base, dh, ss, vs),
            PER_CUBE_HUE_DEG, PER_CUBE_SAT_FRAC, PER_CUBE_VAL_FRAC)
            for base in bases]
    else:
        episode_cube = sample_color255(rng, cube_base_rgb255, hue_deg, sat_frac, val_frac)
        cubes = [sample_color255(rng, episode_cube, PER_CUBE_HUE_DEG,
                                 PER_CUBE_SAT_FRAC, PER_CUBE_VAL_FRAC)
                 for _ in range(n_cubes)]
    target = sample_color255(rng, target_base_rgb255, hue_deg, sat_frac, val_frac)
    return cubes, target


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


def _body_block(text: str, name: str) -> str | None:
    """Full ``<body name="...">...</body>`` block (cube bodies nest no bodies)."""
    m = re.search(rf'<body\b[^>]*\bname="{re.escape(name)}"[^>]*>.*?</body>', text, re.S)
    return m.group(0) if m else None


def _body_pos(block: str) -> np.ndarray:
    opening = block[: block.index(">") + 1]
    m = re.search(r'pos="([^"]*)"', opening)
    v = np.fromstring(m.group(1) if m else "0 0 0", sep=" ")
    return np.r_[v, np.zeros(max(0, 3 - v.size))][:3]


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def ensure_cube_scene(xml_path: Path, cube_names: list[str],
                      second_cube_pos: np.ndarray | None,
                      second_offset: np.ndarray) -> Path:
    """Return an XML path containing every cube in ``cube_names``, all dynamic.

    A body without a joint is welded to the world in MuJoCo, so a static cube
    can never be picked up.  Missing cubes (the stock scene has only one) are
    cloned from the first cube's body block -- same geom, hence the same 4 cm
    size -- and inserted right after it.  Static cubes get a freejoint and
    the home keyframe ``qpos`` is rebuilt as ``[cube poses in body order,
    arm]`` (qpos order follows body order; arm joints trail in this scene,
    and ``Scene.reset_home`` also sets every cube/arm qpos explicitly, so
    the keyframe values are belt-and-braces).  The derived file is
    ``scene_with_robot_2cubes.xml`` next to the input; the input itself is
    never modified unless it already is that file and needs freejoints.
    """
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in cube_names}
    def _dynamic(cid: int) -> bool:
        return cid >= 0 and int(model.body_jntnum[cid]) > 0
    if all(_dynamic(i) for i in ids.values()):
        return xml_path
    if ids[cube_names[0]] < 0:
        raise ValueError(f"first cube body '{cube_names[0]}' not found in {xml_path}; "
                         f"pass --cubes/--xml for your scene")

    text = xml_path.read_text()
    src = cube_names[0]
    src_block = _body_block(text, src)
    if src_block is None:
        raise RuntimeError(f"could not locate body '{src}' block in {xml_path} to clone from")
    src_pos = _body_pos(src_block)
    for idx, name in enumerate(cube_names[1:], start=1):
        if _body_block(text, name) is not None:
            continue
        pos = (second_cube_pos if (idx == 1 and second_cube_pos is not None)
               else src_pos + second_offset * idx)
        clone = src_block
        clone = clone.replace(f'name="{src}"', f'name="{name}"', 1)
        clone = clone.replace(f'name="{src}_free"', f'name="{name}_free"', 1)
        clone = clone.replace(f'name="{src}_geom"', f'name="{name}_geom"', 1)
        cut = clone.index(">") + 1
        opening, rest = clone[:cut], clone[cut:]
        if re.search(r'pos="[^"]*"', opening):
            opening = re.sub(r'pos="[^"]*"', f'pos="{_fmt(pos)}"', opening, count=1)
        else:
            opening = opening[:-1] + f' pos="{_fmt(pos)}">'
        clone = opening + rest
        text = text.replace(src_block, src_block + clone, 1)
        print(f"Cloned '{src}' -> '{name}' at {_fmt(pos)} (4 cm cube)")

    for name in cube_names:
        block = _body_block(text, name)
        if block is None or "<freejoint" in block:
            continue
        cut = block.index(">") + 1
        new_block = block[:cut] + f'<freejoint name="{name}_free"/>' + block[cut:]
        text = text.replace(block, new_block, 1)

    km = re.search(r'(<key\b[^>]*\bqpos=")([^"]*)(")', text)
    if km:
        old = np.fromstring(km.group(2), sep=" ")
        if old.size >= len(JOINTS):
            entries = []
            for name in sorted(cube_names, key=lambda n: text.find(f'name="{n}"')):
                block = _body_block(text, name)
                entries += [*_body_pos(block), 1.0, 0.0, 0.0, 0.0]
            new_qpos = np.r_[entries, old[-len(JOINTS):]]
            text = text[: km.start(2)] + _fmt(new_qpos) + text[km.end(2):]

    out = xml_path.parent / "scene_with_robot_2cubes.xml"
    out.write_text(text)
    try:
        m2 = mujoco.MjModel.from_xml_path(str(out))
    except Exception as exc:
        raise RuntimeError(f"derived two-cube scene failed to load: {out}: {exc}") from exc
    d2 = mujoco.MjData(m2)
    if m2.nkey > 0:
        mujoco.mj_resetDataKeyframe(m2, d2, 0)
        mujoco.mj_forward(m2, d2)
    for name in cube_names:
        cid = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, name)
        if cid < 0 or int(m2.body_jntnum[cid]) == 0:
            raise RuntimeError(f"'{name}' is still missing/static in derived scene {out}")
        drift = float(np.linalg.norm(d2.xpos[cid] - m2.body_pos[cid]))
        if drift > 1e-6:
            print(f"WARNING: keyframe puts '{name}' {drift * 1e3:.1f} mm from its body pos "
                  f"in {out.name}; reset_home() sets cube qpos explicitly, so this is harmless")
    print(f"WARNING: wrote two-cube scene with dynamic cubes:\n  {out}\n"
          f"  (keep/regenerate this file, or add the second cube to your source XML)")
    return out


class Scene:
    """MuJoCo model plus name-based joint/actuator addressing (qpos-order safe)."""

    def __init__(self, xml_path: Path, cube_names: list[str], target_name: str,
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
        self.target_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, target_name)
        if self.target_id < 0:
            raise ValueError(f"target body '{target_name}' not found")
        self.target_half = self._geom_half_size(self.target_id)
        self.target_geom_id = self._first_geom_id(self.target_id)
        self.cubes: list[dict] = []
        for name in cube_names:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if cid < 0:
                raise ValueError(f"cube body '{name}' not found in scene")
            jnt = int(m.body_jntadr[cid]) if int(m.body_jntnum[cid]) else -1
            self.cubes.append({
                "name": name, "id": cid, "half": self._geom_half_size(cid),
                "geom": self._first_geom_id(cid),
                "init": m.body_pos[cid].copy(), "jnt": jnt,
                "qadr": int(m.jnt_qposadr[jnt]) if jnt >= 0 else -1,
            })
        self.pad_geoms = [gi for gi in range(m.ngeom)
                          if "pad" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or "")]
        self.gap_offset = np.zeros(3)  # site-frame pad-gap centre rel. to tcp (set in plan)

    def _geom_half_size(self, body_id: int) -> np.ndarray:
        m = self.model
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] == body_id:
                return m.geom_size[gi].copy()
        raise ValueError(f"body {body_id} has no geom")

    def _first_geom_id(self, body_id: int) -> int:
        for gi in range(self.model.ngeom):
            if self.model.geom_bodyid[gi] == body_id:
                return gi
        raise ValueError(f"body {body_id} has no geom")

    def apply_colors(self, cube_rgbs255: list[tuple[int, int, int]],
                     target_rgb255: tuple[int, int, int]) -> None:
        """Set cube/target geom colours (RGB 0-255) for rendering.

        Runtime-only: mutates ``model.geom_rgba`` of this Scene's model (each
        forked worker owns its copy, so per-episode colours never leak across
        episodes/workers); the scene XML is unchanged.  Works because the
        cube/target geoms carry an ``rgba`` attribute and no ``material=`` in
        the XML -- with a material, the material's rgba would win instead.
        """
        if len(cube_rgbs255) != len(self.cubes):
            raise ValueError(f"need {len(self.cubes)} cube colours, got {cube_rgbs255!r}")
        for cube, rgb in zip(self.cubes, cube_rgbs255):
            self.model.geom_rgba[cube["geom"]] = [rgb[0] / 255.0, rgb[1] / 255.0,
                                                  rgb[2] / 255.0, 1.0]
        self.model.geom_rgba[self.target_geom_id] = [target_rgb255[0] / 255.0,
                                                     target_rgb255[1] / 255.0,
                                                     target_rgb255[2] / 255.0, 1.0]

    # -- state helpers -----------------------------------------------------
    def set_arm(self, data: mujoco.MjData, q6: np.ndarray) -> None:
        data.qpos[self.arm_qadr] = q6

    def set_cube_initial(self, data: mujoco.MjData, cube: dict) -> None:
        if cube["jnt"] >= 0 and self.model.jnt_type[cube["jnt"]] == mujoco.mjtJoint.mjJNT_FREE:
            adr = cube["qadr"]
            data.qpos[adr:adr + 3] = cube["init"]
            data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]

    def set_all_cubes_initial(self, data: mujoco.MjData) -> None:
        for cube in self.cubes:
            self.set_cube_initial(data, cube)

    def set_ctrl(self, q6: np.ndarray) -> None:
        for act, val in zip(self.act_ids, q6):
            self.data.ctrl[act] = val

    def reset_home(self, home: np.ndarray) -> None:
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        # Explicit state too: a keyframe authored before a cube freejoint
        # existed cannot be trusted to address qpos/ctrl correctly.
        self.set_arm(self.data, home)
        self.set_all_cubes_initial(self.data)
        mujoco.mj_forward(self.model, self.data)
        self.set_ctrl(home)

    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def body_pos(self, body_id: int) -> np.ndarray:
        return self.data.xpos[body_id].copy()

    def cube_pos(self, cube: dict) -> np.ndarray:
        return self.body_pos(cube["id"])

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
        self.set_all_cubes_initial(s)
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
        self.set_all_cubes_initial(s)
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
            for guess in rng.uniform(self.lo[:5], self.hi[:5], (16, 5)):
                x, score, err = attempt(guess)
                if score < best_score:
                    best_x, best_score, best_err = x, score, err
                if best_err <= tol:
                    break
        if tol < best_err <= 0.004:
            # Marginal point (e.g. mid-transit near a joint limit): a few mm
            # of path deviation is harmless; grasp/place points chained from
            # their neighbours converge to <<1 mm when reachable.
            print(f"  WARNING: IK target {np.round(target, 4).tolist()} accepted at "
                  f"{best_err * 1e3:.1f} mm error (tol {tol * 1e3:.1f} mm)")
            return best_x
        if best_err > tol:
            raise RuntimeError(f"IK failed for target {np.round(target, 4).tolist()}: "
                               f"position error {best_err * 1e3:.1f} mm")
        return best_x


def apply_recorded_placement(scene: Scene, meta: dict, home: np.ndarray,
                             settle_s: float) -> None:
    """Move cubes/target to a recorded episode's placement (replay).

    Dataset trajectory JSONs carry ``meta.placement`` / ``meta.settled_cube_m``
    / ``meta.target_m``; the waypoints were planned for those positions, so
    replay must restore them before executing -- otherwise the arm follows
    the recorded joint trajectory in the default scene while the cubes sit
    elsewhere (the classic "robot moves in a different scene" replay bug).
    Settled positions are preferred (they are where the planner aimed);
    sampled ``placement`` xy + yaws are the fallback. Legacy trajectories
    without placement meta keep the scene defaults, with a warning.
    """
    placement = meta.get("placement") or {}
    settled = meta.get("settled_cube_m") or []
    target_m = meta.get("target_m")
    if not placement and not settled:
        print("WARNING replay: trajectory meta has no placement/settled_cube_m "
              "-- cubes/target stay at scene defaults, so the recorded "
              "waypoints will not match the displayed positions (legacy "
              "trajectory JSON?).")
        scene.reset_home(home)
        return
    m = scene.model
    txy = (list(target_m[:2]) if target_m is not None
           else placement.get("target_xy"))
    if txy is not None:  # target body is static: move model body_pos, keep z
        m.body_pos[scene.target_id][0:2] = txy
    cube_xys = placement.get("cube_xys") or []
    for i, cube in enumerate(scene.cubes):
        if i < len(settled):
            xyz = np.array(settled[i], dtype=float)
        elif i < len(cube_xys):
            xyz = np.array([cube_xys[i][0], cube_xys[i][1],
                            float(cube["init"][2])])
        else:
            continue
        cube["init"] = xyz
        m.body_pos[cube["id"]] = xyz
    scene.reset_home(home)
    for cube, yaw in zip(scene.cubes, placement.get("cube_yaws") or []):
        adr = cube["qadr"]
        scene.data.qpos[adr + 3:adr + 7] = [float(np.cos(yaw / 2)), 0.0, 0.0,
                                            float(np.sin(yaw / 2))]
    mujoco.mj_forward(m, scene.data)
    scene.set_ctrl(home)
    for _ in range(round(settle_s / m.opt.timestep)):
        mujoco.mj_step(m, scene.data)
    print("Replay placement: target="
          f"{np.round(scene.body_pos(scene.target_id), 4).tolist()} cubes="
          + ", ".join(f"{c['name']}={np.round(scene.cube_pos(c), 4).tolist()}"
                      for c in scene.cubes))


def plan_trajectory(scene: Scene, home: np.ndarray, cube_xyzs: list[np.ndarray],
                    target_xyz: np.ndarray, args, defaults: dict) -> tuple[list[dict], list[dict]]:
    """Cartesian stage plan for every cube -> per-control-step joint targets.

    Cube ``i`` rests on ``support_top`` (target top plus the sizes of the
    cubes below it), so its place point rises by one cube size per level,
    while its xy stays at the target centre: cube 2 stacks on cube 1.
    """
    control_hz = args.control_hz
    target_top_z = float(target_xyz[2] + scene.target_half[2])
    opened, closed = args.open_rad, args.closed_rad
    scale = args.duration_scale
    # Precision-stage slowdown (grasp-fix data): descend/grasp/lower/release
    # get more control steps so the policy sees (and must imitate) a slower,
    # more deliberate close/release. Default 1.0 = legacy timing.
    gscale = float(getattr(args, "grasp_duration_scale", 1.0))
    # Recovery demos: first grasp attempt is deliberately offset by
    # recovery_offset_m in +x (default 0.04 m clears the cube footprint, so
    # the gripper closes on empty air without pushing the cube -- 0.02 m was
    # physics-verified to shove the cube ~25 mm and break the re-grasp), the
    # gripper retreats and opens, then the normal approach+grasp follows.
    # Teaches "miss -> back off -> re-approach" instead of jittering in place.
    recovery = bool(getattr(args, "recovery_enabled", False))
    rec_off = float(getattr(args, "recovery_offset_m", 0.04))

    # Per-cube grasp/place/carry points (TCP goal points, single-cube convention).
    per_cube = []
    support_top = target_top_z
    for cube, cube_xyz in zip(scene.cubes, cube_xyzs):
        half = cube["half"]
        grasp = cube_xyz + np.array([0.0, 0.0, args.grasp_z_offset])
        place = np.array([target_xyz[0], target_xyz[1],
                          support_top + half[2] - args.grasp_z_offset + args.place_extra])
        carry_z = max(grasp[2] + args.clearance, place[2] + args.carry_margin)
        per_cube.append({
            "cube": cube["name"], "grasp": grasp, "place": place,
            "above_grasp": np.array([grasp[0], grasp[1], grasp[2] + args.clearance]),
            "carry": np.array([grasp[0], grasp[1], carry_z]),
            "above_place": np.array([place[0], place[1], carry_z]),
            "support_top": support_top,
        })
        support_top += 2.0 * float(half[2])

    stages: list[tuple] = []  # (stage name, cube name, level, goal, grip, duration)
    for level, pc in enumerate(per_cube):
        p = f"c{level + 1}_"
        if level > 0:
            safe_z = max(per_cube[level - 1]["carry"][2], pc["carry"][2],
                         pc["above_grasp"][2]) + args.transit_extra
            stages.append((p + "transit", pc["cube"], level,
                           np.array([pc["grasp"][0], pc["grasp"][1], safe_z]),
                           opened, 3.0 * scale))
        # Gentler final descent/release when stacking onto a cube than onto the target.
        lower_dur = (2.5 if level == 0 else 3.5) * scale * gscale
        release_dur = (1.5 if level == 0 else 2.0) * scale * gscale
        if recovery:
            off = np.array([rec_off, 0.0, 0.0])
            stages += [
                (p + "recover_approach", pc["cube"], level,
                 pc["above_grasp"] + off, opened, 2.0 * scale),
                (p + "recover_descend", pc["cube"], level,
                 pc["grasp"] + off, opened, 2.0 * scale * gscale),
                (p + "recover_grasp", pc["cube"], level,
                 pc["grasp"] + off, closed, 1.2 * scale * gscale),
                (p + "recover_lift", pc["cube"], level,
                 pc["above_grasp"] + off, closed, 1.8 * scale),
                (p + "recover_open", pc["cube"], level,
                 pc["above_grasp"] + off, opened, 1.0 * scale),
            ]
        stages += [
            (p + "approach", pc["cube"], level, pc["above_grasp"], opened, 3.0 * scale),
            (p + "descend", pc["cube"], level, pc["grasp"], opened, 2.5 * scale * gscale),
            (p + "grasp", pc["cube"], level, pc["grasp"], closed, 1.5 * scale * gscale),
            (p + "lift", pc["cube"], level, pc["carry"], closed, 2.5 * scale),
            (p + "transfer", pc["cube"], level, pc["above_place"], closed, 3.5 * scale),
            (p + "lower", pc["cube"], level, pc["place"], closed, lower_dur),
            (p + "release", pc["cube"], level, pc["place"], opened, release_dur),
            (p + "retreat", pc["cube"], level, pc["above_place"], opened, 2.5 * scale),
        ]
        if level + 1 < len(per_cube):
            stages.append((p + "settle", pc["cube"], level, pc["above_place"],
                           opened, 1.0 * scale))
    last = per_cube[-1]
    stages.append((f"c{len(per_cube)}_settle", last["cube"], len(per_cube) - 1,
                   last["above_place"], opened, 2.0 * scale))

    gap_off = scene.measure_gap_offset(home[:5], opened)
    print(f"Pad-gap centre offset from tcp (site frame, jaw open): "
          f"{np.round(gap_off, 4).tolist()} m -- IK aims this point at the cube/target xy")
    start_xyz, start_axis, _, _ = scene.fk(home[:5], home[5])
    prev_xyz, prev_axis = start_xyz.copy(), start_axis.copy()
    prev_grip = float(home[5])
    prev_q = home.copy()
    waypoints: list[dict] = []
    goals: list[dict] = []

    for name, cube_name, level, goal, grip_goal, duration in stages:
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
                              "cube": cube_name,
                              "ctrl_rad": [round(float(v), 6) for v in q6],
                              "tcp_m": [round(float(v), 6) for v in tcp]})
            prev_q = q6
        goals.append({"stage": name, "cube": cube_name, "level": level,
                      "goal_m": [round(float(v), 4) for v in goal],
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
    cube_start = {c["name"]: scene.cube_pos(c) for c in scene.cubes}
    cube_z_max = {n: float(p[2]) for n, p in cube_start.items()}
    print(f"Settled cubes " + ", ".join(
              f"{n}={np.round(p, 4).tolist()}" for n, p in cube_start.items())
          + f"; executing {len(waypoints)} control steps "
            f"({(1 / args.control_hz) * 1e3:.0f} ms, {nsub} substeps)")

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

    capture_bases = {"descend", "grasp", "lift", "lower", "release", "settle"}
    render_dir = scene.xml_parent / "stack_renders"
    for i, wp in enumerate(waypoints):
        scene.set_ctrl(np.array(wp["ctrl_rad"]))
        for _ in range(nsub):
            mujoco.mj_step(m, scene.data)
        for c in scene.cubes:
            cube_z_max[c["name"]] = max(cube_z_max[c["name"]], float(scene.cube_pos(c)[2]))
        if gif_renderer is not None and (i % args.gif_every == 0 or i + 1 == len(waypoints)):
            capture_gif()
        base = wp["stage"].rsplit("_", 1)[-1]
        if base in capture_bases and (i + 1 == len(waypoints)
                                      or waypoints[i + 1]["stage"] != wp["stage"]):
            print(f"  [{wp['t']:>5.1f}s] end {wp['stage']:<16s} "
                  f"tcp={np.round(scene.data.site_xpos[scene.tcp_id], 3).tolist()} " +
                  " ".join(f"{c['name']}={np.round(scene.cube_pos(c), 3).tolist()}"
                           for c in scene.cubes))
            if not args.no_render and not getattr(args, "gif", None):
                print(f"    saved {render(scene, 'main_cam', render_dir, f'end_{wp['stage']}')}")
        if (wp["stage"].endswith("settle") and i + 1 == len(waypoints) and not args.no_render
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


def verify(scene: Scene, info: dict, label: str, args) -> bool:
    """Cube 1 on the target, every higher cube centred on the cube below it."""
    target_xyz = scene.body_pos(scene.target_id)
    target_top_z = float(target_xyz[2] + scene.target_half[2])
    print(f"\n{label} target centre {np.round(target_xyz, 4).tolist()} m, "
          f"top z={target_top_z:.4f} m")
    ok = True
    below_pos, support_top = None, target_top_z
    for level, cube in enumerate(scene.cubes):
        end = scene.cube_pos(cube)
        half = cube["half"]
        rest_z = support_top + float(half[2])
        dx, dy = float(end[0] - target_xyz[0]), float(end[1] - target_xyz[1])
        on_target = (abs(dx) <= float(scene.target_half[0] - half[0]) + 0.005
                     and abs(dy) <= float(scene.target_half[1] - half[1]) + 0.005)
        z_ok = abs(float(end[2]) - rest_z) < 0.01
        if level == 0:
            placed = on_target and z_ok
            detail = (f"planar error vs target dx={dx * 1e3:+.1f} mm dy={dy * 1e3:+.1f} mm")
        else:
            off = float(np.linalg.norm(end[:2] - below_pos[:2]))
            placed = z_ok and off <= args.stack_tol
            detail = (f"planar offset vs cube below {off * 1e3:.1f} mm "
                      f"(tol {args.stack_tol * 1e3:.0f} mm), "
                      f"dx={dx * 1e3:+.1f} mm dy={dy * 1e3:+.1f} mm vs target")
        print(f"  cube{level + 1} '{cube['name']}': "
              f"{np.round(info['cube_start'][cube['name']], 4).tolist()} -> "
              f"{np.round(end, 4).tolist()} m (max z {info['cube_z_max'][cube['name']]:.4f} m), "
              f"{detail}, expected rest z={rest_z:.4f} m -> "
              f"{'OK' if placed else 'NOT placed'}")
        ok = ok and placed
        below_pos, support_top = end, rest_z + float(half[2])
    print("  RESULT:", "all cubes stacked on the target" if ok else
          "stack is NOT stably placed -- try --duration-scale 1.5, a different "
          "--grasp-z-offset / --open-rad / --second-cube-pos, more "
          "--place-extra, or check stack_renders/")
    return ok


def _vec3(text: str, what: str) -> np.ndarray:
    v = np.fromstring(text, sep=" ")
    if v.size != 3:
        raise argparse.ArgumentTypeError(f"{what} needs 3 comma/space separated floats, got {text!r}")
    return v


def main() -> int:
    defaults = load_defaults()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default=str(DEFAULT_XML))
    ap.add_argument("--cubes", default="blue_cube,blue_cube_2",
                    help="cube body names, comma separated, in placement order "
                         "(first = bottom of stack, second = top)")
    ap.add_argument("--second-cube-pos", type=lambda s: _vec3(s.replace(",", " "), "--second-cube-pos"),
                    default=None, metavar="X,Y,Z",
                    help="absolute start pos of an auto-cloned 2nd cube (default: cube1 + --second-cube-offset)")
    ap.add_argument("--second-cube-offset", type=lambda s: _vec3(s.replace(",", " "), "--second-cube-offset"),
                    default=np.array([-0.09, 0.0, 0.0]), metavar="DX,DY,DZ",
                    help="start offset of an auto-cloned 2nd cube rel. to cube 1 "
                         "(default -0.09,0,0: same row as cube 1/target, clear of the wrist_flex limit)")
    ap.add_argument("--target", default="red_target")
    ap.add_argument("--cube-color", type=_rgb_arg, default=None, metavar="R,G,B",
                    help="cube 1 (darker) colour 0-255 (default: replayed meta colour, else real rgb(42,96,171))")
    ap.add_argument("--cube2-color", type=_rgb_arg, default=None, metavar="R,G,B",
                    help="cube 2 (lighter) colour 0-255 (default: replayed meta colour, else rgb(69,129,214))")
    ap.add_argument("--target-color", type=_rgb_arg, default=None, metavar="R,G,B",
                    help="target colour 0-255 (default: replayed meta colour, else real rgb(202,50,60))")
    ap.add_argument("--plan-only", action="store_true", help="compute + save the trajectory, do not simulate it")
    ap.add_argument("--replay", metavar="JSON", help="execute a previously saved trajectory JSON")
    ap.add_argument("--out", default=None, help="trajectory JSON path (default: <scene dir>/stack_trajectory.json)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--gif", nargs="?", const="sim/scene/blender_export/stack.gif",
                    default=None, metavar="PATH",
                    help="also save an animated main_cam GIF of the execution")
    ap.add_argument("--gif-every", type=int, default=2,
                    help="capture a GIF frame every N control steps (default 2 = 0.2 s)")
    ap.add_argument("--gif-width", type=int, default=640, help="GIF width in pixels")
    ap.add_argument("--control-hz", type=int, default=defaults["control_hz"])
    ap.add_argument("--clearance", type=float, default=defaults["clearance"], help="approach height above grasp point, m")
    ap.add_argument("--carry-margin", type=float, default=0.02,
                    help="carry height above the place point (when above grasp+clearance), m")
    ap.add_argument("--transit-extra", type=float, default=0.0,
                    help="extra height of the empty-gripper transit between cubes, m "
                         "(keep small: high tool-down points can hit the wrist_flex limit)")
    ap.add_argument("--grasp-z-offset", type=float, default=0.0, help="TCP z relative to cube centre at grasp, m")
    ap.add_argument("--place-extra", type=float, default=0.002, help="extra height above the support top at placing, m")
    ap.add_argument("--stack-tol", type=float, default=0.012,
                    help="max planar offset between stacked cubes for success, m")
    ap.add_argument("--open-rad", type=float, default=defaults["open_rad"])
    ap.add_argument("--closed-rad", type=float, default=defaults["closed_rad"])
    ap.add_argument("--duration-scale", type=float, default=1.0, help="multiply all stage durations (slower)")
    ap.add_argument("--grasp-duration-scale", type=float, default=1.0,
                    help="multiply only precision-stage durations (descend/grasp/lower/release)")
    ap.add_argument("--roll-pref", type=float, default=0.0, help="preferred wrist_roll, rad (0 = home branch)")
    ap.add_argument("--gripper-force", type=float, default=None,
                    help="override gripper actuator force limit, N·m (default: scene value)")
    ap.add_argument("--settle-s", type=float, default=0.5, help="home settle time before planning/executing, s")
    args = ap.parse_args()

    cube_names = [n.strip() for n in args.cubes.split(",") if n.strip()]
    if not cube_names or len(set(cube_names)) != len(cube_names):
        ap.error(f"--cubes must list >=1 unique cube names, got {args.cubes!r}")

    xml_path = ensure_cube_scene(Path(args.xml), cube_names,
                                 args.second_cube_pos, args.second_cube_offset)
    scene = Scene(xml_path, cube_names, args.target, gripper_force=args.gripper_force)
    scene.xml_parent = xml_path.parent
    home = defaults["home"]
    out_path = Path(args.out) if args.out else xml_path.parent / "stack_trajectory.json"

    if args.replay:
        traj = json.loads(Path(args.replay).read_text())
        waypoints = traj["waypoints"] if isinstance(traj, dict) else traj
        meta = traj.get("meta", {}) if isinstance(traj, dict) else {}
        if meta.get("gripper_force") is not None and args.gripper_force is None:
            f = float(meta["gripper_force"])
            scene.model.actuator_forcerange[scene.act_ids[5]] = [-f, f]
            print(f"Applying saved gripper force override ±{f} N·m from trajectory meta")
        meta_cubes = meta.get("cubes_rgb255")
        meta_target = meta.get("target_rgb255")
        if (meta_cubes and len(meta_cubes) == len(scene.cubes)
                and args.cube_color is None and args.cube2_color is None):
            cube_rgbs = [tuple(c) for c in meta_cubes]
        else:
            first = (args.cube_color or (tuple(meta_cubes[0]) if meta_cubes else None)
                     or DEFAULT_CUBE_RGB255)
            second = (args.cube2_color
                      or (tuple(meta_cubes[1]) if meta_cubes and len(meta_cubes) > 1 else None)
                      or DEFAULT_CUBE2_RGB255)
            cube_rgbs = ([first, second] + [first] * len(scene.cubes))[:len(scene.cubes)]
        target_rgb = (args.target_color or (tuple(meta_target) if meta_target else None)
                      or DEFAULT_TARGET_RGB255)
        scene.apply_colors(cube_rgbs, target_rgb)
        print(f"Replay colours: cubes_rgb255={[list(c) for c in cube_rgbs]} "
              f"target_rgb255={list(target_rgb)}")
        apply_recorded_placement(
            scene, meta, np.array(meta.get("home_rad", home), dtype=float),
            args.settle_s)
        info = execute(scene, waypoints, args, args.settle_s)
        return 0 if verify(scene, info, "Replay result:", args) else 2

    scene.reset_home(home)
    if not args.plan_only:
        m = scene.model
        for _ in range(round(args.settle_s / m.opt.timestep)):
            mujoco.mj_step(m, scene.data)
    cube_xyzs = [scene.cube_pos(c) for c in scene.cubes]
    target_xyz = scene.body_pos(scene.target_id)
    for cube, xyz in zip(scene.cubes, cube_xyzs):
        if abs(float(xyz[2]) - float(cube["init"][2])) > 0.003:
            print(f"  NOTE '{cube['name']}' settled to {np.round(xyz, 4).tolist()} m "
                  f"(init {np.round(cube['init'], 4).tolist()}); planning from settled pos")
    print("Cubes " + ", ".join(
              f"{c['name']}={np.round(x, 4).tolist()} (half {c['half'].tolist()})"
              for c, x in zip(scene.cubes, cube_xyzs))
          + f", target {np.round(target_xyz, 4).tolist()} m "
            f"(half sizes {scene.target_half.tolist()})")

    waypoints, goals = plan_trajectory(scene, home, cube_xyzs, target_xyz, args, defaults)
    print("\nPlanned stage goals (joint targets in URDF radians, "
          "order: " + ", ".join(JOINTS) + "):")
    for g in goals:
        print(f"  {g['stage']:<16s} cube={g['cube']:<14s} -> {g['goal_m']} "
              f"gripper={g['gripper_rad']:+.2f} ({g['duration_s']:.1f}s) q={g['q_rad']}")
    print(f"Trajectory: {len(waypoints)} samples @ {args.control_hz} Hz "
          f"({len(waypoints) / args.control_hz:.1f} s)")

    cube_rgb = args.cube_color or DEFAULT_CUBE_RGB255
    cube2_rgb = args.cube2_color or DEFAULT_CUBE2_RGB255
    cube_rgbs = ([cube_rgb, cube2_rgb] + [cube_rgb] * len(scene.cubes))[:len(scene.cubes)]
    target_rgb = args.target_color or DEFAULT_TARGET_RGB255
    scene.apply_colors(cube_rgbs, target_rgb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": {"xml": str(xml_path), "cubes": [{"name": c["name"], "start_m": x.tolist()}
                                                 for c, x in zip(scene.cubes, cube_xyzs)],
                 "cubes_rgb255": [list(c) for c in cube_rgbs],
                 "target_rgb255": list(target_rgb),
                 "target": args.target,
                 "control_hz": args.control_hz, "home_rad": home.tolist(),
                 "target_m": target_xyz.tolist(),
                 "gripper_force": args.gripper_force,
                 "grasp_z_offset": args.grasp_z_offset,
                 "place_extra": args.place_extra,
                 "open_rad": args.open_rad, "closed_rad": args.closed_rad,
                 "duration_scale": args.duration_scale,
                 "second_cube_pos": None if args.second_cube_pos is None else args.second_cube_pos.tolist(),
                 "second_cube_offset": args.second_cube_offset.tolist(),
                 "joint_order": list(JOINTS), "stage_goals": goals},
        "waypoints": waypoints}, indent=2))
    print(f"Saved trajectory to {out_path}")

    if args.plan_only:
        print("Plan-only: not simulated. Run without --plan-only to execute it, "
              "or --replay the JSON.")
        return 0
    info = execute(scene, waypoints, args, args.settle_s)
    return 0 if verify(scene, info, "Execution result:", args) else 2


if __name__ == "__main__":
    sys.exit(main())
