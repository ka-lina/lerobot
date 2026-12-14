"""Load the converted tabletop scene + SO-101, hold/move the arm, render PNGs.

    .venv/bin/python sim/run_with_robot.py
    .venv/bin/python sim/run_with_robot.py --pan-deg 40 --seconds 2

``ctrl`` is six absolute joint-position targets in URDF radians, in model
order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll,
gripper (same names/order as the LeRobot SO-101 follower; hardware
``<joint>.pos`` values are degrees, so convert with rad = deg * pi/180 and
mind your calibration zero offset).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "sim/scene/blender_export/scene_with_robot.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", default=str(SCENE))
    ap.add_argument("--pan-deg", type=float, default=0.0, help="shoulder_pan target offset from home, degrees")
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out-dir", default=str(ROOT / "sim/scene/blender_export"))
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)  # home pose from configs/default.json
    target = data.ctrl.copy()
    target[JOINTS.index("shoulder_pan")] += math.radians(args.pan_deg)
    data.ctrl[:] = target

    steps = round(args.seconds / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)

    tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    print("qpos (rad):", {j: round(float(data.qpos[i]), 4) for i, j in enumerate(JOINTS)})
    print("ctrl (rad):", {j: round(float(data.ctrl[i]), 4) for i, j in enumerate(JOINTS)})
    print("tcp world (m):", [round(float(v), 4) for v in data.site_xpos[tcp]])
    print("contacts:", data.ncon)

    out = Path(args.out_dir)
    for cam in ("main_cam", "wrist_cam"):
        r = mujoco.Renderer(model, height=720, width=1280)
        r.update_scene(data, camera=cam)
        path = out / f"render_with_robot_{cam}.png"
        Image.fromarray(r.render()).save(path)
        print("saved", path)


if __name__ == "__main__":
    main()
