"""Add the LeRobot SO-101 follower to the converted MuJoCo tabletop scene.

Reads the pinned SO-101 URDF + STLs (TheRobotStudio/SO-ARM100, fetched by
``so101-pick-place`` into ``so101-pick-place/data/robot/``), translates the
URDF link/joint tree to MJCF (mesh geoms, inertial, hinge joints, position
servos using the gains/effort limits from ``so101-pick-place/configs/default.json``),
welds the base onto the tabletop (``z = groundplane_in_sim.point[2]`` from
``scene.json``), and merges it into a copy of the converted scene.

Outputs (regenerable, never touches the inputs):
  * ``sim/robot/so101/assets/*.stl``        copied meshes (self-contained)
  * ``sim/robot/so101/so101.xml``            standalone robot-only model
  * ``sim/scene/blender_export/scene_with_robot.xml``   scene + robot

Usage:
    .venv/bin/python sim/add_so101_to_scene.py
    .venv/bin/python sim/add_so101_to_scene.py --pos -0.32 -0.26 --yaw-deg -90

Joint/actuator order (model order, also the LeRobot SO-101 order):
    shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
All angles are URDF joint radians (``qpos`` / actuator ``ctrl``). A ``home``
keyframe holds the Isaac home pose. Sites: ``tcp`` (gripper tool point,
``tool_offset`` from the course config), camera ``wrist_cam`` on gripper_link.

Notes / known limitations:
  * The merged scene switches the integrator to ``implicitfast`` (RK4 limit-cycles
    with these stiff servos on tiny link inertias) and emits joint ranges in
    degrees (scene.xml compiler is angle="degree"; the standalone is radians).
  * Finger collision uses fitted pad boxes (see FINGER_COLLIDERS); the mesh hulls
    bridge the finger brackets and shove cubes away on descent.
  * Verified: FK matches the URDF kinematics to ~3e-7 m; servos track home/pan
    targets to <=0.01 rad; the course expert picks up a 3 cm cube. The moving
    pad is pre-rotated in FINGER_COLLIDERS so its face is parallel to the fixed
    pad at the jaw angle where it stalls on a cube (tuned for the 40 mm scene
    cube, grip ~0.3 rad; verified placing at 30/40/50 mm and gripper force
    limits 0.25/0.5 N m). Without the pre-rotation the moving face sits ~19 deg
    off parallel at stall, catches only the cube's top edge, and the wedge
    component squeezes the cube down and out during lift/transfer.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
JOINT_ARMATURE = {"shoulder_pan": "0.001", "shoulder_lift": "0.001", "elbow_flex": "0.001",
                  "wrist_flex": "0.001", "wrist_roll": "0.002", "gripper": "0.002"}
# Finger collision: a single convex hull bridges the L-shaped finger brackets
# (fills the notch), making fingers effectively ~1 cm too thick and pushing
# cubes out on descent. Use fitted box colliders on the distal pad AABBs
# (measured from the pinned STLs in link frames); meshes stay visual-only.
# The moving pad carries a quat: pre-rotated -0.32 rad about the jaw link Z
# (gripper axis) so its face is parallel to the fixed pad at the jaw stall
# angle on a cube (grip ~0.3 rad for the 40 mm scene cube). Axis-aligned in
# the link frame, the face would end up ~19 deg off parallel at stall, catch
# only the cube top edge, and wedge-squeeze the cube out (see module docstring).
FINGER_COLLIDERS = {
    # mesh stem: (link, box pos, box halfsize, box quat wxyz or None)
    "wrist_roll_follower_so101_v1": ("gripper_link", (-0.018, 0.0, -0.0825), (0.010, 0.008, 0.0225), None),
    "moving_jaw_so101_v1": ("moving_jaw_so101_v1_link", (-0.002, -0.064, 0.0195), (0.006, 0.018, 0.0075),
                            (0.987227, 0.0, 0.0, -0.159318)),
}
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URDF = ROOT / "so101-pick-place/data/robot/Simulation/SO101/so101_new_calib.urdf"
DEFAULT_CONFIG = ROOT / "so101-pick-place/configs/default.json"
DEFAULT_SCENE_JSON = ROOT / "sim/scene/scene.json"
DEFAULT_SCENE_XML = ROOT / "sim/scene/blender_export/scene.xml"
ROBOT_DIR = ROOT / "sim/robot/so101"
ASSETS_DIR = ROBOT_DIR / "assets"


def vec(text, n=3):
    v = np.fromstring(text or " ".join(["0"] * n), sep=" ")
    return v if v.size == n else np.r_[v, np.zeros(n - v.size)]


def quat_wxyz(rpy):
    """URDF rpy -> MJCF quat (wxyz). scipy intrinsic 'xyz' == URDF fixed-axis rpy."""
    q = Rotation.from_euler("xyz", rpy).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


def fmt(v):
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def base_min_z(urdf_path, urdf_root):
    """Lowest point of base_link geometry, in the URDF base frame."""
    try:
        import trimesh
    except ImportError:
        return -0.0024  # measured for this URDF revision
    mins = []
    for link in urdf_root.findall("link"):
        if link.get("name") != "base_link":
            continue
        for vis in link.findall("visual"):
            o = vis.find("origin")
            mesh = trimesh.load(urdf_path.parent / vis.find("geometry/mesh").get("filename"), process=False)
            verts = mesh.vertices @ Rotation.from_euler(
                "xyz", vec(o.get("rpy"))).as_matrix().T + vec(o.get("xyz"))
            mins.append(verts.min(axis=0))
    return float(np.min(mins, axis=0)[2])


def camera_quat(position, target):
    """MuJoCo/USD camera quat (right, up, backward columns) looking at target. Same axes in both."""
    back = np.asarray(position, float) - target
    back /= np.linalg.norm(back)
    up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(up, back)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(up, back); right /= np.linalg.norm(right)
    up = np.cross(back, right)
    q = Rotation.from_matrix(np.column_stack((right, up, back))).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


def build_robot(urdf_path, cfg, ground_z, pos_xy, yaw_deg, mesh_prefix, z_eps=0.0005, file_angle="radian"):
    # joint range / ctrlrange in the file follow the *file's* compiler angle:
    # the merged scene.xml uses angle="degree", the standalone model radians.
    ang = 180.0 / math.pi if file_angle == "degree" else 1.0
    """Return (asset_elems, root_body_elem, actuator_elem, keyframe_elem, joint_order)."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = urdf_path.parent

    links = {l.get("name"): l for l in root.findall("link")}
    joint_of_child = {}
    children = {}
    for j in root.findall("joint"):
        child, parent = j.find("child").get("link"), j.find("parent").get("link")
        joint_of_child[child] = j
        children.setdefault(parent, []).append((child, j))
    root_link = next(n for n in links if n not in joint_of_child)

    materials = {m.get("name"): m.find("color").get("rgba") for m in root.findall("material")}
    # scale <1: pure-white prints clip to flat white under the scene headlight (ambient 0.85)
    printed = [0.88 * c for c in cfg["robot"]["printed_color"]] + [1.0]
    mat_map = {}  # urdf material name -> mjcf name
    asset_elems = []
    mesh_names = {}
    for name, rgba in materials.items():
        mj = {"3d_printed": "printed_mat", "sts3215": "servo_mat"}.get(name, name + "_mat")
        mat_map[name] = mj
        use = fmt(printed if name == "3d_printed" else vec(rgba, 4))
        e = ET.Element("material", {"name": mj, "rgba": use, "specular": "0.1", "shininess": "0.2"})
        asset_elems.append(e)

    def mesh_name(fname):
        if fname not in mesh_names:
            stem = Path(fname).stem
            mesh_names[fname] = stem
            asset_elems.append(ET.Element("mesh", {
                "name": stem, "file": mesh_prefix + Path(fname).name, "maxhullvert": "256"}))
        return mesh_names[fname]

    # Sites to attach to a link body from fixed leaf joints (TCP marker link).
    pending_sites = {}

    def make_body(link_name):
        link = links[link_name]
        body = ET.Element("body", {"name": link_name})
        j = joint_of_child.get(link_name)
        if j is not None and j.get("type") == "revolute":
            lim = j.find("limit")
            je = ET.SubElement(body, "joint", {
                "name": j.get("name"), "type": "hinge",
                "axis": fmt(vec(j.find("axis").get("xyz"))),
                "limited": "true",
                "range": f"{float(lim.get('lower')) * ang:.6g} {float(lim.get('upper')) * ang:.6g}",
                # Reflected rotor inertia of the STS3215 gearmotors. Without it the
                # distal joints (M~1e-5) oscillate: wn*dt > 1 at kp=8..15, dt=0.002.
                "armature": JOINT_ARMATURE.get(j.get("name"), "0"),
            })
            je.set("damping", "0.01")
        # inertial
        iner = link.find("inertial")
        if iner is not None:
            mass = float(iner.find("mass").get("value"))
            if mass > 1e-6:
                o = iner.find("origin")
                i = iner.find("inertia")
                ET.SubElement(body, "inertial", {
                    "pos": fmt(vec(o.get("xyz"))), "mass": f"{mass:.6g}",
                    # MuJoCo fullinertia order is (Ixx Iyy Izz Ixy Ixz Iyz)
                    "fullinertia": " ".join(i.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
                })
        # geoms from visuals (this URDF repeats the same mesh as collision)
        seen = set()
        for vis in link.findall("visual"):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            fname = mesh_el.get("filename")
            o = vis.find("origin")
            key = (fname, o.get("xyz"), o.get("rpy"))
            if key in seen:
                continue
            seen.add(key)
            mat = vis.find("material")
            mj_mat = mat_map[mat.get("name")] if mat is not None else "printed_mat"
            finger = FINGER_COLLIDERS.get(Path(fname).stem)
            visual_only = finger is not None and finger[0] == link_name
            ET.SubElement(body, "geom", {
                "name": f"{link_name}_{len(seen)}", "type": "mesh", "mesh": mesh_name(fname),
                "material": mj_mat, "pos": fmt(vec(o.get("xyz"))), "quat": fmt(quat_wxyz(vec(o.get("rpy")))),
                # contype 2 / conaffinity 1: collides with table+objects (1/1), not with itself
                "contype": "0" if visual_only else "2",
                "conaffinity": "0" if visual_only else "1",
                "friction": "1.2 1.0 0.01",
                "condim": "3",
            })
            if visual_only:
                _, bpos, bsize, bquat = finger
                pad_attrs = {
                    "name": f"{link_name}_pad", "type": "box", "size": fmt(bsize),
                    "pos": fmt(bpos), "material": mj_mat,
                    # group 2 = collision-only: renderers that hide group 2 show the
                    # tapered STL fingers instead of these protruding boxes (see
                    # generate_trajectory._render_option); collision is unaffected.
                    "group": "2",
                    "contype": "2", "conaffinity": "1", "friction": "1.2 1.0 0.01", "condim": "3",
                }
                if bquat is not None:
                    pad_attrs["quat"] = fmt(bquat)
                ET.SubElement(body, "geom", pad_attrs)
        for site_name, pos, quat in pending_sites.pop(link_name, []):
            ET.SubElement(body, "site", {"name": site_name, "pos": fmt(pos), "quat": fmt(quat), "size": "0.002", "rgba": "0 0 0 0"})
        if link_name == "gripper_link":
            wc = cfg["cameras"]["wrist"]
            fovy = math.degrees(2 * math.atan(cfg["cameras"]["horizontal_aperture_m"] / (2 * cfg["cameras"]["focal_length_m"])))
            ET.SubElement(body, "camera", {
                "name": "wrist_cam", "pos": fmt(wc["position"]),
                "quat": fmt(camera_quat(np.array(wc["position"]), np.array(wc["look_at"]))),
                "fovy": f"{fovy:.4f}"})
        for child, joint in children.get(link_name, []):
            if joint.get("type") == "fixed":
                # Geometry-free leaf (gripper_frame_link): fold into a site on the parent.
                assert not children.get(child) and links[child].find("visual") is None
                o = joint.find("origin")
                xyz, rpy = vec(o.get("xyz")), vec(o.get("rpy"))
                tool = np.array(cfg["robot"]["tool_offset"], float)
                pos = xyz + Rotation.from_euler("xyz", rpy).as_matrix() @ tool
                pending_sites.setdefault(link_name, []).append(("tcp", pos, quat_wxyz(rpy)))
                continue
            o = joint.find("origin")
            child_body = make_body(child)
            child_body.set("pos", fmt(vec(o.get("xyz"))))
            child_body.set("quat", fmt(quat_wxyz(vec(o.get("rpy")))))
            body.append(child_body)
        # fixed-leaf sites (tcp) were registered while processing children above
        for site_name, pos, quat in pending_sites.pop(link_name, []):
            ET.SubElement(body, "site", {"name": site_name, "pos": fmt(pos), "quat": fmt(quat), "size": "0.002", "rgba": "0 0 0 0"})
        return body

    root_body = make_body(root_link)
    min_z = base_min_z(urdf_path, root)
    z = ground_z - min_z + z_eps
    yaw = Rotation.from_euler("z", math.radians(yaw_deg)).as_quat()
    root_body.set("pos", f"{pos_xy[0]:.6g} {pos_xy[1]:.6g} {z:.6g}")
    root_body.set("quat", fmt([yaw[3], yaw[0], yaw[1], yaw[2]]))
    root_body.set("name", "so101_base")  # welded: no joint -> static
    # root link keeps its URDF name visible in the body above via comment-free rename:
    root_body.set("name", "so101_base")

    # joint order = depth-first body order (linear chain for SO-101)
    joint_order = []

    def walk(body):
        for el in body:
            if el.tag == "joint":
                joint_order.append(el.get("name"))
            walk(el)
    walk(root_body)

    limits = {}
    for j in root.findall("joint"):
        if j.get("type") == "revolute":
            lim = j.find("limit")
            limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))

    actuator = ET.Element("actuator")
    for i, jname in enumerate(JOINTS):
        k = JOINTS.index(jname)
        lo, hi = limits[jname]
        ET.SubElement(actuator, "position", {
            "name": jname, "joint": jname,
            "kp": f"{cfg['robot']['stiffness'][k]:.6g}", "kv": f"{cfg['robot']['damping'][k]:.6g}",
            "forcelimited": "true",
            "forcerange": f"{-cfg['robot']['effort_limit'][k]:.6g} {cfg['robot']['effort_limit'][k]:.6g}",
            "ctrlrange": f"{lo * ang:.6g} {hi * ang:.6g}", "ctrllimited": "true",
        })
    keyframe = ET.Element("keyframe")
    home = cfg["robot"]["home_rad"]
    qpos = " ".join(f"{home[JOINTS.index(j)]:.6g}" for j in joint_order)
    ET.SubElement(keyframe, "key", {"name": "home", "qpos": qpos, "ctrl": qpos})
    return asset_elems, root_body, actuator, keyframe, joint_order


def write_standalone(urdf_path, cfg, pos_xy, yaw_deg):
    asset_elems, body, actuator, keyframe, _ = build_robot(
        urdf_path, cfg, ground_z=0.0, pos_xy=pos_xy, yaw_deg=yaw_deg, mesh_prefix="")
    root = ET.Element("mujoco", {"model": "so101_standalone"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "assets"})
    ET.SubElement(root, "option", {"timestep": "0.002", "gravity": "0 0 -9.81", "integrator": "implicitfast"})
    asset = ET.SubElement(root, "asset")
    for e in asset_elems:
        asset.append(e)
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "2 2 0.1",
                              "rgba": "0.6 0.6 0.6 1", "friction": "1.2 1.0 0.01"})
    ET.SubElement(wb, "light", {"pos": "0.5 0 1.5", "dir": "-0.3 -0.3 -1", "diffuse": "0.8 0.8 0.8"})
    wb.append(body)
    root.append(actuator)
    root.append(keyframe)
    out = ROBOT_DIR / "so101.xml"
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def merge_into_scene(urdf_path, cfg, scene_xml, scene_json, pos_xy, yaw_deg, out_xml):
    table_z = float(json.loads(Path(scene_json).read_text())["groundplane_in_sim"]["point"][2])
    asset_elems, body, actuator, keyframe, _ = build_robot(
        urdf_path, cfg, ground_z=table_z, pos_xy=pos_xy, yaw_deg=yaw_deg,
        mesh_prefix="../../robot/so101/assets/", file_angle="degree")
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    # RK4 (from the tabletop converter) goes unstable as a limit cycle with
    # stiff position servos on the SO-101's tiny link inertias; implicitfast
    # treats actuator damping implicitly and tracks to gravity/kp (~0.01 rad).
    opt = root.find("option")
    if opt is not None:
        opt.set("integrator", "implicitfast")
    asset = root.find("asset")
    for e in asset_elems:
        asset.append(e)
    root.find("worldbody").append(body)
    root.append(actuator)
    root.append(keyframe)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml, table_z


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--scene-xml", default=str(DEFAULT_SCENE_XML))
    ap.add_argument("--scene-json", default=str(DEFAULT_SCENE_JSON))
    ap.add_argument("--pos", nargs=2, type=float, default=[-0.32, -0.26], metavar=("X", "Y"),
                    help="robot base XY on the tabletop (default: -0.32 -0.26)")
    ap.add_argument("--yaw-deg", type=float, default=-90.0,
                    help="base yaw; -90 makes the arm reach toward the camera (-Y)")
    ap.add_argument("--out", default=str(DEFAULT_SCENE_XML.with_name("scene_with_robot.xml")))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    urdf_path = Path(args.urdf)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for stl in urdf_path.parent.glob("assets/*.stl"):
        dst = ASSETS_DIR / stl.name
        if not dst.exists():
            shutil.copy2(stl, dst)

    standalone = write_standalone(urdf_path, cfg, args.pos, args.yaw_deg)
    merged, table_z = merge_into_scene(
        urdf_path, cfg, args.scene_xml, args.scene_json, args.pos, args.yaw_deg, Path(args.out))
    print(f"tabletop z={table_z:.6f}  base pos=({args.pos[0]}, {args.pos[1]})  yaw={args.yaw_deg} deg")
    print(f"standalone: {standalone}")
    print(f"merged scene: {merged}")


if __name__ == "__main__":
    main()
