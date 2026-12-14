#!/usr/bin/env python3
"""
Convert a ManiSkill scene.json + Blender-exported OBJ assets to a MuJoCo XML.

Usage:
    python sim/convert_json_to_mujoco.py \
        [--scene sim/scene/scene.json] \
        [--export-dir sim/scene/blender_export] \
        [--out sim/scene/blender_export/scene.xml]

Notes:
- Meshes in blender_export/ were exported from Blender with
  forward_axis='NEGATIVE_Z', up_axis='Y', so their vertex coordinates are in a
  rotated frame relative to the (already Z-up, world-aligned) GLB/scene.json
  coordinates. This script auto-detects the axis-aligned rotation that maps the
  OBJ bounds onto the JSON AABB + ground plane, and emits it as a body quat.
  No translation is needed: the meshes are already in world position.
- Camera: OpenCV convention (X right, Y down, Z forward) from
  camera.camera_opencv_to_world is converted to MuJoCo's convention
  (X right, Y up, Z backward) via R @ diag(1, -1, -1).
  MuJoCo MJCF cameras have no principal-point (cx/cy) parameter and assume it
  at the frame center, so the JSON cx/cy offset is compensated by an
  equivalent sub-degree rotation of the camera about its own Y/X axes
  (residual reprojection error ~2 px at scene depths vs ~13 px without).
- Collision: table_collision.obj (a 2 cm thick box whose top is the tabletop)
  is the only colliding geometry. No infinite ground plane is added, so objects
  fall off the table edges as they should.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R_scipy


def load_obj_vertices(path: Path) -> np.ndarray:
    verts = []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
    return np.array(verts)


def axis_rotations():
    """All 24 proper rotations that permute/flip axes (determinant +1)."""
    rots = []
    for perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if round(np.linalg.det(M)) == 1:
                rots.append(M)
    return rots


def detect_mesh_rotation(export_dir: Path, scene: dict) -> np.ndarray:
    """Find R (OBJ frame -> world) minimizing bounds error vs JSON AABB."""
    aabb_min = np.array(scene["aabb"]["scene_min"])
    aabb_max = np.array(scene["aabb"]["scene_max"])
    table_z = scene["groundplane_in_sim"]["point"][2]

    bg = load_obj_vertices(export_dir / "background.obj")
    table = load_obj_vertices(export_dir / "table.obj")

    best_R, best_err = None, np.inf
    for R in axis_rotations():
        bg_w = bg @ R.T
        err = (np.abs(bg_w.min(0) - aabb_min).max()
               + np.abs(bg_w.max(0) - aabb_max).max())
        # table must lie flat exactly on the ground plane
        tab_w = table @ R.T
        err += abs(tab_w[:, 2].max() - tab_w[:, 2].min())  # flatness
        err += abs(tab_w[:, 2].mean() - table_z)
        if err < best_err:
            best_R, best_err = R, err
    return best_R


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = R_scipy.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    return -q if q[0] < 0 else q  # canonical sign (q and -q are the same rotation)


def opencv_to_mujoco_camera(cam_cv2world: np.ndarray, cam: dict):
    cam_pos = cam_cv2world[:3, 3].copy()
    R_cv = cam_cv2world[:3, :3]
    # Compensate principal point (MuJoCo assumes cx=W/2, cy=H/2):
    # rotate in camera frame by atan((W/2-cx)/fx) about Y and atan((cy-H/2)/fy) about X.
    th = math.atan((cam["width"] / 2 - cam["cx"]) / cam["fx"])
    ph = math.atan((cam["cy"] - cam["height"] / 2) / cam["fy"])
    R_cv = R_cv @ R_scipy.from_euler("YX", [th, ph]).as_matrix()
    D = np.diag([1.0, -1.0, -1.0])  # OpenCV -> MuJoCo/OpenGL camera axes
    return cam_pos, mat_to_quat_wxyz(R_cv @ D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="/home/ka-lina/lerobot/sim/scene/scene.json")
    ap.add_argument("--export-dir", default="/home/ka-lina/lerobot/sim/scene/blender_export")
    ap.add_argument("--out", default=None, help="default: <export-dir>/scene.xml")
    args = ap.parse_args()

    scene_path = Path(args.scene).expanduser().resolve()
    export_dir = Path(args.export_dir).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve() if args.out else export_dir / "scene.xml"

    scene = json.loads(scene_path.read_text())
    cam = scene["camera"]
    W, H = int(cam["width"]), int(cam["height"])
    fovy_deg = math.degrees(2.0 * math.atan(H / (2.0 * cam["fy"])))

    cam_pos, cam_quat = opencv_to_mujoco_camera(np.array(cam["camera_opencv_to_world"], float), cam)

    R_mesh = detect_mesh_rotation(export_dir, scene)
    mesh_quat = mat_to_quat_wxyz(R_mesh)
    print(f"detected OBJ->world rotation:\n{R_mesh}")
    print(f"  body quat (wxyz): {mesh_quat}")
    print(f"camera pos {cam_pos} quat {cam_quat} fovy {fovy_deg:.4f} deg ({W}x{H})")

    def fmt(v):
        return " ".join(f"{x:.6f}" for x in v)

    xml = f'''<mujoco model="lerobot_scene">
  <!-- Generated from {scene_path.name} by sim/convert_json_to_mujoco.py -->
  <compiler angle="degree" coordinate="local" meshdir="."/>

  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>

  <size nstack="300000" nuser_geom="100"/>

  <visual>
    <!-- Backdrop is a photo texture: keep total illumination near 1.0 or it clips to white -->
    <headlight diffuse="0.1 0.1 0.1" ambient="0.85 0.85 0.85" specular="0 0 0"/>
    <global offwidth="{W}" offheight="{H}"/>
    <quality shadowsize="2048"/>
  </visual>

  <asset>
    <mesh name="table_mesh" file="table.obj" inertia="shell"/>
    <mesh name="table_collision_mesh" file="table_collision.obj"/>
    <mesh name="background_mesh" file="background.obj" inertia="shell"/>
    <texture name="scene_texture" type="2d" file="Image_0.png"/>
    <material name="table_mat" texture="scene_texture" specular="0.1" shininess="0.3"/>
    <material name="bg_mat" texture="scene_texture" specular="0" shininess="0"/>
  </asset>

  <worldbody>
    <light name="top_light" pos="1.5 0 4" dir="-0.3 0 -1" directional="true" diffuse="0.25 0.25 0.25" specular="0.5 0.5 0.5" castshadow="true"/>
    <light name="fill_light" pos="1 1 1.5" dir="-1 -1 -1" directional="true" diffuse="0.1 0.1 0.1" specular="0 0 0" castshadow="false"/>

    <!-- Meshes are in world position already; body quat only undoes the
         Blender OBJ export frame (forward=-Z, up=+Y). -->
    <body name="table" quat="{fmt(mesh_quat)}">
      <geom name="table_visual" type="mesh" mesh="table_mesh" material="table_mat" contype="0" conaffinity="0"/>
      <geom name="table_collision" type="mesh" mesh="table_collision_mesh"
            condim="3" friction="0.5 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001" rgba="0 0 0 0"/>
    </body>

    <body name="background" quat="{fmt(mesh_quat)}">
      <geom name="background_visual" type="mesh" mesh="background_mesh" material="bg_mat" contype="0" conaffinity="0" group="1"/>
    </body>

    <!-- Camera from scene.json: camera_opencv_to_world converted to MuJoCo axes -->
    <camera name="main_cam" pos="{fmt(cam_pos)}" quat="{fmt(cam_quat)}" fovy="{fovy_deg:.4f}"/>
  </worldbody>
</mujoco>
'''
    out_path.write_text(xml)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
