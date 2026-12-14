# Converting a ManiSkill Scene to MuJoCo (WSL2)

How the LeRobot tabletop scene (`sim/scene/scene.json`) was converted to a
MuJoCo XML (`sim/scene/blender_export/scene.xml`) that loads, renders, and
simulates correctly on this machine.

## Why convert at all — ManiSkill/SAPIEN doesn't render in WSL2 here

The original scene is a ManiSkill/SAPIEN scene (GLB meshes + `scene.json`
camera). On this WSL2 setup there is no usable GPU Vulkan device: SAPIEN falls
back to the llvmpipe software renderer (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`),
and rendering the textured background GLB produces a **solid gray image**
(measured: constant pixel value 230, std 0) — textures, directional lights and
several render buffers have only limited support under llvmpipe (see the
docstring in `sim/maniskill_test.py`). Physics may run, but we cannot get a
faithful camera image for development/verification.

MuJoCo's built-in CPU renderer works reliably in WSL2, so the scene is
converted to MuJoCo (MJCF XML + OBJ meshes), keeping the exact same camera and
world geometry. The ManiSkill assets remain the source of truth; the MuJoCo
files are derived artifacts that can be regenerated at any time.

## Pipeline overview

```
sim/scene/scene.json ──────────────┐ (camera, ground plane, AABB)
sim/scene/background_registered*.glb ──► Blender ──► sim/scene/blender_export/*.obj (+ Image_0.png)
                                                            │
                              sim/convert_json_to_mujoco.py ▼
                                        sim/scene/blender_export/scene.xml
                                                            │
                              sim/mujoco_save_png.py ──► PNG render (verify vs background.png)
```

## Files used (inputs)

| File | Role |
|---|---|
| `sim/scene/scene.json` | ManiSkill scene description: camera intrinsics + `camera_opencv_to_world`, `groundplane_in_sim` (tabletop plane), scene AABB, paths to the GLBs and `background.png`. `objects: {}` — scene has no movable objects yet. |
| `sim/scene/background_registered_normals.glb` | Visual mesh (registered to the real camera photo). Two geometries: `planar_tabletop` (the table) and `visual_context` (everything else). Already in world/sim coordinates (identity node transforms, Z-up). |
| `sim/scene/background_registered_collision.glb` | Collision mesh: a single 8-vertex box (2 cm thick) whose top face is the tabletop. |
| `sim/scene/background.png` | Original 1280×720 camera photo. The visual GLB is textured/projected from this image; also used as the ground-truth image for render verification. |
| `sim/scene/blender_export/table.obj` (+ `.mtl`) | Tabletop visual mesh exported from Blender (7582 verts, flat at tabletop height). |
| `sim/scene/blender_export/background.obj` (+ `.mtl`) | Background visual mesh exported from Blender (31754 verts). |
| `sim/scene/blender_export/table_collision.obj` | Tabletop collision box in the same Blender export frame (8 verts). |
| `sim/scene/blender_export/Image_0.png` | Shared photo texture for both OBJs (1280×720; identical bytes to `background.png`). |

## Files created (outputs)

| File | Created by | Role |
|---|---|---|
| `sim/scene/background_registered_normals.glb` | `sim/add_normals.py` | Copy of `background_registered.glb` with computed vertex normals (SAPIEN/Blender need them). |
| `sim/scene/blender_export/*.obj/.mtl`, `Image_0.png` | Blender export (below) | MuJoCo-consumable meshes + texture. |
| `sim/scene/blender_export/scene.xml` | `sim/convert_json_to_mujoco.py` | **The MuJoCo scene**: meshes, texture/materials, table collision geom, lights, and the `main_cam` camera. |
| `sim/scene/blender_export/mujoco_render.png` | `sim/mujoco_save_png.py` | Verification render from `main_cam`. |
| `sim/convert_json_to_mujoco.py` | — | The converter script (regenerates `scene.xml`; see its docstring). |

Superseded/experimental artifacts that are **not** part of the final pipeline:
`sim/scene/blender_export/scene_fixed.xml`, `scene_mujoco.xml`, `test_solid.xml`
(earlier XML attempts with wrong rotations), and the alternate exports in
`sim/scene/mujoco_assets/` (trimesh route, `sim/convert_to_mujoco.py`) and
`sim/scene/mujoco_assets_blender/`. Older converter drafts: `sim/convert_scene.py`,
`sim/convert_manual_blender.py`, `sim/convert_blender_to_mujoco.py`.

## Scripts used

| Script | Purpose |
|---|---|
| `sim/add_normals.py` | Loads `background_registered.glb` with trimesh and re-exports it as `background_registered_normals.glb` with vertex normals computed. |
| `sim/test_background.py` | Quick GLB structure report (nodes/meshes/accessors) for inspecting the source GLBs. |
| `sim/blender_export.py` | Blender (background-mode) script: imports a GLB, splits objects into table vs background, exports OBJ+MTL+UVs+normals with `forward_axis='NEGATIVE_Z', up_axis='Y'`, copies textures. **This axis setting is the root cause of the frame rotation described below** — the OBJ vertices end up in a rotated frame. (The collision box in `blender_export/` matches the collision GLB exactly; the script's built-in generic-plane helper was not the final source.) |
| `sim/convert_json_to_mujoco.py` | **Main converter.** Reads `scene.json` + the Blender OBJs, auto-detects the OBJ→world rotation, converts the camera, and writes `scene.xml`. |
| `sim/mujoco_save_png.py` | Renders a PNG from a MuJoCo XML + named camera (`mujoco.Renderer`). Note its `--xml` default points at the old `mujoco_assets` route — pass `--xml sim/scene/blender_export/scene.xml` explicitly. |
| `sim/maniskill_test.py` | Reference ManiSkill/SAPIEN render of the original scene (needs the Vulkan ICD env var, below). On this machine it yields the solid-gray artifact described above — kept for completeness/reference only. |

## What needs to be installed

Python environment: the project venv at `/home/ka-lina/lerobot/.venv`
(use `/home/ka-lina/lerobot/.venv/bin/python`, or `source /home/ka-lina/lerobot/.venv/bin/activate`).

| Package | Version here | Needed for |
|---|---|---|
| `mujoco` | 4.1.0 | Loading/rendering/simulating the converted scene |
| `numpy` | 2.2.6 | Converter math, OBJ parsing |
| `scipy` | 1.18.1 | Rotation matrix ↔ quaternion |
| `Pillow` | 12.3.0 | Saving/comparing PNG renders |
| `trimesh` | 5.2.4 | `add_normals.py` (GLB handling) |
| `sapien` 3.0.3 + `mani_skill` 3.0.1 | — | Only for the original ManiSkill reference render (unreliable in WSL2, see above) |

Install (if missing): `pip install mujoco numpy scipy Pillow trimesh`

System tools:

- **Blender 5.3.1** (`/snap/bin/blender`) — for the GLB→OBJ export step.
- **Vulkan ICD for llvmpipe** — only for ManiSkill/SAPIEN reference renders:
  `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`

## How the conversion works

### 1. Source scene is already world-aligned
The GLB node transforms are identity and the geometry is already in sim
(Z-up) world coordinates: the tabletop geometry is a flat plane at
`z = 0.279653` (= `groundplane_in_sim.point[2]`), and the background bounds
equal the JSON AABB. No transform is needed for the geometry itself — only the
Blender export frame (step 3) introduces a rotation that must be undone.

### 2. (Optional) ensure normals
If the GLB lacks normals, regenerate `background_registered_normals.glb`:
`python sim/add_normals.py` (trimesh computes `vertex_normals` on export).

### 3. Export meshes via Blender
```
blender -b -P sim/blender_export.py -- sim/scene/background_registered_normals.glb sim/scene/blender_export
```
This writes `table.obj`, `background.obj` (OBJ+MTL+UV+normals) and copies the
shared texture. Because the export uses Blender's `forward=-Z, up=+Y` axes,
OBJ vertices are stored as `(x_world, −z_world, y_world)` — a −90° rotation
about X relative to world. (The `table_collision.obj` in `blender_export/`
is the 2 cm collision box from the collision GLB, in the same frame.)

### 4. Convert JSON → MuJoCo XML
```
python sim/convert_json_to_mujoco.py            # defaults: sim/scene/scene.json -> sim/scene/blender_export/scene.xml
python sim/convert_json_to_mujoco.py --scene ... --export-dir ... --out ...
```
The converter (`sim/convert_json_to_mujoco.py`):
- **Detects the mesh rotation automatically**: tries all 24 axis-aligned
  rotations, applies each to the OBJ bounds, and picks the one minimizing
  error against the JSON AABB plus "table lies flat exactly on the ground
  plane". Result here: `quat="0.707107 -0.707107 0 0"` (wxyz) emitted on the
  `table` and `background` bodies. No translation — meshes are already in
  world position, so earlier attempts that added `pos="0 0 <ground_z>"`
  double-counted the height.
- **Camera**: position from `camera_position`; orientation from
  `camera_opencv_to_world`, converting OpenCV axes (X right, Y down, Z fwd)
  to MuJoCo axes (X right, Y up, Z backward) via `R @ diag(1,-1,-1)`;
  `fovy = 2·atan(H/(2·fy))` in degrees.
- **Principal point**: MuJoCo MJCF cameras have no `cx/cy` and assume the
  principal point at frame center. The JSON offset (`cx=634.4, cy=348.3` vs
  center `640, 360`) is compensated by an equivalent sub-degree rotation of
  the camera about its Y/X axes (`atan((W/2−cx)/fx)`, `atan((cy−H/2)/fy)`),
  cutting reprojection error from ~13 px RMS to ~2 px.
- **Collision**: only `table_collision.obj` collides (`contype/conaffinity`
  default 1/1, visual geoms 0/0). Deliberately **no infinite ground plane** —
  objects must fall off the table edges.
- **`inertia="shell"`** on the flat table/background meshes (zero-volume
  meshes otherwise fail MuJoCo's inertia computation).
- **Lighting** totals ≈1.0 (headlight ambient 0.85 + weak directionals):
  the backdrop is a photo texture, and stacking full-strength lights clips
  it to white (measured 49% of pixels ≥250 before this fix).

### 5. Verify
```
python sim/mujoco_save_png.py --xml sim/scene/blender_export/scene.xml -o sim/scene/blender_export/mujoco_render.png
```
Checks performed (results on this scene):
- Loaded model world bounds of visual/collision geoms match JSON AABB and
  the collision GLB box exactly; camera forward vector matches the JSON.
- Zero-shift pixel correlation of the MuJoCo render vs `background.png`:
  **0.96** (0.91 without principal-point compensation); residual is backdrop
  registration error. (ManiSkill reference render is unusable here — solid
  gray under llvmpipe — so the source photo is the visual ground truth.)
- Physics drop test: a free sphere dropped over the table center rests at
  `z ≈ 0.299` (tabletop 0.2797 + radius 0.02); dropped off-table it falls
  freely — confirming collision orientation/placement and no ground plane.

## Coordinate frames (the tricky part)

| Frame | Convention | Where |
|---|---|---|
| Sim/world | Z-up, meters (MuJoCo & SAPIEN/GLB use this) | `scene.json`, GLBs, final XML |
| OpenCV camera | X right, **Y down**, Z forward | `camera_opencv_to_world` in `scene.json` |
| MuJoCo camera | X right, **Y up**, Z backward (looks along −Z) | `<camera>` in XML |
| Blender OBJ export | `(x_world, −z_world, y_world)` | `blender_export/*.obj` as written |

Blender→world conversion for the OBJs is `(x, y, z)_world = (x, z, −y)_blender`,
i.e. a −90° rotation about X, quaternion (wxyz) `0.707107 -0.707107 0 0`.
Getting this sign/axis wrong was the failure mode of all earlier XML attempts
(black or upside-down renders).

## Using the converted scene

```python
import mujoco
from PIL import Image

model = mujoco.MjModel.from_xml_path("sim/scene/blender_export/scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=720, width=1280)
renderer.update_scene(data, camera="main_cam")   # camera from scene.json
Image.fromarray(renderer.render()).save("render.png")
```

Notes for extending the scene:
- Add objects as new bodies in `<worldbody>`; the tabletop support surface
  is at `z = 0.279653`, table footprint approx. `x ∈ [-0.704, 0.211]`,
  `y ∈ [-0.639, -0.165]`.
- If you add a robot/objects that need stronger shading, raise the light
  intensities — they are tuned low so the photo backdrop reproduces faithfully.
- If you re-export meshes from Blender with different axis settings, just
  re-run the converter: it re-detects the rotation from the JSON AABB.
