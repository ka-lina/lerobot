# Converting a ManiSkill Scene to MuJoCo (WSL2)

How the LeRobot tabletop scene (`sim/scene/scene.json`) was converted to a
MuJoCo XML (`sim/scene/blender_export/scene.xml`) that loads, renders, and
simulates correctly on this machine.

> **Provenance — read this first:** the OBJ meshes were **not** produced by a
> script. They were exported **by hand through the Blender GUI interface**
> (see step 2 below). The actual background-mode script that does the same
> job (`sim/archive/blender_export.py`) was *not* used for the final files
> and is kept only as a reference/archive. Likewise `sim/archive/add_normals.py`
> (also archived) was not part of the final pipeline.
>
> **The only programmatic conversion step is building `scene.xml` from
> `scene.json` + the manually exported OBJs**, done by
> `sim/convert_json_to_mujoco.py`, plus the optional render check with
> `sim/mujoco_save_png.py`. Everything else is manual Blender work.

## Why convert at all — ManiSkill/SAPIEN doesn't render in WSL2 here

The original scene is a ManiSkill/SAPIEN scene (GLB meshes + `scene.json`
camera). On this WSL2 setup there is no usable GPU Vulkan device: SAPIEN falls
back to the llvmpipe software renderer (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`),
and rendering the textured background GLB produces a **solid gray image**
(measured: constant pixel value 230, std 0) — textures, directional lights and
several render buffers have only limited support under llvmpipe (see the
docstring in the archived `sim/archive/maniskill_test.py`). Physics may run, but we cannot get a
faithful camera image for development/verification.

MuJoCo's built-in CPU renderer works reliably in WSL2, so the scene is
converted to MuJoCo (MJCF XML + OBJ meshes), keeping the exact same camera and
world geometry. The ManiSkill assets remain the source of truth; the MuJoCo
files are derived artifacts that can be regenerated at any time — the XML by
re-running the converter, the OBJs by re-exporting by hand in Blender.

## Pipeline overview

```
sim/scene/scene.json ──────────────┐ (camera, ground plane, AABB)
                                   │
sim/scene/background_registered_normals.glb ──► Blender GUI (MANUAL export)
sim/scene/background_registered_collision.glb ──► Blender GUI (MANUAL export)
                                   │   sim/scene/blender_export/*.obj (+ Image_0.png)
sim/convert_json_to_mujoco.py ────▼        (the ONLY programmatic conversion step)
                     sim/scene/blender_export/scene.xml
                                   │
sim/mujoco_save_png.py ───────────► PNG render (verify vs background.png)
```

## Files used (inputs)

| File | Role |
|---|---|
| `sim/scene/scene.json` | ManiSkill scene description: camera intrinsics + `camera_opencv_to_world`, `groundplane_in_sim` (tabletop plane), scene AABB, paths to the GLBs and `background.png`. `objects: {}` — scene has no movable objects yet. |
| `sim/scene/background_registered_normals.glb` | Visual mesh (registered to the real camera photo), imported by hand into Blender. Two geometries: `planar_tabletop` (the table) and `visual_context` (everything else). Already in world/sim coordinates (identity node transforms, Z-up), and already carries vertex normals. |
| `sim/scene/background_registered_collision.glb` | Collision mesh: a single 8-vertex box (2 cm thick) whose top face is the tabletop. Imported by hand into Blender separately. |
| `sim/scene/background.png` | Original 1280×720 camera photo. The visual GLB is textured/projected from this image; also used as the ground-truth image for render verification. |
| `sim/scene/blender_export/table.obj` (+ `.mtl`) | Tabletop visual mesh, **manually exported from the Blender GUI** (7582 verts, flat at tabletop height). Header reads `# Blender 5.3.1`. |
| `sim/scene/blender_export/background.obj` (+ `.mtl`) | Background visual mesh (`visual_context`), **manually exported from the Blender GUI** (31754 verts). |
| `sim/scene/blender_export/table_collision.obj` | Tabletop collision box, **manually exported from the Blender GUI** from the collision GLB, in the same Blender export frame (8 verts). |
| `sim/scene/blender_export/Image_0.png` | Shared photo texture referenced by both `.mtl` files (`map_Kd Image_0.png`, 1280×720; byte-identical to `background.png`). |

## Files created (outputs)

| File | Created by | Role |
|---|---|---|
| `sim/scene/blender_export/*.obj/.mtl`, `Image_0.png` | **Manual export in the Blender GUI** (step 2 below) — no script involved | MuJoCo-consumable meshes + texture |
| `sim/scene/blender_export/scene.xml` | `sim/convert_json_to_mujoco.py` (the only programmatic conversion step) | **The MuJoCo scene**: meshes, texture/materials, table collision geom, lights, and the `main_cam` camera |
| `sim/scene/blender_export/mujoco_render.png` | `sim/mujoco_save_png.py` | Verification render from `main_cam` |
| `sim/convert_json_to_mujoco.py` | — | The converter script (regenerates `scene.xml`; see its docstring) |

Not used for the final exports (archived, do not treat as the pipeline):
`sim/archive/blender_export.py` (background-mode Blender script — the manual
GUI export below replaces it), `sim/archive/add_normals.py`,
`sim/archive/test_background.py`, `sim/archive/maniskill_test.py`, and the
older converter drafts `sim/archive/convert_scene.py`,
`sim/archive/convert_manual_blender.py`, `sim/archive/convert_blender_to_mujoco.py`,
`sim/archive/convert_to_mujoco.py`. Superseded/experimental XML/asset exports
not part of the final pipeline: `sim/scene/blender_export/scene_fixed.xml`,
`scene_mujoco.xml`, `test_solid.xml` (earlier attempts with wrong rotations),
and the alternate exports in `sim/scene/archive/mujoco_assets/` (trimesh
route) and `sim/scene/archive/mujoco_assets_blender/`.

## Scripts used

Only two scripts are part of the final pipeline; nothing else needs to be run
to regenerate `scene.xml` from the OBJs already on disk:

| Script | Purpose |
|---|---|
| `sim/convert_json_to_mujoco.py` | **The only programmatic conversion step.** Reads `scene.json` + the manually exported Blender OBJs, auto-detects the OBJ→world rotation, converts the camera, and writes `scene.xml`. |
| `sim/mujoco_save_png.py` | Verification only: renders a PNG from a MuJoCo XML + named camera (`mujoco.Renderer`). Note its `--xml` default (`scene/mujoco_assets/scene.xml`) points at the old archived route — pass `--xml sim/scene/blender_export/scene.xml` explicitly. |

## What needs to be installed

Python environment: the project venv at `/home/ka-lina/lerobot/.venv`.
Activate it before running any script below:

```bash
source /home/ka-lina/lerobot/.venv/bin/activate
```

(or equivalently call `/home/ka-lina/lerobot/.venv/bin/python` directly — the
commands in this doc assume the venv is activated).

| Package | Version here | Needed for |
|---|---|---|
| `mujoco` | 4.1.0 | Loading/rendering/simulating the converted scene (`mujoco_save_png.py`, verification) |
| `numpy` | 2.2.6 | Converter math, OBJ parsing |
| `scipy` | 1.18.1 | Rotation matrix ↔ quaternion |
| `Pillow` | 12.3.0 | Saving/comparing PNG renders |

Install (if missing): `pip install mujoco numpy scipy Pillow`

Not needed for the remaining pipeline: `trimesh` (only the archived
`add_normals.py` used it) and `sapien`/`mani_skill` (only the archived,
unreliable-in-WSL2 ManiSkill reference render).

System tools:

- **Blender 5.3.1** (`/snap/bin/blender`) — opened as the **GUI** for the
  manual GLB→OBJ export (step 2). It is *not* run in background/script mode
  for the final files.
- **Vulkan ICD for llvmpipe** — only for archived ManiSkill/SAPIEN reference
  renders: `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`

## How the conversion works

### 1. Source scene is already world-aligned
The GLB node transforms are identity and the geometry is already in sim
(Z-up) world coordinates: the tabletop geometry is a flat plane at
`z = 0.279653` (= `groundplane_in_sim.point[2]`), and the background bounds
equal the JSON AABB. No transform is needed for the geometry itself — only the
Blender export frame (step 2) introduces a rotation that must be undone.
`background_registered_normals.glb` already has vertex normals, so no
normal-generation step is needed before importing it.

### 2. Export meshes by hand in the Blender GUI (manual — no script)
Open Blender 5.3.1 GUI and, **by hand**:

1. **Import the visual GLB**: `File > Import > glTF 2.0 (.glb/.gltf)` →
   `sim/scene/background_registered_normals.glb`. It contains two mesh
   objects, `planar_tabletop` and `visual_context`.
2. **Export the table**: select only `planar_tabletop`, then
   `File > Export > Wavefront (.obj)` → `sim/scene/blender_export/table.obj`,
   with materials, UVs and normals included and the texture copied alongside
   (this produces `table.mtl` referencing `Image_0.png`).
3. **Export the background**: select only `visual_context`, export the same
   way → `sim/scene/blender_export/background.obj` (+ `background.mtl`,
   sharing `Image_0.png`).
4. **Export the collision box**: clear the scene (or open a new file), import
   `sim/scene/background_registered_collision.glb` the same way, select its
   box object and export → `sim/scene/blender_export/table_collision.obj`.
5. **Texture**: the exported materials reference `Image_0.png` in
   `sim/scene/blender_export/` (1280×720, byte-identical to
   `sim/scene/background.png`).

Keep the exporter's default axis orientation, **Forward Axis `-Z` / Up Axis
`Y`**: OBJ vertices end up stored as `(x_world, −z_world, y_world)` — a −90°
rotation about X relative to world. That rotated frame is expected; the
converter in step 3 detects and undoes it automatically. (The archived
`sim/archive/blender_export.py` used these same axis settings in
background mode, but it was *not* the tool that produced the final OBJs.)

### 3. Convert JSON → MuJoCo XML (only programmatic step)
With the project venv activated:

```bash
source /home/ka-lina/lerobot/.venv/bin/activate
python sim/convert_json_to_mujoco.py            # defaults: sim/scene/scene.json -> sim/scene/blender_export/scene.xml
python sim/convert_json_to_mujoco.py --scene ... --export-dir ... --out ...
```

(The script's built-in defaults are absolute paths under
`/home/ka-lina/lerobot/`, so it also works without the flags above.)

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
  `fovy = 2·atan(H/(2·fy))` in degrees (39.5296° for this scene).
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

### 4. Verify
```bash
source /home/ka-lina/lerobot/.venv/bin/activate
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
| Blender OBJ export (manual GUI export, Forward `-Z` / Up `Y`) | `(x_world, −z_world, y_world)` | `blender_export/*.obj` as written |

Blender→world conversion for the OBJs is `(x, y, z)_world = (x, z, −y)_blender`,
i.e. a −90° rotation about X, quaternion (wxyz) `0.707107 -0.707107 0 0`.
Getting this sign/axis wrong was the failure mode of all earlier XML attempts
(black or upside-down renders).

## Using the converted scene

Run with the project venv (`source /home/ka-lina/lerobot/.venv/bin/activate`):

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
- If you re-export meshes by hand in Blender with different axis settings,
  just re-run the converter: it re-detects the rotation from the JSON AABB.
  No other script needs to be re-run — regenerating `scene.xml` is the only
  programmatic step.
