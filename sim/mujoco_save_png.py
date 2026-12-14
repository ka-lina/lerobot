#!/usr/bin/env python3
"""
Save a PNG render of the MuJoCo lerobot_table scene.

Usage:
    python sim/mujoco_save_png.py                    # default 1280x720
    python sim/mujoco_save_png.py -o custom.png      # custom output path
    python sim/mujoco_save_png.py --width 640 --height 360  # custom resolution
"""

import argparse
from pathlib import Path
import mujoco
from PIL import Image


def render_mujoco_scene(xml_path: Path, out_path: Path, width=1280, height=720):
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(model, height=height, width=width)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="main_cam")
    pixels = renderer.render()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(str(out_path))
    print(f"Saved: {out_path}  ({width}x{height})  mean={pixels.mean():.1f}")
    renderer.close()
    return pixels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="mujoco_render.png", help="output PNG path")
    ap.add_argument("--xml", default="scene/mujoco_assets/scene.xml", help="scene XML path")
    ap.add_argument("--width", type=int, default=1280, help="render width")
    ap.add_argument("--height", type=int, default=720, help="render height")
    args = ap.parse_args()

    render_mujoco_scene(Path(args.xml), Path(args.out), args.width, args.height)


if __name__ == "__main__":
    main()