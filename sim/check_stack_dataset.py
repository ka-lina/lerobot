"""Preflight check for the two-cube stacking dataset before SmolVLA training.

Loads the LeRobot dataset at --root, asserts it actually contains episodes
(an interrupted ``generate_stack_dataset.py`` run leaves a root with only
``meta/info.json`` claiming 0 episodes/frames), and prints the facts the
training launcher / eval script need: episode & frame counts, task string,
feature keys, and whether state/action are in raw URDF radians or in course
adapter units (``--adapter`` at generation time; adapter values are ~10-100,
radians are within roughly +/-pi). Eval must use the same units as training.

    /home/ka-lina/lerobot/.venv/bin/python sim/check_stack_dataset.py \
        --root /mnt/e/lerobot/stack_task

Exit codes: 0 = usable, 2 = empty/missing (regenerate), 1 = other error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def fail_empty(root: Path, detail: str) -> int:
    print(f"ERROR: dataset at {root} is not usable: {detail}", file=sys.stderr)
    print(
        "Regenerate it (the current root holds an interrupted/empty run):\n"
        "  /home/ka-lina/lerobot/.venv/bin/python sim/generate_stack_dataset.py \\\n"
        "      --root /mnt/e/lerobot/stack_task --num-episodes 50 --seed 0 --overwrite\n"
        "Add --adapter only if you also plan to deploy through the course "
        "adapter; eval_stack_smolvla.py has a matching --adapter flag.",
        file=sys.stderr,
    )
    return 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="/mnt/e/lerobot/stack_task")
    ap.add_argument("--repo-id", default="local/so101-stack-2cube",
                    help="must match the repo_id used at generation time")
    args = ap.parse_args()
    root = Path(args.root)

    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        return fail_empty(root, "no meta/info.json (directory missing or not a dataset)")
    info = json.loads(info_path.read_text())
    n_ep, n_fr = int(info.get("total_episodes", 0)), int(info.get("total_frames", 0))
    if n_ep == 0 or n_fr == 0:
        return fail_empty(root, f"info.json reports total_episodes={n_ep}, total_frames={n_fr}")

    print(f"info.json:   root={root} episodes={n_ep} frames={n_fr} fps={info.get('fps')}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:
        ds = LeRobotDataset(args.repo_id, root=root)
    except Exception as exc:  # noqa: BLE001 - surface any load failure concisely
        if "RepositoryNotFound" in repr(exc) or "401" in repr(exc):
            print(f"ERROR: dataset at {root} cannot be loaded yet ({exc!r}).", file=sys.stderr)
            print("info.json already reports episodes, so generation is most likely "
                  "still running: episode metadata is flushed when the generator "
                  "finalizes. Wait for it to finish (check for a running "
                  "generate_stack_dataset.py), then re-run this check.", file=sys.stderr)
            return 2
        print(f"ERROR: failed to load dataset at {root}: {exc!r}", file=sys.stderr)
        return 1

    feats = info["features"]
    print(f"root:        {root}")
    print(f"episodes:    {ds.num_episodes}  frames: {ds.num_frames}  fps: {info['fps']}")
    print(f"robot_type:  {info.get('robot_type')}")
    try:
        print(f"tasks:       {ds.meta.tasks}")
    except Exception:  # noqa: BLE001
        pass
    print("features:")
    for key in ("observation.state", "action",
                "observation.images.main_cam", "observation.images.wrist_cam"):
        f = feats.get(key)
        print(f"  {key}: shape={f['shape'] if f else None} dtype={f['dtype'] if f else None}")
    frames_per_ep: list[int] = []
    try:
        ep = ds.meta.episodes
        if "length" in ep.column_names:
            frames_per_ep = [int(v) for v in ep["length"]]
    except Exception:  # noqa: BLE001
        pass
    if frames_per_ep:
        print(f"frames/episode: min={min(frames_per_ep)} max={max(frames_per_ep)} "
              f"mean={sum(frames_per_ep) / len(frames_per_ep):.0f}")

    # Units: adapter state/action values run to ~+/-100; radians stay < ~4.
    stats = ds.meta.stats or {}
    state_max = stats.get("observation.state", {}).get("max")
    units = "adapter" if (state_max is not None and max(abs(float(v)) for v in state_max) > 20) else "rad"
    print(f"units:       {units}  (state max={state_max})")
    if units == "adapter":
        print("NOTE: pass --adapter to sim/eval_stack_smolvla.py so sim radians "
              "are converted to/from adapter units at the policy boundary.")
    prov = root / "stack_dataset_provenance.json"
    if prov.exists():
        p = json.loads(prov.read_text())
        print(f"provenance:  units={p.get('units')} task_seed range "
              f"{[e.get('task_seed') for e in p.get('episodes', [])][:3]}... "
              f"({len(p.get('episodes', []))} episodes)")
    print("OK: dataset is usable for training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
