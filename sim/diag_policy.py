"""Offline grasp-precision diagnostic for a fine-tuned stacking policy.

DeepSeek step 1: distinguish "policy never learned precise grasping" from
"learned it on training placements but does not generalize". This script
feeds recorded dataset observations (state + both cameras from training
episodes) through the policy's chunk predictor and compares the predicted
50-step action chunk against the expert actions that actually followed.
No simulator rollout, so a probe costs one inference instead of minutes
of MuJoCo rendering.

Probes are taken from the precision stages (approach/descend/grasp/lower/
release, from ``<root>/trajectories/episode_XXXX.json`` waypoints) plus a
stride of general frames. Reported per stage and horizon: MAE (rad) of
predicted vs expert actions, gripper-only MAE, and chunk jitter
(mean |delta| inside the predicted chunk vs the expert's). If grasp-stage
MAE at horizon 0 is already large on *training* episodes, the policy
underfit precision (fix: unfreeze vision, more epochs/data, smaller
executed chunk); if it is small here but rollouts fail on held-out seeds,
the problem is coverage/generalization (fix: more/targeted data).

    .venv/bin/python sim/diag_policy.py \
        --checkpoint outputs/smolvla_stack_run2/checkpoints/last/pretrained_model \
        --episodes 0,1,2 --stride 10 \
        --output-json outputs/diag_run2.json

Variants worth comparing on the same probes: --num-steps 20 (more
flow-matching integration steps), and any checkpoint trained with the
GRASP_FIX preset (sim/train_smolvla_stack.sh).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_policy(checkpoint: str, device: str, num_steps: int):
    from lerobot.policies.factory import make_pre_post_processors

    cfg = json.loads((Path(checkpoint) / "config.json").read_text())
    ptype = cfg.get("type", "smolvla")
    if ptype == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy as Policy
    else:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy
    policy = Policy.from_pretrained(checkpoint).to(device).eval()
    if num_steps > 0:
        policy.config.num_steps = num_steps
    print(f"policy: {checkpoint} type={ptype} chunk_size={policy.config.chunk_size} "
          f"num_steps={getattr(policy.config, 'num_steps', None)}")
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, preprocessor, postprocessor


def predict_chunk(obs: dict, policy, preprocessor, postprocessor, device) -> np.ndarray:
    """Full (chunk_size, action_dim) chunk, postprocessed; mirrors predict_action."""
    from lerobot.common.control_utils import prepare_observation_for_inference

    obs = dict(obs)
    task = obs.pop("task", "")
    with torch.inference_mode():
        batch = prepare_observation_for_inference(obs, device, task)
        batch = preprocessor(batch)
        chunk = policy.predict_action_chunk(batch)
        chunk = postprocessor(chunk)
    out = chunk[0].detach().cpu().numpy() if torch.is_tensor(chunk) else np.asarray(chunk)
    return out.reshape(-1, out.shape[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", default="/mnt/e/lerobot/stack_task")
    ap.add_argument("--repo-id", default="local/so101-stack-2cube")
    ap.add_argument("--episodes", default="0,1,2", help="comma-separated episode indices")
    ap.add_argument("--stride", type=int, default=10,
                    help="probe every Nth frame inside precision stages")
    ap.add_argument("--all-stride", type=int, default=0,
                    help="if >0, also probe every Nth frame of every stage")
    ap.add_argument("--max-probes", type=int, default=200)
    ap.add_argument("--num-steps", type=int, default=0,
                    help="override flow-matching integration steps (0 = checkpoint)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--task", default=None, help="default: task string from the dataset")
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, args.device, args.num_steps)
    ds = LeRobotDataset(args.repo_id, root=args.root)
    # ds[i]["task"] is populated per frame; take it from a real frame.
    task = args.task or ds[0]["task"]
    lengths = [int(v) for v in ds.meta.episodes["length"]]
    starts = np.cumsum([0] + lengths[:-1]).tolist()
    root = Path(args.root)
    horizon = int(policy.config.chunk_size)
    err_at = {h: [] for h in (0, 1, 5, 10, 20, 49)}
    grip_at = {h: [] for h in (0, 1, 5, 10, 20, 49)}
    by_stage: dict[str, dict] = {}
    jit_pred, jit_exp = [], []
    probes = 0

    def record(stage: str, pred: np.ndarray, expert: np.ndarray) -> None:
        nonlocal probes
        n = min(len(pred), len(expert), horizon)
        if n < 50:
            return  # need a full expert horizon to compare fairly
        pred, expert = pred[:n], expert[:n]
        probes += 1
        for h in err_at:
            if h < n:
                err_at[h].append(float(np.mean(np.abs(pred[h] - expert[h]))))
                grip_at[h].append(float(abs(pred[h][5] - expert[h][5])))
        bucket = by_stage.setdefault(stage, {"h0": [], "h10": [], "grip_h10": []})
        bucket["h0"].append(float(np.mean(np.abs(pred[0] - expert[0]))))
        if n > 10:
            bucket["h10"].append(float(np.mean(np.abs(pred[10] - expert[10]))))
            bucket["grip_h10"].append(float(abs(pred[10][5] - expert[10][5])))
        jit_pred.append(float(np.mean(np.abs(np.diff(pred[:11], axis=0)))))
        jit_exp.append(float(np.mean(np.abs(np.diff(expert[:11], axis=0)))))

    for ep in [int(x) for x in args.episodes.split(",") if x.strip()]:
        traj_path = root / "trajectories" / f"episode_{ep:04d}.json"
        stages = None
        if traj_path.exists():
            wps = json.loads(traj_path.read_text())["waypoints"]
            stages = [w["stage"].rsplit("_", 1)[-1] for w in wps]
        start, length = starts[ep], lengths[ep]
        expert_all = np.stack([ds[start + i]["action"].numpy() for i in range(length)])
        probe_idx = []
        for i in range(length - horizon):
            st = stages[i] if stages and i < len(stages) else "other"
            if st in ("approach", "transit", "descend", "grasp", "lift",
                      "transfer", "lower", "release", "retreat", "settle") \
                    and i % max(1, args.stride) == 0:
                probe_idx.append(i)
            elif args.all_stride and i % args.all_stride == 0:
                probe_idx.append(i)
        for i in probe_idx:
            if probes >= args.max_probes:
                break
            item = ds[start + i]
            obs = {
                "observation.state": item["observation.state"].numpy().astype(np.float32),
                "observation.images.main_cam": (
                    item["observation.images.main_cam"].permute(1, 2, 0).numpy() * 255
                ).astype(np.uint8),
                "observation.images.wrist_cam": (
                    item["observation.images.wrist_cam"].permute(1, 2, 0).numpy() * 255
                ).astype(np.uint8),
                "task": task,
            }
            if hasattr(policy, "reset"):
                policy.reset()
            pred = predict_chunk(obs, policy, preprocessor, postprocessor,
                                 torch.device(args.device))
            st = stages[i] if stages and i < len(stages) else "other"
            record(st, pred, expert_all[i:i + horizon])
        print(f"episode {ep}: probes so far={probes}", flush=True)

    def agg(vals):
        return round(float(np.mean(vals)), 5) if vals else None

    summary = {
        "checkpoint": args.checkpoint, "probes": probes,
        "num_steps": getattr(policy.config, "num_steps", None),
        "mae_by_horizon_rad": {str(h): agg(v) for h, v in err_at.items()},
        "gripper_mae_by_horizon_rad": {str(h): agg(v) for h, v in grip_at.items()},
        "jitter_mean_abs_delta_pred": agg(jit_pred),
        "jitter_mean_abs_delta_expert": agg(jit_exp),
        "by_stage": {s: {k: agg(v) for k, v in b.items()} for s, b in sorted(by_stage.items())},
    }
    print("\n=== DIAG SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
