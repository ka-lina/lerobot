"""Closed-loop MuJoCo evaluation of a fine-tuned SmolVLA stacking policy.

There is no ``lerobot-eval`` env for this custom scene, so this script reuses
the dataset generator's own machinery (``generate_stack_dataset`` /
``generate_stack_trajectory``): the same ``Scene``, placement ``Sampler``,
``apply_placement`` settle, rendering, and stack ``assess`` verifier that
certified the training episodes. Each eval episode samples a fresh randomized
placement (held-out seeds: the generator used ``seed * 1_000_003 + i``, here
``--seed + episode``), then runs the policy at the dataset control rate
(10 Hz): render main_cam + wrist_cam, ``predict_action`` (SmolVLA action
chunking applies), clip to joint limits, step MuJoCo. An episode succeeds
when the verifier sees both cubes stacked on the red target; the rollout
stops after the stack holds for 1 s so late policy jitter cannot knock it
over after success. Rendering is CPU llvmpipe (~0.25 s/frame/camera), so a
full-length episode takes minutes: start with --episodes 10.

    /home/ka-lina/lerobot/.venv/bin/python sim/eval_stack_smolvla.py \
        --checkpoint outputs/smolvla_stack/checkpoints/last/pretrained_model \
        --episodes 20 --seed 900000

    # cheaper closed loop if grasps look imprecise (replan every 1 s
    # instead of executing the checkpoint's full 50-step / 5 s chunk):
    ... --n-action-steps 10

    # grasp-precision fixes (jitter / missed grasps; see fine-tune.md S7):
    # temporal ensembling averages overlapping chunks, EMA smoothing
    # low-passes the executed command:
    ... --n-action-steps 10 --temporal-ensemble 5 --action-smoothing 0.6
    ... --num-steps 20            # more flow-matching steps (SmolVLA)

    # step-1 diagnostic: replay exact *training* placements/colours:
    ... --train-placements /mnt/e/lerobot/stack_task/stack_dataset_provenance.json \
        --episode-indices 0,1,2 --episodes 3

    # only if the dataset was generated with --adapter:
    ... --adapter

    # colours default to the fixed real colours (rgb(42,96,171) cubes,
    # rgb(202,50,60) target); --randomize-colors samples per-episode HSV
    # jitter around them (same distribution as generation) for a
    # colour-robustness eval.  --cube-color/--target-color override the centres.

    # record an animated GIF of a rollout (main + wrist cam side by side):
    ... --episodes 1 --save-gif-dir outputs/smolvla_stack/gifs --gif-cams both

Exit code 0 when the eval completed (check the printed success rate);
success = both cubes verified stacked.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_stack_dataset as gsd  # noqa: E402
import generate_stack_trajectory as gst  # noqa: E402

CAMS = gsd.CAMS


def build_sampler_args(a) -> SimpleNamespace:
    """Namespace with every field Sampler/apply_placement reads (generator defaults)."""
    return SimpleNamespace(
        x_min=-0.46, x_max=-0.12, y_min=-0.57, y_max=-0.33,
        min_cube_sep=0.08, base_clearance=0.14, target_margin=0.01,
        cube_yaw_max=float(np.pi / 4), vis_margin=0.88, target_vis_margin=0.78,
        image_width=a.image_width, image_height=a.image_height,
        settle_s=0.5)


def load_policy(checkpoint: str, device: str, n_action_steps: int, num_steps: int = 0):
    from lerobot.common.control_utils import predict_action  # noqa: F401  (documented entry point)
    from lerobot.policies.factory import make_pre_post_processors

    cfg_path = Path(checkpoint) / "config.json"
    ptype = json.loads(cfg_path.read_text()).get("type", "smolvla") if cfg_path.exists() else "smolvla"
    if ptype == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy as Policy
    else:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy

    policy = Policy.from_pretrained(checkpoint).to(device).eval()
    if n_action_steps > 0:
        if n_action_steps > policy.config.chunk_size:
            raise ValueError(f"--n-action-steps {n_action_steps} > chunk_size "
                             f"{policy.config.chunk_size}")
        policy.config.n_action_steps = n_action_steps
    if num_steps > 0 and hasattr(policy.config, "num_steps"):
        policy.config.num_steps = num_steps
    print(f"policy: {checkpoint}  type={ptype} chunk_size={policy.config.chunk_size} "
          f"n_action_steps={policy.config.n_action_steps} "
          f"num_steps={getattr(policy.config, 'num_steps', None)}")
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, preprocessor, postprocessor


def predict_chunk(obs: dict, policy, preprocessor, postprocessor, device) -> np.ndarray:
    """Full postprocessed action chunk (chunk_size, action_dim), policy units.

    Used for temporal ensembling: predict a fresh chunk every control step
    and average the predictions that cover the current step (ACT-style),
    which suppresses the per-chunk sampling noise behind grasp jitter.
    """
    from lerobot.common.control_utils import prepare_observation_for_inference

    obs = dict(obs)
    task = obs.pop("task", "")
    with torch.inference_mode():
        batch = prepare_observation_for_inference(obs, device, task)
        batch = preprocessor(batch)
        chunk = policy.predict_action_chunk(batch)
        chunk = postprocessor(chunk)
    out = chunk.detach().cpu().numpy() if torch.is_tensor(chunk) else np.asarray(chunk)
    return out.reshape(-1, out.shape[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True,
                    help="pretrained_model dir, e.g. outputs/smolvla_stack/checkpoints/last/pretrained_model")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=900000,
                    help="held-out placement seed base (disjoint from training seeds)")
    ap.add_argument("--max-steps", type=int, default=600,
                    help="control steps per episode at 10 Hz (600 = 60 s; expert episodes are ~46 s)")
    ap.add_argument("--n-action-steps", type=int, default=0,
                    help="0 = checkpoint config value; 10-20 recommended for grasp "
                         "precision (50 = 5 s open-loop at 10 Hz, easily overshoots)")
    ap.add_argument("--num-steps", type=int, default=0,
                    help="SmolVLA flow-matching integration steps (0 = checkpoint, usually 10); "
                         "20 can smooth late-horizon actions at 2x sampling cost")
    ap.add_argument("--action-smoothing", type=float, default=1.0,
                    help="EMA alpha on executed joints 0-4 and gripper: "
                         "cmd = alpha*raw + (1-alpha)*prev (1.0 = off; try 0.5-0.8)")
    ap.add_argument("--gripper-smoothing", type=float, default=None,
                    help="EMA alpha for the gripper only (default: --action-smoothing)")
    ap.add_argument("--temporal-ensemble", type=int, default=0,
                    help="if >0, predict a chunk every step and uniformly average the "
                         "last K chunks covering this step (ACT-style; ignores "
                         "--n-action-steps queue, costs one inference/step)")
    ap.add_argument("--train-placements", default=None,
                    help="stack_dataset_provenance.json: replay exact training "
                         "placements + colours (step-1 train-vs-held-out diagnostic)")
    ap.add_argument("--episode-indices", default=None,
                    help="comma-separated provenance episode indices for "
                         "--train-placements (default: first --episodes)")
    ap.add_argument("--log-actions", default=None,
                    help="dir for per-episode raw/executed action .npz logs (jitter analysis)")
    ap.add_argument("--adapter", action="store_true",
                    help="dataset was generated with --adapter: convert rad<->adapter units")
    ap.add_argument("--task", default=gsd.DEFAULT_TASK)
    ap.add_argument("--xml", default=str(gst.DEFAULT_XML))
    ap.add_argument("--cubes", default="blue_cube,blue_cube_2")
    ap.add_argument("--target", default="red_target")
    ap.add_argument("--cube-color", type=gst._rgb_arg, default=gst.DEFAULT_CUBE_RGB255,
                    metavar="R,G,B",
                    help="cube 1 (darker) colour 0-255 (default: real rgb(42,96,171)); fixed unless --randomize-colors")
    ap.add_argument("--cube2-color", type=gst._rgb_arg, default=gst.DEFAULT_CUBE2_RGB255,
                    metavar="R,G,B",
                    help="cube 2 (lighter) colour 0-255 (default: rgb(69,129,214)); fixed unless --randomize-colors")
    ap.add_argument("--target-color", type=gst._rgb_arg, default=gst.DEFAULT_TARGET_RGB255,
                    metavar="R,G,B",
                    help="target colour 0-255 (default: real rgb(202,50,60)); fixed unless --randomize-colors")
    ap.add_argument("--color-hue-deg", type=float, default=10.0)
    ap.add_argument("--color-sat-jitter", type=float, default=0.20)
    ap.add_argument("--color-val-jitter", type=float, default=0.25)
    ap.add_argument("--randomize-colors", action="store_true",
                    help="sample per-episode colours around --cube-color/--target-color "
                         "(same HSV jitter as dataset generation) instead of fixed colours")
    ap.add_argument("--image-width", type=int, default=480)
    ap.add_argument("--image-height", type=int, default=360)
    ap.add_argument("--stack-tol", type=float, default=0.012)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-renders", default=None, help="dir for per-episode final main_cam PNGs")
    ap.add_argument("--save-gif-dir", default=None,
                    help="dir for one animated GIF per episode of the policy rollout")
    ap.add_argument("--gif-every", type=int, default=2,
                    help="capture one GIF frame every N control steps (2 = every 0.2 s at 10 Hz)")
    ap.add_argument("--gif-cams", choices=["main", "both"], default="main",
                    help="'both' stitches wrist_cam beside main_cam")
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--results-json", default=None)
    args = ap.parse_args()
    if not 0.0 < args.action_smoothing <= 1.0:
        ap.error("--action-smoothing must be in (0, 1]")
    if args.gripper_smoothing is not None and not 0.0 < args.gripper_smoothing <= 1.0:
        ap.error("--gripper-smoothing must be in (0, 1]")
    if args.gripper_smoothing is None:
        args.gripper_smoothing = args.action_smoothing
    if args.temporal_ensemble < 0:
        ap.error("--temporal-ensemble must be >= 0")

    from lerobot.common.control_utils import predict_action

    defaults = gst.load_defaults()
    home = defaults["home"]
    control_hz = int(defaults["control_hz"])
    cube_names = [n.strip() for n in args.cubes.split(",") if n.strip()]
    xml_path = gst.ensure_cube_scene(Path(args.xml), cube_names, None,
                                     np.array([-0.09, 0.0, 0.0]))
    scene = gst.Scene(xml_path, cube_names, args.target)
    scene.reset_home(home)
    scene.measure_gap_offset(home[:5], defaults["open_rad"])
    sargs = build_sampler_args(args)
    sampler = gsd.Sampler(scene, sargs)
    renderer = mujoco.Renderer(scene.model, height=args.image_height,
                               width=args.image_width)
    option = gst._render_option()
    nsub = max(1, round((1.0 / control_hz) / scene.model.opt.timestep))

    scale = offset = None
    if args.adapter:
        cfg = json.loads(gst.DEFAULT_CONFIG.read_text())
        scale = np.array(cfg["adapter"]["scale_per_radian"], dtype=np.float32)
        offset = np.array(cfg["adapter"]["offset"], dtype=np.float32)
        print(f"adapter units: scale={scale.tolist()} offset={offset.tolist()}")

    def to_policy_units(q_rad: np.ndarray) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float32)
        return q * scale + offset if scale is not None else q

    def to_rad(q_policy: np.ndarray) -> np.ndarray:
        q = np.asarray(q_policy, dtype=np.float64).reshape(-1)[:6]
        return (q - offset) / scale if scale is not None else q

    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, args.device, args.n_action_steps, args.num_steps)
    if args.temporal_ensemble == 0 and policy.config.n_action_steps >= 30:
        print("WARNING: executing >=30 chunk steps open-loop (3+ s without visual "
              "feedback). For grasp precision use --n-action-steps 10, or "
              "--temporal-ensemble 5.")
    device = torch.device(args.device)

    train_eps = []
    episode_indices: list[int] = []
    if args.train_placements:
        prov = json.loads(Path(args.train_placements).read_text())
        by_idx = {int(e["episode_index"]): e for e in prov["episodes"]}
        if args.episode_indices:
            episode_indices = [int(x) for x in args.episode_indices.split(",") if x.strip()]
        else:
            episode_indices = sorted(by_idx)[:args.episodes]
        train_eps = [by_idx[i] for i in episode_indices]
        print(f"train-placement mode: {len(train_eps)} episodes from {args.train_placements}")
    renders_dir = Path(args.save_renders) if args.save_renders else None
    if renders_dir:
        renders_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = Path(args.save_gif_dir) if args.save_gif_dir else None
    if gif_dir:
        gif_dir.mkdir(parents=True, exist_ok=True)

    actions_dir = Path(args.log_actions) if args.log_actions else None
    if actions_dir:
        actions_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for ep in range(args.episodes):
        t0 = time.time()
        train_ep = train_eps[ep] if args.train_placements and ep < len(train_eps) else None
        seed_rec = int(train_ep["task_seed"]) if train_ep else args.seed + ep
        rng = np.random.default_rng(args.seed + ep)
        placed = None
        if train_ep is not None:
            p = train_ep["placement"]
            placement = gsd.Placement(
                target_xy=tuple(p["target_xy"]),
                cube_xys=[tuple(xy) for xy in p["cube_xys"]],
                cube_yaws=list(p["cube_yaws"]))
            try:
                cube_xyzs, target_xyz = gsd.apply_placement(
                    scene, placement, home, sargs.settle_s)
                placed = (placement, cube_xyzs, target_xyz)
            except RuntimeError as exc:
                print(f"[ep {ep}] train placement failed to settle: {exc}", flush=True)
        else:
            for _attempt in range(20):
                placement = sampler.sample(rng)
                if placement is None:
                    continue
                try:
                    cube_xyzs, target_xyz = gsd.apply_placement(
                        scene, placement, home, sargs.settle_s)
                    placed = (placement, cube_xyzs, target_xyz)
                    break
                except RuntimeError:
                    continue
        if placed is None:
            print(f"[ep {ep}] sampler exhausted, counting as failure", flush=True)
            results.append({"episode": ep, "seed": seed_rec, "success": False,
                            "error": "sampler-exhausted"})
            continue
        placement, cube_xyzs, _target_xyz = placed
        if train_ep is not None and not args.randomize_colors:
            cubes_rgb = tuple(tuple(c) for c in train_ep["colors"]["cubes_rgb255"])
            target_rgb = tuple(train_ep["colors"]["target_rgb255"])
        elif args.randomize_colors:
            color_rng = np.random.default_rng(np.random.SeedSequence(
                [(args.seed + ep) % (2 ** 32), 0xC0107]))
            cubes_rgb, target_rgb = gst.sample_episode_colors255(
                color_rng, tuple(args.cube_color), tuple(args.target_color),
                hue_deg=args.color_hue_deg, sat_frac=args.color_sat_jitter,
                val_frac=args.color_val_jitter, n_cubes=len(scene.cubes),
                cube2_base_rgb255=tuple(args.cube2_color))
        else:
            pair = [tuple(args.cube_color), tuple(args.cube2_color)]
            cubes_rgb = (pair + pair[:1] * len(scene.cubes))[:len(scene.cubes)]
            target_rgb = tuple(args.target_color)
        scene.apply_colors(cubes_rgb, target_rgb)
        colors_rec = {"cubes_rgb255": [list(c) for c in cubes_rgb],
                      "target_rgb255": list(target_rgb)}
        if hasattr(policy, "reset"):
            policy.reset()

        info = {"cube_start": {c["name"]: scene.cube_pos(c) for c in scene.cubes},
                "cube_z_max": {c["name"]: float(scene.cube_pos(c)[2]) for c in scene.cubes}}
        ok, metrics = False, None
        hold_steps = 0
        steps_run = 0
        first_frame = final_frame = None
        gif_frames: list[Image.Image] = []
        prev_cmd = None
        chunk_buffer: list[tuple[int, np.ndarray]] = []  # (issue_step, chunk_rad)
        raw_log: list[np.ndarray] = []
        exec_log: list[np.ndarray] = []
        for step in range(args.max_steps):
            steps_run = step + 1
            frames = {}
            for cam in CAMS:
                renderer.update_scene(scene.data, camera=cam, scene_option=option)
                frames[cam] = np.array(renderer.render(), copy=True)
            if step == 0:
                first_frame = frames["main_cam"]
            final_frame = frames["main_cam"]
            if gif_dir is not None and step % max(1, args.gif_every) == 0:
                img = frames["main_cam"] if args.gif_cams == "main" else np.hstack(
                    [frames["main_cam"], frames["wrist_cam"]])
                pil = Image.fromarray(img)
                h = round(pil.height * args.gif_width / pil.width)
                gif_frames.append(pil.resize((args.gif_width, h), Image.LANCZOS))
            obs = {
                "observation.state": to_policy_units(scene.arm_qpos()),
                "observation.images.main_cam": frames["main_cam"],
                "observation.images.wrist_cam": frames["wrist_cam"],
                "task": args.task,
            }
            if args.temporal_ensemble > 0:
                chunk_pol = predict_chunk(obs, policy, preprocessor, postprocessor, device)
                chunk_rad = np.stack([to_rad(row) for row in chunk_pol])
                chunk_buffer.append((step, chunk_rad))
                cand = [c[step - issue] for issue, c in chunk_buffer
                        if 0 <= step - issue < len(c)][-args.temporal_ensemble:]
                raw_rad = np.mean(cand, axis=0)
                # prune chunks that can no longer cover the current step
                chunk_buffer = [(i, c) for i, c in chunk_buffer if step - i < len(c)]
            else:
                action = predict_action(
                    {k: v for k, v in obs.items() if k != "task"},
                    policy, device, preprocessor, postprocessor,
                    use_amp=False, task=args.task)
                raw_rad = to_rad(action.cpu().numpy() if torch.is_tensor(action)
                                 else np.asarray(action))
            raw_log.append(raw_rad.copy())
            ctrl = raw_rad.copy()
            if prev_cmd is not None and (args.action_smoothing < 1.0
                                         or args.gripper_smoothing < 1.0):
                alpha = np.full(6, args.action_smoothing)
                alpha[5] = args.gripper_smoothing
                ctrl = alpha * ctrl + (1.0 - alpha) * prev_cmd
            ctrl = np.clip(ctrl, scene.lo, scene.hi)
            prev_cmd = ctrl.copy()
            exec_log.append(ctrl.copy())
            scene.set_ctrl(ctrl)
            for _ in range(nsub):
                mujoco.mj_step(scene.model, scene.data)
            for c in scene.cubes:
                info["cube_z_max"][c["name"]] = max(
                    info["cube_z_max"][c["name"]], float(scene.cube_pos(c)[2]))
            if step >= 50:  # let the approach happen before checking the stack
                ok, metrics = gsd.assess(scene, info, args.stack_tol)
                hold_steps = hold_steps + 1 if ok else 0
                if hold_steps >= control_hz:  # stack held for 1 s -> done
                    break
        ok, metrics = gsd.assess(scene, info, args.stack_tol)
        cube1 = metrics["cubes"][0]["placed"] if metrics else False
        # grasp diagnostics: did each cube ever leave the table?
        lifted, lift_mm = [], []
        for c in scene.cubes:
            gain = info["cube_z_max"][c["name"]] - float(info["cube_start"][c["name"]][2])
            lift_mm.append(round(gain * 1e3, 1))
            lifted.append(bool(gain > 0.025))
        raw_arr = np.array(raw_log) if raw_log else np.zeros((0, 6))
        exec_arr = np.array(exec_log) if exec_log else np.zeros((0, 6))
        jitter = {}
        if len(raw_arr) > 1:
            d = np.abs(np.diff(raw_arr, axis=0))
            jitter = {"raw_mean_abs_delta": round(float(d.mean()), 5),
                      "raw_p95_abs_delta": round(float(np.percentile(d, 95)), 5),
                      "exec_mean_abs_delta": round(float(np.abs(np.diff(exec_arr, axis=0)).mean()), 5)
                      if len(exec_arr) > 1 else None}
        if actions_dir is not None and len(raw_arr):
            np.savez_compressed(actions_dir / f"ep{ep:03d}_seed{seed_rec}_actions.npz",
                                raw_rad=raw_arr, exec_rad=exec_arr)
        rec = {"episode": ep, "seed": seed_rec, "success": bool(ok),
               "cube1_placed": bool(cube1), "steps": steps_run, "colors": colors_rec,
               "cube_lifted": lifted, "cube_lift_gain_mm": lift_mm, "jitter": jitter,
               "elapsed_s": round(time.time() - t0, 1),
               "target_m": metrics["target_m"] if metrics else None,
               "cubes": metrics["cubes"] if metrics else None}
        results.append(rec)
        print(f"[ep {ep}] seed={seed_rec} success={ok} cube1={cube1} lifted={lifted} "
              f"steps={steps_run} ({time.time() - t0:.0f}s) "
              f"offsets_mm={[c['offset_mm'] for c in rec['cubes']] if rec['cubes'] else None}",
              flush=True)
        if renders_dir:
            Image.fromarray(first_frame).save(renders_dir / f"ep{ep:03d}_first.png")
            Image.fromarray(final_frame).save(renders_dir / f"ep{ep:03d}_final.png")
        if gif_dir is not None and gif_frames:
            tag = "success" if ok else "fail"
            gif_path = gif_dir / f"ep{ep:03d}_seed{seed_rec}_{tag}.gif"
            duration_ms = round(1000 * max(1, args.gif_every) / control_hz)
            gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:],
                               duration=duration_ms, loop=0)
            rec["gif"] = str(gif_path)
            print(f"  gif: {gif_path} ({len(gif_frames)} frames @ {duration_ms} ms)", flush=True)

    n_ok = sum(r["success"] for r in results)
    n_c1 = sum(r.get("cube1_placed", False) for r in results)
    n_lift1 = sum(1 for r in results if r.get("cube_lifted") and r["cube_lifted"][0])
    summary = {"checkpoint": args.checkpoint, "episodes": len(results),
               "successes": n_ok, "success_rate": n_ok / max(len(results), 1),
               "cube1_only_rate": n_c1 / max(len(results), 1),
               "cube1_lifted_rate": n_lift1 / max(len(results), 1),
               "n_action_steps": policy.config.n_action_steps,
               "num_steps": getattr(policy.config, "num_steps", None),
               "action_smoothing": args.action_smoothing,
               "gripper_smoothing": args.gripper_smoothing,
               "temporal_ensemble": args.temporal_ensemble,
               "train_placements": bool(args.train_placements),
               "adapter": args.adapter,
               "cube_color_rgb255": list(args.cube_color),
               "cube2_color_rgb255": list(args.cube2_color),
               "target_color_rgb255": list(args.target_color),
               "randomize_colors": bool(args.randomize_colors),
               "color_hue_deg": args.color_hue_deg,
               "color_sat_jitter": args.color_sat_jitter,
               "color_val_jitter": args.color_val_jitter,
               "gif_dir": str(gif_dir) if gif_dir else None}
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.results_json:
        Path(args.results_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results_json).write_text(json.dumps({**summary, "episodes_detail": results}, indent=2))
        print(f"wrote {args.results_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
