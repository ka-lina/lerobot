"""Prepare auto-real fine-tuning; start training only with --execute."""

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import yaml

from collect_planner import configuration, poses_for, read, write
from planner_core import JOINTS, digest


def prepare(config):
    spec, app, mapping, limits, _, _ = configuration(config["collection_config"])
    document, poses = poses_for(spec, mapping, limits)
    root = Path(spec["dataset"]["root"])
    info = read(root / "meta/info.json")
    if info["total_episodes"] < 1:
        raise ValueError("Collect successful episodes before training auto-real")
    collection_contract = read(root / "collection_contract.json")
    if (collection_contract["coordinate_profile_id"] != read(spec["coordinate_profile"])["profile_id"]
            or collection_contract["teaching_sha256"] != digest(document)
            or collection_contract["collection_sha256"] != digest(spec)):
        raise ValueError("Dataset, collection settings and teaching coordinates differ")
    base = Path(config["base_checkpoint"]).resolve()
    init = Path(config["init_checkpoint"]).resolve()
    if init == base or init in base.parents or base in init.parents:
        raise ValueError("Initialization checkpoint must be separate from the source checkpoint")
    if Path(config["output_dir"]).exists():
        raise ValueError("Training output already exists; choose a fresh output_dir")
    init.mkdir(parents=True, exist_ok=True)
    for path in base.iterdir():
        if path.is_file() and path.suffix in (".json", ".safetensors"):
            target = init / path.name
            if target.is_symlink():
                target.unlink()
            if path.name == "model.safetensors":
                if target.exists():
                    raise ValueError("Existing init weights are not a symlink; choose a fresh init_checkpoint")
                target.symlink_to(path)
            else:
                shutil.copy2(path, target)
    policy = read(init / "config.json")
    if policy["type"] != "smolvla":
        raise ValueError("auto-real initialization must be a SmolVLA checkpoint")
    policy["vlm_model_name"] = str(Path(app.policy.vlm_path).resolve())
    policy.update(config["policy"])
    policy["push_to_hub"] = False
    write(init / "config.json", policy)
    pre = read(init / "policy_preprocessor.json")
    for step in pre["steps"]:
        if step["registry_name"] == "tokenizer_processor":
            step["config"]["tokenizer_name"] = policy["vlm_model_name"]
    write(init / "policy_preprocessor.json", pre)
    # Deployment coordinates come from the physical teaching session, not SR defaults.
    deploy = yaml.safe_load(Path(config["deployment_config"]).read_text())
    deploy["robot"]["coordinate_profile"] = spec["coordinate_profile"]
    home = poses["home"].copy()
    home[-1] = poses["gripper_open"][-1]
    deploy["robot"]["home_pose"] = home.tolist()
    opened, closed = poses["gripper_open"][-1], poses["gripper_closed"][-1]
    deploy["robot"]["gripper_policy_range"] = [float(opened), float(closed)]
    deploy["robot"]["gripper_range"] = [float((v-mapping.offset[-1])/mapping.scale[-1]) for v in (opened, closed)]
    deploy["robot"]["joint_limits"] = limits.tolist()
    deploy["policy"]["path"] = str(Path(config["output_dir"]) / "checkpoints/last/pretrained_model")
    Path(config["deployment_config"]).write_text(yaml.safe_dump(deploy, sort_keys=False))
    argv = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
            f"--policy.path={init}", f"--dataset.repo_id={spec['dataset']['repo_id']}",
            f"--dataset.root={root.resolve()}", f"--output_dir={config['output_dir']}",
            f"--steps={config['steps']}", f"--batch_size={config['batch_size']}",
            f"--num_workers={config['num_workers']}", f"--save_freq={config['save_freq']}",
            f"--seed={config['seed']}", "--policy.push_to_hub=false", "--wandb.enable=false",
            '--rename_map={"observation.images.front":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}']
    return argv, spec, app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_auto-real.yaml")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    argv, spec, app = prepare(config)
    print(shlex.join(argv))
    if not args.execute:
        print("Prepared only; no training started. Add --execute when ready.")
        return
    subprocess.run(argv, check=True)
    contract = {"fps": app.control_hz,
                "state": {"names": JOINTS, "units": ["rad"]*6, "representation": "measured_joint_position"},
                "action": {"names": JOINTS, "units": ["rad"]*6, "representation": "absolute_joint_position_target"},
                "coordinate_mapping": {"status": "TAUGHT_PHYSICAL_ROUTES_NOMINAL_ENCODER_MAPPING",
                                       "profile_id": read(spec["coordinate_profile"])["profile_id"]}}
    for path in (Path(config["output_dir"])/"checkpoints").glob("*/pretrained_model"):
        write(path / "so101_policy_contract.json", contract)
        shutil.copy2(spec["coordinate_profile"], path / "so101_real_coordinate_profile.json")
    print("auto-real trained; deployment config:", config["deployment_config"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
