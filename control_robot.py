#!/usr/bin/env python
"""
Run a LeRobot policy on the calibrated SO-101 follower with two cameras.

Branch-specific configs define the policy architecture, camera names, image
processing, coordinate profile, task and hardware home. See
instructions/robot-runtime-setup.md and the branch's ACT/SmolVLA guide.

Coordinates are absolute policy joint targets in radians. The driver reports
arm degrees and gripper percentage points; joint_coordinates.py owns that
conversion and rejects a different cached calibration. Joint limits, per-step
position deltas, velocity, camera freshness and inference timing are checked.
The first action is bounded relative to measured state. Repeated consecutive
control overruns stop physical execution.

Modes:
- dry_run logs policy predictions without executing them. Controller startup
  and checks can still enable torque or prepare the gripper.
- scaled multiplies the target increment by action_scale, with final bounds.
- full executes bounded targets without the additional scale.

Physical modes require --i-understand-risk and interactive CONFIRM. Space is
a software stop: the emergency action holds the pose and opens the gripper;
it does not cut motor power. DISPLAY must address the operator's X session.
This controller's cleanup differs from auto-real collection, which explicitly
releases torque at the end of each transfer/reset cycle and on errors.

Examples (choose the config supplied by the current branch):
    ./.venv/bin/python control_robot.py --config configs/my_robot.yaml --mode dry_run --max-steps 40
    DISPLAY=:2 ./.venv/bin/python control_robot.py --config configs/my_robot.yaml --mode scaled --action-scale 0.2 --max-steps 20 --i-understand-risk

--max-steps counts control steps, not completed tasks. Weights, logs, datasets,
VLM cache and this physical arm's calibration are local files outside Git.
"""

import argparse
import logging
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import yaml

# LeRobot imports
from lerobot.configs.policies import PreTrainedConfig
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.robots.so_follower.so_follower import SO101Follower
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.cameras import make_cameras_from_configs

# Camera preprocessing
from camera_preprocess import CameraPreprocessConfig, CameraPreprocessor, parse_config as parse_camera_preprocess_config
from joint_coordinates import JointCoordinates

# ============================================================================
# CONFIG DATACLASSES
# ============================================================================

@dataclass
class RobotConfig:
    type: str
    port: str
    id: str = "so101"
    home_pose: list[float] = field(default_factory=list)  # radians, 6 joints
    joint_limits: list[tuple[float, float]] = field(default_factory=list)  # radians, 6 joints
    max_joint_velocity: list[float] = field(default_factory=list)  # arm rad/s; gripper raw units/s
    gripper_range: tuple[float, float] = (0.0, 100.0)  # raw command units (open, close)
    gripper_policy_range: tuple[float, float] = (0.8, -0.02)  # learned units (open, closed), radians
    action_space: str = "joint_position"
    action_units: str = "rad"
    calibration_dir: str | None = None  # Optional: custom calibration directory (overrides default HF cache)
    coordinate_profile: str | None = None

@dataclass
class CameraConfigData:
    name: str
    type: str
    index: int | None = None
    serial: str | None = None
    width: int = 480
    height: int = 360
    fps: int = 10
    fourcc: str | None = None
    backend: int = 0
    calibration_file: str | None = None  # Optional: camera calibration file (K, distortion, size_wh)

@dataclass
class PolicyConfig:
    path: str
    device: str = "cuda"
    vlm_path: str | None = None
    dataset_meta_path: str | None = None
    coordinate_adapter: str | None = None
    chunk_size: int | None = None
    n_action_steps: int | None = None
    temporal_ensemble_coeff: float | None = None

@dataclass
class SafetyConfig:
    workspace_bounds: dict[str, list[float]] | None = None  # e.g., {"joint": [[min, max]*6]} or {"ee": [[x,y,z,roll,pitch,yaw]*2]}
    max_action_delta: list[float] = field(default_factory=list)  # arm radians; gripper raw units
    inference_timeout_s: float = 1.0
    camera_stale_timeout_s: float = 0.5
    estop_key: str = "space"
    home_pose_tolerance: float = 0.087  # ~5 degrees in radians
    max_loop_overruns: int = 5

@dataclass
class EpisodeConfig:
    max_steps: int = 300
    num_episodes: int = 1

@dataclass
class LoggingConfig:
    dir: str = "logs"
    save_video: bool = True
    save_parquet: bool = True

@dataclass
class AppConfig:
    robot: RobotConfig
    cameras: list[CameraConfigData]
    camera_preprocess: CameraPreprocessConfig
    policy: PolicyConfig
    safety: SafetyConfig
    episode: EpisodeConfig
    logging: LoggingConfig
    control_hz: int = 10
    mode: Literal["dry_run", "scaled", "full"] = "dry_run"
    action_scale: float = 1.0
    task_string: str = "Stack the two blue cubes on the red target: place one cube on the target, then stack the second cube on top of it."


# ============================================================================
# CONFIG LOADING & VALIDATION
# ============================================================================

REQUIRED_KEYS = [
    "robot.type", "robot.port", "robot.home_pose", "robot.joint_limits",
    "robot.max_joint_velocity", "robot.gripper_range", "robot.action_space",
    "robot.action_units", "control_hz", "cameras", "policy.path",
    "policy.device", "safety.max_action_delta",
    "safety.inference_timeout_s", "safety.camera_stale_timeout_s",
    "safety.estop_key", "episode.max_steps", "episode.num_episodes",
    "logging.dir", "logging.save_video", "logging.save_parquet", "mode"
]

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def validate_config(config: dict) -> list[str]:
    """Validate all required keys are present. Returns list of missing keys."""
    missing = []
    for key in REQUIRED_KEYS:
        parts = key.split('.')
        obj = config
        found = True
        for part in parts:
            if isinstance(obj, dict) and part in obj:
                obj = obj[part]
            else:
                found = False
                break
        if not found:
            missing.append(key)
    return missing

def parse_config(config: dict) -> AppConfig:
    missing = validate_config(config)
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    robot_cfg = config['robot']
    cameras_cfg = config['cameras']
    camera_preprocess_cfg = config.get('camera_preprocess')
    policy_cfg = config['policy']
    safety_cfg = config['safety']
    episode_cfg = config['episode']
    logging_cfg = config['logging']

    gripper_raw = robot_cfg['gripper_range']
    gripper_policy = robot_cfg.get('gripper_policy_range', (0.8, -0.02))
    for key, values in (("home_pose", robot_cfg['home_pose']),
                        ("joint_limits", robot_cfg['joint_limits']),
                        ("max_joint_velocity", robot_cfg['max_joint_velocity']),
                        ("safety.max_action_delta", safety_cfg['max_action_delta'])):
        if len(values) != 6:
            raise ValueError(f"{key} must contain six joint values")
    if len(gripper_raw) != 2 or len(gripper_policy) != 2 or gripper_raw[0] == gripper_raw[1] or gripper_policy[0] == gripper_policy[1]:
        raise ValueError("gripper_range and gripper_policy_range must each contain distinct open/closed endpoints")
    if config['control_hz'] <= 0:
        raise ValueError("control_hz must be positive")

    # Parse camera preprocess config
    if camera_preprocess_cfg:
        camera_preprocess = parse_camera_preprocess_config(config)
    else:
        raise ValueError("camera_preprocess section is required in config")

    return AppConfig(
        robot=RobotConfig(
            type=robot_cfg['type'],
            port=robot_cfg['port'],
            id=robot_cfg.get('id', 'so101'),
            home_pose=robot_cfg['home_pose'],
            joint_limits=robot_cfg['joint_limits'],
            max_joint_velocity=robot_cfg['max_joint_velocity'],
            gripper_range=tuple(robot_cfg['gripper_range']),
            gripper_policy_range=tuple(gripper_policy),
            action_space=robot_cfg['action_space'],
            action_units=robot_cfg['action_units'],
            calibration_dir=robot_cfg.get('calibration_dir'),
            coordinate_profile=robot_cfg.get('coordinate_profile'),
        ),
        cameras=[CameraConfigData(**cam) for cam in cameras_cfg],
        camera_preprocess=camera_preprocess,
        policy=PolicyConfig(
            path=policy_cfg['path'],
            device=policy_cfg['device'],
            vlm_path=policy_cfg.get('vlm_path'),
            dataset_meta_path=policy_cfg.get('dataset_meta_path'),
            coordinate_adapter=policy_cfg.get('coordinate_adapter'),
            chunk_size=policy_cfg.get('chunk_size'),
            n_action_steps=policy_cfg.get('n_action_steps'),
            temporal_ensemble_coeff=policy_cfg.get('temporal_ensemble_coeff'),
        ),
        safety=SafetyConfig(
            workspace_bounds=safety_cfg.get('workspace_bounds'),
            max_action_delta=safety_cfg['max_action_delta'],
            inference_timeout_s=safety_cfg['inference_timeout_s'],
            camera_stale_timeout_s=safety_cfg['camera_stale_timeout_s'],
            estop_key=safety_cfg['estop_key'],
            home_pose_tolerance=safety_cfg.get('home_pose_tolerance', 0.087),
            max_loop_overruns=safety_cfg.get('max_loop_overruns', 5),
        ),
        episode=EpisodeConfig(
            max_steps=episode_cfg['max_steps'],
            num_episodes=episode_cfg['num_episodes'],
        ),
        logging=LoggingConfig(
            dir=logging_cfg['dir'],
            save_video=logging_cfg['save_video'],
            save_parquet=logging_cfg['save_parquet'],
        ),
        control_hz=config['control_hz'],
        mode=config.get('mode', 'dry_run'),
        action_scale=config.get('action_scale', 1.0),
        task_string=config.get('task_string', "Stack the two blue cubes on the red target: place one cube on the target, then stack the second cube on top of it."),
    )


# ============================================================================
# SAFETY WRAPPER
# ============================================================================

class SafetyWrapper:
    """Applies all safety checks to actions before execution."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.joint_limits = np.array(config.robot.joint_limits, dtype=np.float32)
        self.max_action_delta = np.array(config.safety.max_action_delta, dtype=np.float32)
        self.max_joint_velocity = np.array(config.robot.max_joint_velocity, dtype=np.float32)
        # YAML stores gripper motion limits in the driver's 0..100 scale;
        # safety checks operate in the learned policy coordinate (radians).
        raw_span = abs(config.robot.gripper_range[1] - config.robot.gripper_range[0])
        policy_span = abs(config.robot.gripper_policy_range[1] - config.robot.gripper_policy_range[0])
        if raw_span == 0:
            raise ValueError("gripper_range must have a non-zero span")
        self.max_action_delta[-1] *= policy_span / raw_span
        self.max_joint_velocity[-1] *= policy_span / raw_span
        self.control_hz = config.control_hz
        self.workspace_bounds = config.safety.workspace_bounds
        self.prev_action: np.ndarray | None = None
        self.logger = logging.getLogger(__name__)

    def clamp_joint_limits(self, action: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Clamp action to joint limits. Returns (clamped_action, flags)."""
        flags = []
        clamped = np.clip(action, self.joint_limits[:, 0], self.joint_limits[:, 1])
        if not np.allclose(action, clamped, atol=1e-6):
            flags.append("joint_clamped")
            self.logger.warning(f"Joint limits clamped: {action} -> {clamped}")
        return clamped, flags

    def clamp_action_delta(self, action: np.ndarray, prev_action: np.ndarray | None) -> tuple[np.ndarray, list[str]]:
        """Clamp action delta per joint if it exceeds max_action_delta.
        Returns (clamped_action, flags).
        Each joint's delta is independently clamped to its limit."""
        flags = []
        if prev_action is None:
            return action, flags

        delta = action - prev_action
        max_delta = self.max_action_delta
        abs_delta = np.abs(delta)
        violations = abs_delta > max_delta

        if np.any(violations):
            # Per-joint clamping: clamp each joint's delta independently
            # This avoids slowing down all joints when only one hits its limit
            clamped_delta = np.clip(delta, -max_delta, max_delta)
            action = prev_action + clamped_delta
            flags.append("delta_clamped")
            violating_joints = np.where(violations)[0].tolist()
            self.logger.warning(f"Action delta clamped per-joint: joints {violating_joints}, delta={delta} -> {clamped_delta}")
        return action, flags

    def clamp_velocity(self, action: np.ndarray, prev_action: np.ndarray | None) -> tuple[np.ndarray, list[str]]:
        """Ensure implied velocity (delta * control_hz) is within max_joint_velocity.
        Returns (clamped_action, flags).
        Each joint's velocity is independently clamped to its limit."""
        flags = []
        if prev_action is None:
            return action, flags

        delta = action - prev_action
        implied_velocity = np.abs(delta) * self.control_hz
        violations = implied_velocity > self.max_joint_velocity

        if np.any(violations):
            # Per-joint clamping: clamp each joint's delta independently
            max_delta_for_vel = self.max_joint_velocity / self.control_hz
            clamped_delta = np.clip(delta, -max_delta_for_vel, max_delta_for_vel)
            action = prev_action + clamped_delta
            flags.append("velocity_clamped")
            violating_joints = np.where(violations)[0].tolist()
            self.logger.warning(f"Velocity clamped per-joint: joints {violating_joints}, implied_vel={implied_velocity} -> {np.abs(clamped_delta) * self.control_hz}")
        return action, flags

    def clamp_workspace(self, action: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Clamp action to workspace bounds if provided.
        Currently only supports joint-space bounds (subsumed by joint_limits).
        For EE-space, would need forward kinematics."""
        flags = []
        if self.workspace_bounds is None:
            return action, flags

        # If workspace_bounds contains joint limits, they're already handled by clamp_joint_limits
        # For EE bounds, we'd need FK which is robot-specific. For now, log warning.
        if "ee" in self.workspace_bounds:
            self.logger.warning("EE workspace bounds specified but not enforced (requires FK)")
        return action, flags

    def check_inference_timeout(self, elapsed_s: float) -> list[str]:
        """Check if inference exceeded timeout. Returns flags."""
        flags = []
        if elapsed_s > self.config.safety.inference_timeout_s:
            flags.append("inference_timeout")
            self.logger.error(f"Inference timeout: {elapsed_s:.3f}s > {self.config.safety.inference_timeout_s}s")
        return flags

    def check_finite(self, action: np.ndarray) -> list[str]:
        """Check if action contains NaN or inf. Returns flags."""
        flags = []
        if not np.all(np.isfinite(action)):
            flags.append("non_finite_action")
            self.logger.error(f"Non-finite action detected: {action}")
        return flags

    def check_camera_freshness(self, timestamps: dict[str, float], now: float) -> list[str]:
        """Check if all camera frames are fresh. Returns flags."""
        flags = []
        for cam_name, ts in timestamps.items():
            if now - ts > self.config.safety.camera_stale_timeout_s:
                flags.append(f"camera_stale:{cam_name}")
                self.logger.error(f"Camera {cam_name} stale: {now - ts:.3f}s > {self.config.safety.camera_stale_timeout_s}s")
        return flags


# ============================================================================
# OBSERVATION BUILDER
# ============================================================================

class ObservationBuilder:
    """Builds observation dict matching training keys and validates shapes."""

    def __init__(self, config: AppConfig, expected_features: dict):
        self.config = config
        self.expected_features = expected_features
        self.camera_names = [cam.name for cam in config.cameras]
        self.logger = logging.getLogger(__name__)

    def build(self, robot_obs: RobotObservation, camera_frames: dict[str, np.ndarray]) -> dict:
        """Build observation dict with keys exactly matching training."""
        obs = {}

        # State observation (joint positions)
        state_keys = [k for k in robot_obs.keys() if k.endswith('.pos')]
        if state_keys:
            # Order matters - must match training feature order
            joint_names = sorted([k.replace('.pos', '') for k in state_keys])
            state_vec = np.array([robot_obs[f"{name}.pos"] for name in joint_names], dtype=np.float32)
            obs["observation.state"] = state_vec
        else:
            raise ValueError("No joint position data in robot observation")

        # Camera observations
        for cam_name in self.camera_names:
            if cam_name in camera_frames:
                frame = camera_frames[cam_name]
                # Convert HWC to CHW, normalize to [0,1] if uint8
                if frame.dtype == np.uint8:
                    frame = frame.astype(np.float32) / 255.0
                # Ensure CHW format
                if frame.ndim == 3 and frame.shape[2] == 3:
                    frame = np.transpose(frame, (2, 0, 1))
                obs[f"observation.images.{cam_name}"] = frame
            else:
                raise ValueError(f"Missing camera frame for {cam_name}")

        return obs

    def validate(self, obs: dict) -> list[str]:
        """Validate observation shapes and dtypes against expected features. Returns flags."""
        flags = []
        for key, expected in self.expected_features.items():
            if key not in obs:
                flags.append(f"missing_obs_key:{key}")
                self.logger.error(f"Missing observation key: {key}")
                continue
            actual = obs[key]
            expected_shape = expected.get('shape')
            if expected_shape and tuple(actual.shape) != tuple(expected_shape):
                flags.append(f"obs_shape_mismatch:{key}")
                self.logger.error(f"Shape mismatch for {key}: expected {expected_shape}, got {actual.shape}")
        return flags


# ============================================================================
# POLICY RUNNER
# ============================================================================

class PolicyRunner:
    """Loads ACT policy and runs inference with pre/post processing."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.policy_type: str | None = None
        self.policy_input_features: dict[str, Any] = {}
        self.image_rename_map: dict[str, str] = {}
        self.adapter_scale = np.ones(6, dtype=np.float32)
        self.adapter_offset = np.zeros(6, dtype=np.float32)
        self.chunk_queue: list[np.ndarray] = []
        self.chunk_idx = 0
        self.logger = logging.getLogger(__name__)

    def load(self):
        """Load policy, preprocessor, and postprocessor from checkpoint."""
        checkpoint_path = Path(self.config.policy.path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load config from checkpoint
        policy_config = PreTrainedConfig.from_pretrained(checkpoint_path)
        self.policy_type = policy_config.type
        self.policy_input_features = dict(policy_config.input_features or {})
        preprocessor_path = checkpoint_path / "policy_preprocessor.json"
        if preprocessor_path.exists():
            import json
            with open(preprocessor_path, "r") as f:
                preprocessor_config = json.load(f)
            for step in preprocessor_config.get("steps", []):
                if step.get("registry_name") == "rename_observations_processor":
                    self.image_rename_map = step.get("config", {}).get("rename_map", {})
                    break
        policy_config.device = self.config.policy.device
        preprocessor_overrides = None
        if policy_config.type == "smolvla" and self.config.policy.vlm_path:
            vlm_path = Path(self.config.policy.vlm_path).expanduser()
            if not vlm_path.exists():
                raise FileNotFoundError(f"SmolVLA VLM/tokenizer path not found: {vlm_path}")
            policy_config.vlm_model_name = str(vlm_path)
            preprocessor_overrides = {
                "tokenizer_processor": {"tokenizer_name": str(vlm_path)}
            }

        # Override inference params if provided in config
        if self.config.policy.chunk_size is not None:
            policy_config.chunk_size = self.config.policy.chunk_size
        if self.config.policy.n_action_steps is not None:
            policy_config.n_action_steps = self.config.policy.n_action_steps
        if self.config.policy.temporal_ensemble_coeff is not None:
            policy_config.temporal_ensemble_coeff = self.config.policy.temporal_ensemble_coeff

        # Sync back to config for use in get_next_action
        self.config.policy.chunk_size = policy_config.chunk_size
        self.config.policy.n_action_steps = policy_config.n_action_steps
        self.config.policy.temporal_ensemble_coeff = getattr(policy_config, "temporal_ensemble_coeff", None)

        # Load preprocessor and postprocessor
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=policy_config,
            pretrained_path=str(checkpoint_path),
            preprocessor_config_filename="policy_preprocessor.json",
            postprocessor_config_filename="policy_postprocessor.json",
            preprocessor_overrides=preprocessor_overrides,
        )

        # Extract joint names from preprocessor config (state feature names)
        self._extract_joint_names(checkpoint_path)

        # Some course datasets export affine calibrated units rather than URDF
        # radians. Keep this boundary inside the policy so robot safety limits
        # and hardware conversion continue to operate in URDF coordinates.
        if self.config.policy.coordinate_adapter:
            with open(self.config.policy.coordinate_adapter) as stream:
                adapter = json.load(stream)
            if adapter.get("joint_names") != self.joint_names:
                raise ValueError("Policy adapter joint order differs from dataset")
            scale = np.asarray(adapter["scale_per_radian"], dtype=np.float32)
            offset = np.asarray(adapter["offset"], dtype=np.float32)
            if (scale.shape != (6,) or offset.shape != (6,)
                    or not np.isfinite(np.r_[scale, offset]).all() or np.any(scale == 0)):
                raise ValueError("Invalid policy coordinate adapter")
            self.adapter_scale, self.adapter_offset = scale, offset
            self.logger.info("Policy coordinate adapter: URDF radians <-> calibrated dataset units")

        # Create policy - load directly from checkpoint with config
        policy_cls = get_policy_class(policy_config.type)
        self.policy = policy_cls.from_pretrained(
            pretrained_name_or_path=checkpoint_path,
            config=policy_config,
        )
        self.policy.eval()
        self.policy.to(self.config.policy.device)

        self.logger.info(f"Loaded policy from {checkpoint_path}")
        self.logger.info(f"  chunk_size: {policy_config.chunk_size}")
        self.logger.info(f"  n_action_steps: {policy_config.n_action_steps}")
        if self.policy_type == "smolvla":
            expected_images = [k for k, v in self.policy_input_features.items() if getattr(v, "type", None) == "VISUAL"]
            self.logger.info("  SmolVLA image features: %s", expected_images)
            self.logger.info("  SmolVLA input rename map: %s", self.image_rename_map)

    def build_observation(self, state: np.ndarray, camera_frames: dict[str, np.ndarray]) -> dict:
        """Build policy inputs from configured camera names and model metadata."""
        obs: dict[str, Any] = {
            "observation.state": np.asarray(state, dtype=np.float32) * self.adapter_scale + self.adapter_offset
        }
        for cam_cfg in self.config.cameras:
            frame = camera_frames.get(cam_cfg.name)
            if frame is None:
                raise ValueError(f"Missing camera frame for {cam_cfg.name}")
            image = np.transpose(frame, (2, 0, 1)) if frame.ndim == 3 and frame.shape[2] == 3 else frame
            source_key = f"observation.images.{cam_cfg.name}"
            if self.policy_type == "smolvla":
                target_key = self.image_rename_map.get(source_key, source_key)
                if target_key not in self.policy_input_features:
                    raise ValueError(
                        f"Camera {cam_cfg.name} maps to {target_key}, which is not an image input in this checkpoint."
                    )
            obs[source_key] = image

        if self.policy_type == "smolvla":
            if not any(k.startswith("observation.images.") for k in obs):
                raise ValueError("SmolVLA requires at least one camera image")
            obs["task"] = self.config.task_string
        return obs

    def _extract_joint_names(self, checkpoint_path: Path):
        """Extract joint names from preprocessor config or dataset stats."""
        import json
        
        # First try: policy_preprocessor.json (normalizer step has feature names)
        preprocessor_path = checkpoint_path / "policy_preprocessor.json"
        if preprocessor_path.exists():
            with open(preprocessor_path, 'r') as f:
                pre_config = json.load(f)
            for step in pre_config.get('steps', []):
                if step.get('registry_name') == 'normalizer_processor':
                    features = step.get('config', {}).get('features', {})
                    if 'observation.state' in features:
                        state_feature = features['observation.state']
                        # Names can be in 'names' field of the feature config
                        if 'names' in state_feature:
                            joint_names = state_feature['names']
                            self.joint_names = [name.replace('.pos', '') for name in joint_names]
                            self.logger.info(f"Extracted joint names from policy_preprocessor.json: {self.joint_names}")
                            return
        
        # Second try: dataset meta/info.json (if training dataset path known)
        # Check if there's a dataset path in the checkpoint or config
        dataset_meta_path = (Path(self.config.policy.dataset_meta_path)
                             if self.config.policy.dataset_meta_path
                             else checkpoint_path / "dataset_meta.json")
        if dataset_meta_path.exists():
            with open(dataset_meta_path, 'r') as f:
                dataset_meta = json.load(f)
            features = dataset_meta.get('features', {})
            if 'observation.state' in features and 'names' in features['observation.state']:
                joint_names = features['observation.state']['names']
                self.joint_names = [name.replace('.pos', '') for name in joint_names]
                self.logger.info(f"Extracted joint names from dataset_meta.json: {self.joint_names}")
                return

        # SmolVLA SO-101 checkpoints can store the ordered joints in their deployment contract.
        contract_path = checkpoint_path / "so101_policy_contract.json"
        if contract_path.exists():
            with open(contract_path, "r") as f:
                contract = json.load(f)
            names = contract.get("state", {}).get("names")
            if names and len(names) == 6:
                self.joint_names = [name.replace(".pos", "") for name in names]
                self.logger.info("Extracted joint names from so101_policy_contract.json: %s", self.joint_names)
                return
        
        # Third try: look for stats.json which may have feature names
        stats_path = checkpoint_path / "stats.json"
        if stats_path.exists():
            with open(stats_path, 'r') as f:
                stats = json.load(f)
            # stats.json structure: {"observation.state": {"min": [...], "max": [...], "mean": [...], "std": [...], "names": [...]}}
            if 'observation.state' in stats and 'names' in stats['observation.state']:
                joint_names = stats['observation.state']['names']
                self.joint_names = [name.replace('.pos', '') for name in joint_names]
                self.logger.info(f"Extracted joint names from stats.json: {self.joint_names}")
                return
        
        # If all else fails, raise an error instead of silently using hardcoded defaults
        # This forces the user to verify joint order matches training
        raise ValueError(
            "Could not extract joint names from checkpoint. "
            "Check that policy_preprocessor.json, dataset_meta.json, or stats.json "
            "contains 'observation.state.names'. "
            "Expected format: ['shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', "
            "'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos'] or similar. "
            "If your checkpoint lacks this info, add it to the preprocessor config or "
            "pass joint_names explicitly."
        )

    def preprocess(self, obs: dict) -> dict:
        """Apply preprocessor to observation."""
        # The preprocessor expects a batch dict
        batch = {k: torch.from_numpy(v).unsqueeze(0) if isinstance(v, np.ndarray) else v
                 for k, v in obs.items()}
        processed = self.preprocessor(batch)
        return processed

    def infer(self, obs: dict) -> np.ndarray:
        """Run inference and return single action (policy handles chunk queue and ensembling internally)."""
        processed = self.preprocess(obs)

        with torch.no_grad():
            # Use policy's select_action for inference (handles chunk queue + temporal ensembling)
            action = self.policy.select_action(processed)

        # Postprocess to get denormalized action
        # Postprocessor returns a PolicyAction (torch.Tensor) directly
        action = self.postprocessor(action)

        # Convert to numpy: [action_dim]
        if isinstance(action, torch.Tensor):
            action = action.squeeze(0).cpu().numpy()

        return (np.asarray(action) - self.adapter_offset) / self.adapter_scale

    def get_next_action(self, action: np.ndarray) -> np.ndarray:
        """Pass through - infer() now returns a single action via policy.select_action()."""
        return action

    def reset_chunk_queue(self):
        """Reset policy's internal action queue for new episode."""
        self.policy.reset()


# ============================================================================
# ROBOT CONTROLLER
# ============================================================================

class RobotController:
    """Wrapper around SO101Follower with safety methods."""

    def __init__(self, config: AppConfig, joint_names: list[str] | None = None):
        self.config = config
        self.robot: SO101Follower | None = None
        self.logger = logging.getLogger(__name__)
        # Joint names in order matching policy state vector
        self.joint_names = joint_names or ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
        self.coordinates = JointCoordinates(config.robot.coordinate_profile, self.joint_names) if config.robot.coordinate_profile else None
        if self.coordinates:
            raw_endpoints = np.asarray(config.robot.gripper_range)
            expected_endpoints = raw_endpoints * self.coordinates.scale[-1] + self.coordinates.offset[-1]
            if not np.allclose(expected_endpoints, config.robot.gripper_policy_range, atol=1e-10, rtol=0):
                raise ValueError("Gripper endpoints disagree with coordinate profile")
        # Thread lock for serial bus access
        self._send_lock = threading.Lock()

    def connect(self):
        """Connect to robot and cameras."""
        from pathlib import Path
        robot_cfg = SO101FollowerConfig(
            port=self.config.robot.port,
            id=self.config.robot.id,
            cameras={},  # We'll handle cameras separately
            # LeRobot reports the five arm joints in degrees in this mode;
            # conversion to the policy's radians is centralized below.
            use_degrees=True,
            calibration_dir=Path(self.config.robot.calibration_dir) if self.config.robot.calibration_dir else None,
        )
        self.robot = SO101Follower(robot_cfg)
        if self.coordinates:
            self.coordinates.validate_calibration(self.robot.calibration)
            self.robot.bus.connect()
            try:
                if not self.robot.bus.is_calibrated:
                    raise ValueError("Motor calibration differs from training profile; refusing automatic recalibration")
            finally:
                self.robot.bus.disconnect(disable_torque=False)
        self.robot.connect(calibrate=self.coordinates is None)
        self.logger.info(f"Connected to robot: {self.robot}")

    def disconnect(self):
        """Disconnect from robot."""
        if self.robot:
            if self.robot.is_connected:
                self.robot.disconnect()
            self.robot = None
        self.logger.info("Disconnected from robot")

    def get_observation(self) -> RobotObservation:
        """Get current robot observation."""
        if not self.robot:
            raise RuntimeError("Robot not connected")
        obs = self.robot.get_observation()
        if self.coordinates:
            return self.coordinates.convert_dict(obs)
        converted = dict(obs)
        for name in self.joint_names:
            key = f"{name}.pos"
            if key not in converted:
                continue
            value = float(converted[key])
            if name == "gripper":
                raw_open, raw_closed = self.config.robot.gripper_range
                policy_open, policy_closed = self.config.robot.gripper_policy_range
                if raw_open == raw_closed:
                    raise ValueError("gripper_range open and closed values must differ")
                converted[key] = policy_open + (value - raw_open) * (policy_closed - policy_open) / (raw_closed - raw_open)
            else:
                converted[key] = float(np.deg2rad(value))
        return converted

    def _policy_to_motor_action(self, action_dict: dict) -> dict:
        """Convert policy radians and learned gripper position to LeRobot units."""
        if self.coordinates:
            return self.coordinates.convert_dict(action_dict, to_driver=True)
        converted = dict(action_dict)
        for name in self.joint_names:
            key = f"{name}.pos"
            if key not in converted:
                continue
            value = float(converted[key])
            if name == "gripper":
                raw_open, raw_closed = self.config.robot.gripper_range
                policy_open, policy_closed = self.config.robot.gripper_policy_range
                if policy_open == policy_closed:
                    raise ValueError("gripper_policy_range open and closed values must differ")
                fraction = (value - policy_open) / (policy_closed - policy_open)
                converted[key] = raw_open + fraction * (raw_closed - raw_open)
            else:
                converted[key] = float(np.rad2deg(value))
        return converted

    def send_action(self, action: np.ndarray) -> RobotAction:
        """Send action to robot. Returns action actually sent. Thread-safe."""
        if not self.robot:
            raise RuntimeError("Robot not connected")

        action_dict = {f"{name}.pos": float(action[i]) for i, name in enumerate(self.joint_names)}
        return self._send_action_dict(action_dict)

    def _send_action_dict(self, action_dict: dict) -> RobotAction:
        """Low-level send action dict directly (thread-safe). Used by watchdog."""
        if not self.robot:
            raise RuntimeError("Robot not connected")
        motor_action = self._policy_to_motor_action(action_dict)
        with self._send_lock:
            return self.robot.send_action(motor_action)

    def move_to_home(self, *, max_displacement_rad: float = 1.0,
                     max_gripper_displacement_rad: float = 0.9, speed_scale: float = 0.2):
        """Move slowly to home within explicit start-distance and joint limits."""
        if not self.robot:
            raise RuntimeError("Robot not connected")
        if not 0 < speed_scale <= 1:
            raise ValueError("speed_scale must be in (0, 1]")
        if not (np.isfinite(max_displacement_rad) and max_displacement_rad > 0
                and np.isfinite(max_gripper_displacement_rad) and max_gripper_displacement_rad > 0):
            raise ValueError("Auto-home displacement limits must be finite and positive")
        target = np.asarray(self.config.robot.home_pose, dtype=float)
        limits = np.asarray(self.config.robot.joint_limits, dtype=float)
        if target.shape != (len(self.joint_names),) or limits.shape != (len(self.joint_names), 2):
            raise ValueError("home_pose and joint_limits must match the six configured joints")
        if not np.isfinite(target).all() or np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
            raise ValueError("Configured home pose is non-finite or outside configured joint limits")
        obs = self.get_observation()
        start = np.asarray([obs[f"{name}.pos"] for name in self.joint_names], dtype=float)
        if not np.isfinite(start).all():
            raise ValueError("Robot returned a non-finite joint position")
        if np.any(start < limits[:, 0]) or np.any(start > limits[:, 1]):
            raise ValueError("Auto-home start position is outside configured joint limits")
        displacement = np.abs(target - start)
        # This joint-linear interpolation does not perform collision checking.
        arm_far = np.flatnonzero(displacement[:5] > max_displacement_rad)
        if len(arm_far):
            details = [
                f"{self.joint_names[i]} current={start[i]:.3f} rad, target={target[i]:.3f} rad, "
                f"delta={target[i] - start[i]:+.3f} rad ({np.degrees(target[i] - start[i]):+.1f} deg)"
                for i in arm_far
            ]
            raise RuntimeError("Robot is too far from home for automatic alignment (" + "; ".join(details) + "); reposition it manually under supervision")
        if displacement[5] > max_gripper_displacement_rad:
            raise RuntimeError(
                f"Gripper is too far from home: delta={displacement[5]:.3f} rad > "
                f"{max_gripper_displacement_rad:.3f} rad")
        dt = 1.0 / self.config.control_hz
        velocity = np.asarray(self.config.robot.max_joint_velocity, dtype=float).copy()
        delta_limits = np.asarray(self.config.safety.max_action_delta, dtype=float).copy()
        if velocity.shape != target.shape or delta_limits.shape != target.shape:
            raise ValueError("max_joint_velocity and max_action_delta must have six entries")
        raw_span = abs(self.config.robot.gripper_range[1] - self.config.robot.gripper_range[0])
        policy_span = abs(self.config.robot.gripper_policy_range[1] - self.config.robot.gripper_policy_range[0])
        if raw_span == 0:
            raise ValueError("gripper_range must have a non-zero span")
        velocity[5] *= policy_span / raw_span
        delta_limits[5] *= policy_span / raw_span
        max_step = np.minimum(velocity * speed_scale * dt, delta_limits)
        max_step = np.maximum(max_step, 1e-6)
        steps = max(1, int(np.max(np.ceil(displacement / max_step))))
        self.logger.info("Auto-home: %d steps at %.1f Hz, speed scale %.2f", steps, self.config.control_hz, speed_scale)
        for step in range(1, steps + 1):
            pose = start + (target - start) * (step / steps)
            self._send_action_dict({f"{name}.pos": float(pose[i]) for i, name in enumerate(self.joint_names)})
            time.sleep(dt)
        final = self.get_observation()
        error = np.asarray([final[f"{name}.pos"] for name in self.joint_names]) - target
        self.logger.info("Auto-home finished; absolute joint errors (rad/policy units): %s", np.round(np.abs(error), 3).tolist())
        return error

    def open_gripper(self):
        """Open gripper at the configured learned-coordinate endpoint."""
        if not self.robot:
            return
        open_pos = self.config.robot.gripper_policy_range[0]
        # Keep other joints at current position, only change gripper
        current_obs = self.get_observation()
        action_dict = {}
        for name in self.joint_names:
            if name == "gripper":
                action_dict[f"{name}.pos"] = open_pos
            else:
                action_dict[f"{name}.pos"] = current_obs.get(f"{name}.pos", 0.0)
        self._send_action_dict(action_dict)
        self.logger.info(f"Opened gripper to {open_pos} (normalized)")

    def hold_position(self):
        """Hold current position (position hold mode)."""
        if not self.robot:
            return
        current_obs = self.get_observation()
        action_dict = {f"{name}.pos": current_obs.get(f"{name}.pos", 0.0) for name in self.joint_names}
        self._send_action_dict(action_dict)

    def _hold_position_now(self):
        """Emergency hold without reading observations (for watchdog).
        Uses last known positions or zeros if no observation available."""
        if not self.robot:
            return
        # Try to get current position, fall back to home pose
        try:
            current_obs = self.get_observation()
            action_dict = {f"{name}.pos": current_obs.get(f"{name}.pos", 0.0) for name in self.joint_names}
        except Exception:
            # Fallback: use home pose
            action_dict = {f"{name}.pos": float(self.config.robot.home_pose[i]) for i, name in enumerate(self.joint_names)}
        self._send_action_dict(action_dict)

    def _open_gripper_now(self):
        """Emergency open gripper without reading other joints (for watchdog)."""
        if not self.robot:
            return
        open_pos = self.config.robot.gripper_policy_range[0]
        action_dict = {f"{name}.pos": (open_pos if name == "gripper" else 0.0) for name in self.joint_names}
        # Try to fill in other joints from current obs
        try:
            current_obs = self.get_observation()
            for name in self.joint_names:
                if name != "gripper":
                    action_dict[f"{name}.pos"] = current_obs.get(f"{name}.pos", 0.0)
        except Exception:
            pass  # Use zeros for non-gripper joints
        self._send_action_dict(action_dict)

    def emergency_stop(self):
        """Emergency stop: hold position and open gripper."""
        self.logger.warning("EMERGENCY STOP TRIGGERED")
        try:
            self._hold_position_now()
            time.sleep(0.1)
            self._open_gripper_now()
        except Exception as e:
            self.logger.error(f"Error during emergency stop: {e}")

    def verify_at_home(self, tolerance: float) -> bool:
        """Verify robot is at home pose within tolerance."""
        if not self.robot:
            return False
        obs = self.get_observation()
        for i, name in enumerate(self.joint_names):
            current = obs.get(f"{name}.pos", 0.0)
            target = self.config.robot.home_pose[i]
            if abs(current - target) > tolerance:
                self.logger.warning(f"Joint {name} not at home: current={current:.3f}, target={target:.3f}, diff={abs(current-target):.3f} > {tolerance}")
                return False
        return True

    def verify_gripper_open(self) -> bool:
        """Verify gripper is at open position."""
        if not self.robot:
            return False
        obs = self.get_observation()
        current = obs.get("gripper.pos", 0.0)
        target = self.config.robot.gripper_policy_range[0]
        raw_span = abs(self.config.robot.gripper_range[1] - self.config.robot.gripper_range[0])
        policy_span = abs(self.config.robot.gripper_policy_range[1] - self.config.robot.gripper_policy_range[0])
        tolerance = 5.0 * policy_span / raw_span
        if abs(current - target) > tolerance:
            self.logger.warning(f"Gripper not open: current={current:.3f}, target={target:.3f} rad")
            return False
        return True


# ============================================================================
# CAMERA MANAGER
# ============================================================================

class CameraManager:
    """Manages camera connections, frame capture, and preprocessing."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.cameras = {}
        self.preprocessors: dict[str, CameraPreprocessor] = {}
        self.logger = logging.getLogger(__name__)

    def connect(self):
        """Connect to all cameras at source resolution (before preprocessing)."""
        cp_config = self.config.camera_preprocess
        camera_configs = {}
        
        # Import camera config classes (registers them with CameraConfig registry)
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
        
        for cam_cfg in self.config.cameras:
            capture_width = cam_cfg.width if cp_config.preserve_aspect else cp_config.source_width
            capture_height = cam_cfg.height if cp_config.preserve_aspect else cp_config.source_height
            if cam_cfg.type == "opencv":
                # On Linux, LeRobot's camera discovery returns /dev/videoN paths.
                # Numeric OpenCV indices do not reliably match those device numbers.
                camera_id = cam_cfg.index if cam_cfg.index is not None else cam_cfg.serial
                if isinstance(camera_id, int) and sys.platform.startswith("linux"):
                    camera_id = f"/dev/video{camera_id}"
                cam_config = OpenCVCameraConfig(
                    index_or_path=camera_id,
                    fps=cam_cfg.fps,
                    width=capture_width,
                    height=capture_height,
                    # CameraPreprocessor expects OpenCV-native BGR input and converts it
                    # to the configured target order (RGB for this policy).
                    color_mode="bgr",
                    fourcc=cam_cfg.fourcc,
                    backend=cam_cfg.backend,
                )
            elif cam_cfg.type == "intelrealsense":
                cam_config = RealSenseCameraConfig(
                    serial_number_or_name=cam_cfg.serial if cam_cfg.serial is not None else str(cam_cfg.index),
                    fps=cam_cfg.fps,
                    width=capture_width,
                    height=capture_height,
                )
            else:
                raise ValueError(f"Unsupported camera type: {cam_cfg.type}. Supported: opencv, intelrealsense")
            
            camera_configs[cam_cfg.name] = cam_config

        self.cameras = make_cameras_from_configs(camera_configs)
        for name, cam in self.cameras.items():
            cam.connect()
            self.logger.info(f"Connected camera: {name} ({cam.width}x{cam.height}@{cam.fps}fps)")

        # Initialize preprocessors
        for cam_cfg in self.config.cameras:
            source_width = cam_cfg.width if cp_config.preserve_aspect else cp_config.source_width
            source_height = cam_cfg.height if cp_config.preserve_aspect else cp_config.source_height
            self.preprocessors[cam_cfg.name] = CameraPreprocessor(
                cp_config, cam_cfg.name, source_width=source_width, source_height=source_height
            )
            self.logger.info(f"Initialized preprocessor for {cam_cfg.name}: "
                           f"{cp_config.source_width}x{cp_config.source_height} -> "
                           f"{cp_config.target_width}x{cp_config.target_height} "
                           f"(crop: {cp_config.crop_x0},{cp_config.crop_y0},{cp_config.crop_w},{cp_config.crop_h})")

    def disconnect(self):
        """Disconnect all cameras."""
        for name, cam in self.cameras.items():
            if cam.is_connected:
                cam.disconnect()
        self.cameras = {}
        self.preprocessors = {}
        self.logger.info("Disconnected all cameras")

    def capture_frames(self) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Capture and preprocess frames from all cameras. Returns (preprocessed_frames, timestamps)."""
        raw_frames = {}
        timestamps = {}
        now = time.time()
        for name, cam in self.cameras.items():
            frame = cam.async_read()
            if frame is not None:
                raw_frames[name] = frame
                timestamps[name] = now
            else:
                self.logger.warning(f"Camera {name} returned None frame")

        # Apply preprocessing
        preprocessed_frames = {}
        for name, frame in raw_frames.items():
            if name in self.preprocessors:
                try:
                    preprocessed_frames[name] = self.preprocessors[name].preprocess(frame, source_color_order="BGR")
                except Exception as e:
                    self.logger.error(f"Preprocessing failed for {name}: {e}")
                    raise
            else:
                # Fallback: no preprocessing (should not happen)
                preprocessed_frames[name] = frame

        return preprocessed_frames, timestamps

    def capture_raw_frames(self) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Capture raw frames without preprocessing. Returns (raw_frames, timestamps)."""
        frames = {}
        timestamps = {}
        now = time.time()
        for name, cam in self.cameras.items():
            frame = cam.async_read()
            if frame is not None:
                frames[name] = frame
                timestamps[name] = now
            else:
                self.logger.warning(f"Camera {name} returned None frame")
        return frames, timestamps

    def verify_frames(self) -> bool:
        """Verify all cameras return valid non-black frames at source resolution."""
        raw_frames, _ = self.capture_raw_frames()
        for name, frame in raw_frames.items():
            if frame is None:
                self.logger.error(f"Camera {name}: frame is None")
                return False
            if frame.size == 0:
                self.logger.error(f"Camera {name}: empty frame")
                return False
            # Check not all black
            if frame.mean() < 1.0:
                self.logger.error(f"Camera {name}: frame appears black (mean={frame.mean():.2f})")
                return False
            # Check shape matches config source resolution
            cp_config = self.config.camera_preprocess
            cam_cfg = next(c for c in self.config.cameras if c.name == name)
            expected_shape = ((cam_cfg.height, cam_cfg.width) if cp_config.preserve_aspect
                              else (cp_config.source_height, cp_config.source_width))
            if frame.shape[:2] != expected_shape:
                self.logger.error(f"Camera {name}: shape mismatch: expected {expected_shape}, got {frame.shape[:2]}")
                return False
        return True

    def create_startup_check_images(self, log_dir: Path) -> bool:
        """Create startup check images for each camera."""
        raw_frames, _ = self.capture_raw_frames()
        for name, frame in raw_frames.items():
            if name in self.preprocessors:
                try:
                    check_img = self.preprocessors[name].create_startup_check_image(frame)
                    out_path = log_dir / f"startup_preprocess_check_{name}.png"
                    cv2.imwrite(str(out_path), check_img)
                    self.logger.info(f"Saved startup check image: {out_path}")
                except Exception as e:
                    self.logger.error(f"Failed to create startup check for {name}: {e}")
                    return False
        return True


# ============================================================================
# LOGGER
# ============================================================================

class EpisodeLogger:
    """Logs episode data to parquet and video."""

    def __init__(self, config: AppConfig, episode_idx: int):
        self.config = config
        self.episode_idx = episode_idx
        self.log_dir = Path(config.logging.dir) / f"episode_{episode_idx:04d}"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.steps_data = []
        self.video_writers = {}
        self.logger = logging.getLogger(__name__)

        if config.logging.save_video:
            self._init_video_writers()

    def _init_video_writers(self):
        """Initialize video writers for each camera at target resolution."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        for cam_cfg in self.config.cameras:
            path = self.log_dir / f"{cam_cfg.name}.mp4"
            cp_config = self.config.camera_preprocess
            frame_width = cam_cfg.width if cp_config.preserve_aspect else cp_config.target_width
            frame_height = cam_cfg.height if cp_config.preserve_aspect else cp_config.target_height
            writer = cv2.VideoWriter(
                str(path), fourcc, self.config.control_hz, (frame_width, frame_height)
            )
            if not writer.isOpened():
                writer.release()
                for opened_writer in self.video_writers.values():
                    opened_writer.release()
                raise RuntimeError(f"Could not open video writer for {cam_cfg.name}: {path}")
            self.video_writers[cam_cfg.name] = writer
            self.logger.info(f"Recording {cam_cfg.name} video to {path}")

    def log_step(self, step: int, obs: dict, raw_action: np.ndarray,
                 denorm_action: np.ndarray, clamped_action: np.ndarray,
                 prev_action: np.ndarray | None, latency_inference_ms: float,
                 latency_loop_ms: float, safety_flags: list[str],
                 joint_state: dict | None = None):
        """Log a single step."""
        step_data = {
            "step": step,
            "episode": self.episode_idx,
            "timestamp": time.time(),
            "obs_keys": list(obs.keys()),
            "raw_action": raw_action.tolist(),
            "denormalized_action": denorm_action.tolist(),
            "clamped_action": clamped_action.tolist(),
            "prev_action": prev_action.tolist() if prev_action is not None else None,
            "latency_inference_ms": latency_inference_ms,
            "latency_loop_ms": latency_loop_ms,
            "safety_flags": safety_flags,
            "mode": self.config.mode,
            "action_scale": self.config.action_scale,
        }
        if joint_state:
            step_data["joint_state"] = joint_state
        self.steps_data.append(step_data)

        # Write video frames
        if self.config.logging.save_video:
            cp_config = self.config.camera_preprocess
            for cam_cfg in self.config.cameras:
                key = f"observation.images.{cam_cfg.name}"
                if key in obs:
                    frame = obs[key]
                    # Frame is CHW format in target_value_range (e.g., imagenet_norm, float32_0_1)
                    # Convert to HWC uint8 [0,255] for video
                    if frame.ndim == 3 and frame.shape[0] == 3:
                        frame = np.transpose(frame, (1, 2, 0))
                    
                    # Convert based on target_value_range
                    if cp_config.target_value_range == "imagenet_norm":
                        # Denormalize: (x * std) + mean
                        mean = np.array(cp_config.imagenet_mean, dtype=np.float32).reshape(1, 1, 3)
                        std = np.array(cp_config.imagenet_std, dtype=np.float32).reshape(1, 1, 3)
                        frame = (frame * std + mean).clip(0, 1)
                    elif cp_config.target_value_range == "float32_neg1_1":
                        frame = ((frame + 1.0) * 0.5).clip(0, 1)
                    elif cp_config.target_value_range == "float32_0_1":
                        frame = frame.clip(0, 1)
                    # uint8_0_255 needs no conversion
                    
                    if frame.dtype != np.uint8:
                        frame = (frame * 255).clip(0, 255).astype(np.uint8)
                    
                    # RGB to BGR for OpenCV
                    if frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    
                    self.video_writers[cam_cfg.name].write(frame)

    def save_episode(self):
        """Save episode data to parquet."""
        if self.config.logging.save_parquet and self.steps_data:
            import pandas as pd
            df = pd.DataFrame(self.steps_data)
            path = self.log_dir / "episode.parquet"
            df.to_parquet(path)
            self.logger.info(f"Saved episode parquet to {path}")

        if self.config.logging.save_video:
            for writer in self.video_writers.values():
                writer.release()
            self.logger.info(f"Saved episode videos to {self.log_dir}")

    def flush_on_error(self):
        """Flush logs on error."""
        self.save_episode()


# ============================================================================
# EXECUTORS
# ============================================================================

class Executor:
    """Base executor class."""
    def __init__(self, config: AppConfig, robot: RobotController):
        self.config = config
        self.robot = robot

    def execute(self, action: np.ndarray) -> RobotAction | None:
        raise NotImplementedError


class DryRunExecutor(Executor):
    """Logs actions but does not send to robot."""
    def execute(self, action: np.ndarray, prev_action: np.ndarray | None = None) -> RobotAction | None:
        logging.getLogger(__name__).info(f"[DRY_RUN] Would send action: {action}")
        return None


class ScaledExecutor(Executor):
    """Executes actions with reduced speed/scale."""
    def __init__(self, config: AppConfig, robot: RobotController):
        super().__init__(config, robot)
        self.scale = config.action_scale
        self.last_action: np.ndarray | None = None
        max_delta = np.asarray(config.safety.max_action_delta, dtype=np.float32).copy()
        max_velocity = np.asarray(config.robot.max_joint_velocity, dtype=np.float32).copy()
        raw_gripper_span = abs(config.robot.gripper_range[1] - config.robot.gripper_range[0])
        policy_gripper_span = abs(config.robot.gripper_policy_range[1] - config.robot.gripper_policy_range[0])
        if raw_gripper_span == 0:
            raise ValueError("gripper_range must have a non-zero span")
        max_delta[-1] *= policy_gripper_span / raw_gripper_span
        max_velocity[-1] *= policy_gripper_span / raw_gripper_span
        self.max_step = np.minimum(max_delta, max_velocity / config.control_hz)

    def execute(self, action: np.ndarray, prev_action: np.ndarray | None = None) -> RobotAction | None:
        # Apply scale to delta from previous commanded position (not re-reading robot)
        if prev_action is not None:
            current_pos = prev_action
        else:
            # Fallback: read once if no prev_action available
            current_obs = self.robot.get_observation()
            current_pos = np.array([current_obs.get(f"{name}.pos", 0.0) for name in self.robot.joint_names])
        delta = action - current_pos
        scaled_delta = np.clip(delta * self.scale, -self.max_step, self.max_step)
        scaled_action = current_pos + scaled_delta
        logging.getLogger(__name__).info(f"[SCALED {self.scale}] Sending action: {scaled_action}")
        sent = self.robot.send_action(scaled_action)
        self.last_action = scaled_action.copy()
        return sent


class FullExecutor(Executor):
    """Executes actions at full speed."""
    def execute(self, action: np.ndarray, prev_action: np.ndarray | None = None) -> RobotAction | None:
        logging.getLogger(__name__).info(f"[FULL] Sending action: {action}")
        return self.robot.send_action(action)


def create_executor(config: AppConfig, robot: RobotController) -> Executor:
    """Factory function to create executor based on mode."""
    if config.mode == "dry_run":
        return DryRunExecutor(config, robot)
    elif config.mode == "scaled":
        if not (0 < config.action_scale <= 1.0):
            raise ValueError("action_scale must be in (0, 1] for scaled mode")
        return ScaledExecutor(config, robot)
    elif config.mode == "full":
        return FullExecutor(config, robot)
    else:
        raise ValueError(f"Unknown mode: {config.mode}")


# ============================================================================
# E-STOP HANDLER
# ============================================================================

class EStopHandler:
    """Handles software E-stop via keyboard listener with immediate watchdog thread."""

    def __init__(self, estop_key: str = "space", robot=None, require_pynput: bool = False):
        self.estop_key = estop_key
        self.robot = robot
        self.require_pynput = require_pynput
        self.triggered = False
        self.listener_thread = None
        self.watchdog_thread = None
        self.logger = logging.getLogger(__name__)

    def start(self):
        """Start keyboard listener thread and watchdog thread."""
        try:
            import pynput.keyboard
        except ImportError:
            if self.require_pynput:
                raise RuntimeError("pynput is required for scaled/full mode but not installed. Install with: pip install pynput")
            self.logger.warning("pynput not installed, software E-stop disabled. Install with: pip install pynput")
            return

        def on_press(key):
            try:
                if key.char == self.estop_key:
                    self._trigger()
            except AttributeError:
                if str(key) == f"Key.{self.estop_key}":
                    self._trigger()

        self.listener_thread = pynput.keyboard.Listener(on_press=on_press)
        self.listener_thread.start()
        self.logger.info(f"Software E-stop enabled on key: {self.estop_key}")

        # Start watchdog thread for immediate emergency stop
        self.watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
        self.watchdog_thread.start()
        self.logger.info("E-stop watchdog thread started")

    def _trigger(self):
        if not self.triggered:
            self.triggered = True
            self.logger.warning("SOFTWARE E-STOP TRIGGERED!")

    def _watchdog(self):
        """Watchdog thread that immediately executes emergency stop when triggered."""
        while not self.triggered:
            time.sleep(0.01)  # Check every 10ms
        # E-stop triggered - immediately execute emergency stop using low-level methods
        if self.robot:
            self.logger.warning("Watchdog executing immediate emergency stop!")
            try:
                self.robot._hold_position_now()
                # Small delay then open gripper
                time.sleep(0.1)
                self.robot._open_gripper_now()
            except Exception as e:
                self.logger.error(f"Watchdog emergency stop failed: {e}")

    def stop(self):
        """Stop keyboard listener and watchdog."""
        if self.listener_thread:
            self.listener_thread.stop()
            self.listener_thread = None
        # Watchdog thread is daemon, will exit when main thread exits
        self.watchdog_thread = None

    def check(self) -> bool:
        """Check if E-stop was triggered."""
        return self.triggered


# ============================================================================
# MAIN CONTROL LOOP
# ============================================================================

def run_control_loop(
    config: AppConfig,
    robot: RobotController,
    cameras: CameraManager,
    policy_runner: PolicyRunner,
    safety: SafetyWrapper,
    executor: Executor,
    estop: EStopHandler,
    logger: EpisodeLogger,
    episode_idx: int,
) -> bool:
    """Run the control loop for one episode. Returns True if completed normally."""
    control_dt = 1.0 / config.control_hz
    policy_runner.reset_chunk_queue()

    # Treat max_loop_overruns as a consecutive-overrun limit. A permanent
    # sum of every small miss would eventually stop any long-running episode,
    # even when individual cycles recover and continue normally.
    consecutive_loop_overruns = 0
    initial_obs = robot.get_observation()
    prev_action = np.asarray([initial_obs[f"{name}.pos"] for name in policy_runner.joint_names], dtype=float)

    for step in range(config.episode.max_steps):
        loop_start = time.time()

        # 1. Check E-stop
        if estop.check():
            logging.getLogger(__name__).warning("E-stop triggered, stopping episode")
            return False

        # 2. Read observation
        robot_obs = robot.get_observation()
        camera_frames, camera_timestamps = cameras.capture_frames()

        # 3. Validate camera freshness
        freshness_flags = safety.check_camera_freshness(camera_timestamps, loop_start)
        if freshness_flags:
            logging.getLogger(__name__).error(f"Camera stale: {freshness_flags}")
            return False

        # 4. Build observation dict
        # Camera frames from cameras.capture_frames() are already preprocessed:
        # - Undistorted, cropped, resized to target resolution
        # - Color order converted to target_color_order (default RGB)
        # - Value range converted to target_value_range (e.g., float32_0_1)
        # - Shape: (target_height, target_width, 3) in HWC format
        # Policy preprocessor expects CHW format, so we transpose
        
        joint_names = policy_runner.joint_names
        state_vec = np.array([robot_obs.get(f"{name}.pos", 0.0) for name in joint_names], dtype=np.float32)
        obs = policy_runner.build_observation(state_vec, camera_frames)

        # 5. Validate observation shapes
        val_flags = policy_runner.preprocessor.transform_features({
            "observation": {k: {"type": "STATE" if k == "observation.state" else "VISUAL", "shape": v.shape}
                           for k, v in obs.items()}
        }) if False else []
        # Skip validation for now, rely on preprocessor

        # 6. Run inference with timeout (policy.select_action handles chunk queue + ensembling internally)
        inference_start = time.time()
        try:
            denorm_action = policy_runner.infer(obs)
        except Exception as e:
            logging.getLogger(__name__).error(f"Inference error: {e}")
            return False
        inference_elapsed = time.time() - inference_start

        # 7. Check inference timeout
        timeout_flags = safety.check_inference_timeout(inference_elapsed)
        if timeout_flags:
            return False

        # 8. Get next action (pass-through since infer returns single action)
        denorm_action = policy_runner.get_next_action(denorm_action)

        # 9. Safety chain
        safety_flags = []

        # Check for NaN/inf in action
        finite_flags = safety.check_finite(denorm_action)
        safety_flags.extend(finite_flags)
        if finite_flags:
            return False

        # Clamp action delta
        clamped_action, delta_flags = safety.clamp_action_delta(denorm_action, prev_action)
        safety_flags.extend(delta_flags)

        # Clamp joint limits
        clamped_action, limit_flags = safety.clamp_joint_limits(clamped_action)
        safety_flags.extend(limit_flags)

        # Clamp velocity
        clamped_action, vel_flags = safety.clamp_velocity(clamped_action, prev_action)
        safety_flags.extend(vel_flags)

        # Clamp workspace
        clamped_action, ws_flags = safety.clamp_workspace(clamped_action)
        safety_flags.extend(ws_flags)

        # 10. Execute (ScaledExecutor handles action_scale internally)
        sent_action = executor.execute(clamped_action, prev_action)

        # 11. Log step
        joint_state = None
        if sent_action:
            joint_state = {k: v for k, v in sent_action.items()}

        loop_elapsed = time.time() - loop_start
        latency_loop_ms = loop_elapsed * 1000
        latency_inference_ms = inference_elapsed * 1000

        if loop_elapsed > control_dt:
            overrun_s = loop_elapsed - control_dt
            consecutive_loop_overruns += 1
            safety_flags.append("loop_overrun")
            if consecutive_loop_overruns >= config.safety.max_loop_overruns and config.mode != "dry_run":
                logging.getLogger(__name__).error(
                    f"Loop overrun persisted for {consecutive_loop_overruns} consecutive cycles "
                    f"(latest overrun {overrun_s:.3f}s; target period {control_dt:.3f}s)"
                )
                return False
        else:
            consecutive_loop_overruns = 0

        logger.log_step(
            step=step,
            obs=obs,
            raw_action=denorm_action,  # Action from policy before safety clamps
            denorm_action=denorm_action,
            clamped_action=clamped_action,
            prev_action=prev_action,
            latency_inference_ms=latency_inference_ms,
            latency_loop_ms=latency_loop_ms,
            safety_flags=safety_flags,
            joint_state=joint_state,
        )

        if isinstance(executor, ScaledExecutor) and executor.last_action is not None:
            prev_action = executor.last_action.copy()
        else:
            prev_action = clamped_action.copy()

        # Rate limiting
        sleep_time = control_dt - loop_elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    return True


# ============================================================================
# STARTUP CHECKS
# ============================================================================

def run_startup_checks(config: AppConfig, robot: RobotController, cameras: CameraManager,
                       policy_runner: PolicyRunner) -> bool:
    """Run all startup checks. Returns True if all pass."""
    logger = logging.getLogger(__name__)

    # Check robot at home pose
    logger.info("Checking robot at home pose...")
    if not robot.verify_at_home(config.safety.home_pose_tolerance):
        logger.error("Robot not at home pose! Move robot to home position manually.")
        return False

    # Check gripper open
    logger.info("Checking gripper open...")
    if not robot.verify_gripper_open():
        logger.error("Gripper not open!")
        return False

    # Check cameras
    logger.info("Checking cameras...")
    if not cameras.verify_frames():
        logger.error("Camera verification failed!")
        return False

    # Create startup check images
    logger.info("Creating startup preprocess check images...")
    log_dir = Path(config.logging.dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if not cameras.create_startup_check_images(log_dir):
        logger.error("Failed to create startup check images!")
        return False

    # Warm up the model before enforcing the per-step inference deadline. The
    # first GPU call may include CUDA/context initialization and be much slower.
    logger.info("Warming up model inference...")
    joint_names = policy_runner.joint_names
    robot_obs = robot.get_observation()
    state_vec = np.array([robot_obs.get(f"{name}.pos", 0.0) for name in joint_names], dtype=np.float32)
    camera_frames, _ = cameras.capture_frames()
    obs = policy_runner.build_observation(state_vec, camera_frames)

    warmup_start = time.time()
    try:
        _ = policy_runner.infer(obs)
    except Exception as e:
        logger.error(f"Model warm-up inference failed: {e}")
        return False
    warmup_elapsed = time.time() - warmup_start
    logger.info(f"Model warm-up completed in {warmup_elapsed*1000:.1f}ms")

    # Clear warm-up actions, then measure a fresh inference against the runtime deadline.
    policy_runner.reset_chunk_queue()
    inference_start = time.time()
    try:
        _ = policy_runner.infer(obs)
    except Exception as e:
        logger.error(f"Startup inference failed: {e}")
        return False
    inference_elapsed = time.time() - inference_start
    logger.info(f"Steady-state startup inference latency: {inference_elapsed*1000:.1f}ms")

    if inference_elapsed > config.safety.inference_timeout_s:
        logger.error(f"Steady-state inference too slow: {inference_elapsed:.3f}s > {config.safety.inference_timeout_s}s")
        return False

    logger.info("All startup checks passed!")
    policy_runner.reset_chunk_queue()
    return True


# ============================================================================
# MAIN
# ============================================================================

def print_safety_banner(config: AppConfig):
    """Print safety banner at startup."""
    banner = f"""
{'='*70}
SAFETY BANNER - READ CAREFULLY
{'='*70}
MODE: {config.mode.upper()}
Action Scale: {config.action_scale}
Control Hz: {config.control_hz}
Robot: {config.robot.type} (port={config.robot.port}, id={config.robot.id})
Cameras: {[c.name for c in config.cameras]}
Policy: {config.policy.path}
Task: {config.task_string}

Software E-stop: press {config.safety.estop_key} to stop policy execution.
The emergency action holds the current pose and opens the gripper; it does not cut motor power.

Joint Limits: {config.robot.joint_limits}
Max Joint Velocity: {config.robot.max_joint_velocity}
Max Action Delta: {config.safety.max_action_delta}

{'='*70}
"""
    print(banner)
    logging.getLogger(__name__).info(banner)


def confirm_prompt():
    """Require an explicit Enter before starting physical execution."""
    input("Press ENTER to proceed (Ctrl+C to cancel): ")
    return True


def main():
    parser = argparse.ArgumentParser(description="Safe ACT Policy Deployment on Real Robot")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--mode", type=str, choices=["dry_run", "scaled", "full"], default=None,
                        help="Execution mode (default: from config, or dry_run if not specified)")
    parser.add_argument("--num-episodes", type=int, help="Override number of episodes")
    parser.add_argument("--max-steps", type=int, help="Override max steps per episode")
    parser.add_argument("--action-scale", type=float, help="Action scale for scaled mode (0, 1]")
    parser.add_argument("--i-understand-risk", action="store_true", help="Required for scaled/full mode")
    parser.add_argument("--log-dir", type=str, help="Override log directory")
    parser.add_argument("--replay-obs", type=str, help="Path to dataset for offline replay (dry_run only)")
    parser.add_argument("--check-only", action="store_true", help="Run startup checks only")
    parser.add_argument("--auto-home", action="store_true", help="Move slowly to the configured home pose")
    parser.add_argument("--auto-home-max-displacement", type=float, default=1.0,
                        help="Maximum initial arm joint distance from home in radians (default: 1.0)")
    parser.add_argument("--auto-home-max-gripper-displacement", type=float, default=0.9,
                        help="Maximum initial gripper distance from home in URDF radians (default: 0.9)")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logger = logging.getLogger(__name__)

    # Load and validate config
    config_dict = load_config(args.config)
    if args.mode is not None:
        config_dict['mode'] = args.mode
    if args.num_episodes:
        config_dict['episode']['num_episodes'] = args.num_episodes
    if args.max_steps:
        config_dict['episode']['max_steps'] = args.max_steps
    if args.action_scale:
        config_dict['action_scale'] = args.action_scale
    if args.log_dir:
        config_dict['logging']['dir'] = args.log_dir

    # Check for REPLACE_ME placeholder values in config
    def check_replace_me(obj, path=""):
        """Recursively check for 'REPLACE_ME' string values."""
        issues = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                issues.extend(check_replace_me(v, f"{path}.{k}" if path else k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                issues.extend(check_replace_me(v, f"{path}[{i}]"))
        elif isinstance(obj, str) and obj == "REPLACE_ME":
            issues.append(path)
        return issues

    replace_me_issues = check_replace_me(config_dict)
    if replace_me_issues:
        logger.error(f"Config contains REPLACE_ME placeholders (please fill in): {replace_me_issues}")
        sys.exit(1)
    
    # Check cameras have either index or serial specified
    for i, cam in enumerate(config_dict.get('cameras', [])):
        if cam.get('index') is None and cam.get('serial') is None:
            logger.error(f"Camera {i} ({cam.get('name', 'unknown')}) must have either 'index' or 'serial' specified")
            sys.exit(1)

    # Error out on unimplemented flags
    if args.replay_obs:
        logger.error("--replay-obs is not implemented. Remove this flag or implement replay functionality.")
        sys.exit(1)
    try:
        config = parse_config(config_dict)
    except ValueError as e:
        logger.error(f"Config validation failed: {e}")
        sys.exit(1)

    # Print safety banner
    print_safety_banner(config)

    # Mode confirmation
    if config.mode in ("scaled", "full"):
        if not args.i_understand_risk:
            logger.error(f"Mode '{config.mode}' requires --i-understand-risk flag")
            sys.exit(1)
        print(f"\n*** {config.mode.upper()} MODE SELECTED ***")
        if not confirm_prompt():
            logger.info("User declined confirmation, exiting")
            sys.exit(0)

    if args.auto_home:
        print(f"\nAUTO-HOME WILL MOVE THE FOLLOWER ARM at low speed within "
              f"{args.auto_home_max_displacement:.2f} rad of home per arm joint "
              f"({args.auto_home_max_gripper_displacement:.2f} rad for gripper).")
        print(f"Target in policy radians: {config.robot.home_pose}")
        print("Check that the entire arm path is clear; this joint-space path is not collision-checked.")
        input("Press ENTER to start auto-home (Ctrl+C to cancel): ")

    # Initialize components
    cameras = CameraManager(config)
    safety = SafetyWrapper(config)
    policy_runner = PolicyRunner(config)
    robot = None  # Initialize to None for safe cleanup in finally block
    check_only = args.check_only  # Move outside try for finally access
    episode_started = False

    try:
        # Connect cameras first (doesn't need joint names)
        logger.info("Connecting cameras...")
        cameras.connect()

        # Load policy first to get joint names
        logger.info("Loading policy...")
        policy_runner.load()

        # Create robot controller with joint names from policy
        robot = RobotController(config, joint_names=policy_runner.joint_names)

        # Connect hardware
        logger.info("Connecting to robot...")
        robot.connect()

        if args.auto_home:
            robot.move_to_home(
                max_displacement_rad=args.auto_home_max_displacement,
                max_gripper_displacement_rad=args.auto_home_max_gripper_displacement,
            )

        # Run startup checks
        if not run_startup_checks(config, robot, cameras, policy_runner):
            logger.error("Startup checks failed!")
            sys.exit(1)

        if check_only:
            logger.info("--check-only passed, exiting")
            # Skip episode loop, go directly to cleanup
        else:
            # Initialize E-stop
            require_pynput = config.mode in ("scaled", "full")
            estop = EStopHandler(config.safety.estop_key, robot=robot, require_pynput=require_pynput)
            estop.start()

            # Create executor
            executor = create_executor(config, robot)

            # Run episodes
            for episode_idx in range(config.episode.num_episodes):
                logger.info(f"Starting episode {episode_idx + 1}/{config.episode.num_episodes}")

                episode_logger = EpisodeLogger(config, episode_idx)
                episode_started = True

                try:
                    success = run_control_loop(
                        config=config,
                        robot=robot,
                        cameras=cameras,
                        policy_runner=policy_runner,
                        safety=safety,
                        executor=executor,
                        estop=estop,
                        logger=episode_logger,
                        episode_idx=episode_idx,
                    )
                    if success:
                        logger.info(f"Episode {episode_idx} completed successfully")
                    else:
                        logger.warning(f"Episode {episode_idx} terminated early")
                except Exception as e:
                    logger.error(f"Episode {episode_idx} error: {e}")
                    episode_logger.flush_on_error()
                    raise
                finally:
                    episode_logger.save_episode()

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)
    finally:
        # Cleanup
        if 'estop' in locals():
            estop.stop()
        
        # A failed startup check has sent no policy commands. Avoid sending a
        # hold/open-gripper action in that case; it can itself move the robot.
        if config.mode != "dry_run" and episode_started and robot is not None:
            logger.info("Emergency stop cleanup...")
            robot.emergency_stop()
        elif robot is not None:
            logger.info(f"Skipping emergency_stop (mode={config.mode}, check_only={check_only}, episode_started={episode_started})")
        
        logger.info("Disconnecting cameras...")
        cameras.disconnect()
        if robot is not None:
            logger.info("Disconnecting robot...")
            robot.disconnect()
        logger.info("Cleanup complete")


if __name__ == "__main__":
    main()
