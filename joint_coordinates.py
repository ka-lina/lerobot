"""Reversible conversion matching the real44 dataset preparation boundary."""

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np


class JointCoordinates:
    def __init__(self, path, joint_names):
        profile = json.loads(Path(path).read_text())
        payload = {k: v for k, v in profile.items() if k != "profile_id"}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if digest != profile.get("profile_id"):
            raise ValueError("Coordinate profile digest mismatch")
        if profile.get("schema") != "so101_embodiment_v1" or profile.get("mapping_kind") != "nominal_encoder_zero_2048":
            raise ValueError("Unsupported coordinate profile")
        if profile["joint_names"] != joint_names:
            raise ValueError("Coordinate profile joint order differs from checkpoint")
        self.names = joint_names
        self.calibration = profile["follower_calibration"]
        self.scale = np.asarray(profile["scale_rad_per_unit"], dtype=float)
        self.offset = np.asarray(profile["offset_rad"], dtype=float)
        if self.scale.shape != (6,) or self.offset.shape != (6,) or not np.isfinite(np.r_[self.scale, self.offset]).all() or np.any(self.scale == 0):
            raise ValueError("Invalid coordinate profile coefficients")
        lo = np.array([self.calibration[n]["range_min"] for n in self.names])
        hi = np.array([self.calibration[n]["range_max"] for n in self.names])
        if np.any(hi <= lo):
            raise ValueError("Invalid coordinate profile calibration ranges")
        tick = 2 * np.pi / 4095
        scale = np.r_[np.full(5, np.pi / 180), (hi[5] - lo[5]) / 100 * tick]
        offset = (np.r_[(lo[:5] + hi[:5]) / 2, lo[5]] - 2048) * tick
        if self.calibration["gripper"]["drive_mode"]:
            scale[5] *= -1
            offset[5] = (hi[5] - 2048) * tick
        if not (np.allclose(scale, self.scale, atol=1e-14, rtol=0) and np.allclose(offset, self.offset, atol=1e-14, rtol=0)):
            raise ValueError("Coordinate coefficients disagree with calibration")

    def validate_calibration(self, calibration):
        actual = {k: asdict(v) if is_dataclass(v) else v for k, v in calibration.items()}
        if actual != self.calibration:
            raise ValueError("Robot calibration differs from training coordinate profile; refusing motion")

    def to_policy(self, native):
        return np.asarray(native, dtype=float) * self.scale + self.offset

    def to_driver(self, policy):
        return (np.asarray(policy, dtype=float) - self.offset) / self.scale

    def convert_dict(self, values, *, to_driver=False):
        result = dict(values)
        for i, name in enumerate(self.names):
            key = f"{name}.pos"
            if key in result:
                value = float(result[key])
                if not np.isfinite(value):
                    raise ValueError(f"Non-finite joint value: {key}")
                result[key] = (value - self.offset[i]) / self.scale[i] if to_driver else value * self.scale[i] + self.offset[i]
        return result
