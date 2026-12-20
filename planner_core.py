"""Joint-space planning in a corridor defined by measured teaching poses."""

from dataclasses import dataclass
import hashlib
import json

import cv2
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
POSES = ["home", "pick_approach", "pick", "transfer", "place_approach", "place",
         "gripper_open", "gripper_closed"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def vector(value, name="joint vector"):
    value = np.asarray(value, dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain six finite joint positions")
    return value


@dataclass
class Plan:
    actions: np.ndarray
    stages: list[str]
    fps: int
    velocity: np.ndarray

    def as_dict(self):
        return {"joint_names": JOINTS, "units": ["rad"] * 6,
                "representation": "absolute_joint_position_target", "fps": self.fps,
                "duration_s": len(self.actions) / self.fps, "max_velocity": self.velocity.tolist(),
                "actions": self.actions.tolist(), "stages": self.stages}


def validate_poses(document, profile_id, limits):
    if document.get("profile_id") != profile_id or document.get("joint_names") != JOINTS:
        raise ValueError("Teaching poses use a different coordinate profile or joint order")
    poses = document.get("poses", {})
    missing = set(POSES) - set(poses)
    if missing:
        raise ValueError(f"Teach missing poses first: {', '.join(sorted(missing))}")
    result = {k: vector(poses[k], k) for k in POSES}
    for name, q in result.items():
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError(f"Taught pose {name} is outside calibrated joint limits")
    if abs(result["gripper_open"][-1] - result["gripper_closed"][-1]) < 0.05:
        raise ValueError("Teach distinct open and closed gripper positions")
    return result


def make_plan(poses, start, limits, velocity, acceleration, fps, *, reverse=False,
              min_segment_s=0.5, grip_hold_s=1.0, settle_s=0.5, place_wrist_offset_deg=0.0):
    """Minimum-jerk segments stop at every anchor; no extrapolation or IK."""
    current = vector(start).copy()
    velocity = vector(velocity, "velocity")
    acceleration = vector(acceleration, "acceleration")
    if not isinstance(fps, int) or fps <= 0 or np.any(velocity <= 0) or np.any(acceleration <= 0):
        raise ValueError("Positive integer FPS, velocities and accelerations required")
    if not np.isfinite([min_segment_s, grip_hold_s, settle_s]).all() or min(min_segment_s, grip_hold_s, settle_s) <= 0:
        raise ValueError("Segment and hold durations must be finite and positive")
    if limits.shape != (6, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Invalid calibrated joint limits")
    if np.any(current < limits[:, 0]) or np.any(current > limits[:, 1]):
        raise ValueError("Starting position is outside calibrated joint limits")
    if not np.isfinite(place_wrist_offset_deg) or abs(place_wrist_offset_deg) > 10:
        raise ValueError("place_wrist_offset_deg must be finite and within [-10, 10] degrees")
    wrist_offset = np.deg2rad(place_wrist_offset_deg)
    wrist_index = JOINTS.index("wrist_flex")
    a, b = ("place", "pick") if reverse else ("pick", "place")
    opened, closed = poses["gripper_open"][-1], poses["gripper_closed"][-1]
    schedule = [("open", "home", opened, grip_hold_s),
                ("approach_pick", a + "_approach", opened, settle_s),
                ("descend_pick", a, opened, settle_s),
                ("grasp", a, closed, grip_hold_s),
                ("lift", a + "_approach", closed, settle_s),
                ("transfer", "transfer", closed, settle_s),
                ("approach_place", b + "_approach", closed, settle_s),
                ("descend_place", b, closed, settle_s),
                ("release", b, opened, grip_hold_s)]
    if not reverse and wrist_offset != 0:
        schedule.append(("tilt_wrist_after_release", b, opened, settle_s))
    schedule.extend([("retreat", b + "_approach", opened, settle_s),
                     ("home", "home", opened, settle_s)])
    actions, stages = [current.copy()], ["start"]
    for stage, name, grip, hold in schedule:
        target = vector(poses[name], name).copy()
        target[-1] = grip
        if not reverse and stage in ("tilt_wrist_after_release", "retreat"):
            target[wrist_index] += wrist_offset
        if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
            raise ValueError(f"Planned target {stage} is outside calibrated joint limits")
        distance = np.abs(target - current)
        # Exact maxima of the first/second derivatives of 10*t^3-15*t^4+6*t^5.
        duration = max(min_segment_s, np.max(1.875 * distance / velocity),
                       np.max(np.sqrt((10 * np.sqrt(3) / 3) * distance / acceleration)))
        if stage == "tilt_wrist_after_release":
            duration = max(duration, 1.0)
        count = max(2, int(np.ceil(duration * fps)))
        t = np.arange(1, count + 1) / count
        blend = 10 * t**3 - 15 * t**4 + 6 * t**5
        segment = current + blend[:, None] * (target - current)
        actions.extend(segment)
        stages.extend([stage] * count)
        hold_count = max(1, int(np.ceil(hold * fps)))
        actions.extend([target.copy() for _ in range(hold_count)])
        stages.extend([stage + "_hold"] * hold_count)
        current = target
    result = np.asarray(actions)
    if np.any(np.abs(np.diff(result, axis=0)) * fps > velocity + 1e-8):
        raise ValueError("Planner exceeded velocity limits")
    if np.any(np.abs(np.diff(result, n=2, axis=0)) * fps**2 > acceleration + 1e-8):
        raise ValueError("Planner exceeded acceleration limits")
    return Plan(result, stages, fps, velocity.copy())


def roi_detection(rgb, roi, hsv, min_fraction):
    """Return blue-pixel fraction and centroid in a manually registered image ROI."""
    if roi is None or len(roi) != 4:
        raise ValueError("Set source/target ROIs first: collect_planner.py regions")
    x, y, w, h = [int(v) for v in roi]
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
        raise ValueError("Object ROI lies outside the front-camera image")
    image = cv2.cvtColor(rgb[y:y+h, x:x+w], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(image, np.asarray(hsv[0], np.uint8), np.asarray(hsv[1], np.uint8))
    rows, cols = np.nonzero(mask)
    fraction = len(rows) / (w*h)
    center = [float(cols.mean()+x), float(rows.mean()+y)] if len(rows) else None
    return {"fraction": fraction, "center": center, "present": fraction >= min_fraction}


def verify_layout(rgb, vision, *, reverse=False, expected_centroid=None):
    source, target = ("target_roi", "source_roi") if reverse else ("source_roi", "target_roi")
    found = {key: roi_detection(rgb, vision[key], vision["blue_hsv"], vision["min_blue_fraction"])
             for key in (source, target)}
    if not found[source]["present"] or found[target]["fraction"] > vision["max_empty_fraction"]:
        raise ValueError(f"Expected cube in {source} and empty {target}; detected {found}")
    center = np.asarray(found[source]["center"])
    expected = expected_centroid if expected_centroid is not None else vision[source.replace("_roi", "_center")]
    expected = np.asarray(expected, dtype=float)
    if expected.shape != (2,) or not np.isfinite(expected).all():
        raise ValueError("Set expected source/target centers with the regions command")
    shift = float(np.linalg.norm(center - expected))
    tolerance_key = "target_max_centroid_shift_px" if reverse else "max_centroid_shift_px"
    tolerance = float(vision.get(tolerance_key, vision["max_centroid_shift_px"]))
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Positive finite centroid tolerance required")
    if shift > tolerance:
        raise ValueError(
            f"Cube is displaced from the taught grasp location in {source}: "
            f"detected={center.round(2).tolist()}, reference={expected.round(2).tolist()}, "
            f"shift={shift:.2f}px > {tolerance:.2f}px. "
            "Check saved vision_failure image; reposition the cube or register its reference with regions."
        )
    return found
