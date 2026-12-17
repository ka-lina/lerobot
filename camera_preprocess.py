#!/usr/bin/env python
"""
Camera Preprocessing Module for LeRobot Policy Deployment

By default this module transforms raw camera frames (1280x720) to the policy
resolution (480x360) using crop-then-resize. SmolVLA can instead set
``preserve_aspect: true`` to pass each camera's native-size RGB frame through;
SmolVLA then performs its own aspect-preserving resize and padding.

Pipeline order (CRITICAL - must match training):
1. Read raw frame at native resolution
2. Undistortion (if enabled) - applied to FULL frame before crop
3. Crop to 4:3 aspect ratio (960x720 from 1280x720, centered)
4. Resize to target resolution (480x360)
5. Color order conversion
6. Value range / dtype conversion

The crop-then-resize strategy is used because 1280x720 (16:9) and 480x360 (4:3)
have different aspect ratios. Naive resize would distort the image.

For 1280x720 -> 480x360 with crop-then-resize:
- Crop: x0=160, y0=0, w=960, h=720 (full height, centered width)
- Resize: 960x720 -> 480x360 (scale factor 0.5 in both axes)
- No geometric distortion, but loses 25% horizontal FOV (160px each side)

IMPORTANT: Undistortion is applied BEFORE the crop. The crop rectangle is in
undistorted image coordinates. This matches the training pipeline order.

Config keys (all required):
- source_width, source_height: native camera resolution
- target_width, target_height: policy input resolution
- aspect_strategy: must be "crop_then_resize"
- crop_x0, crop_y0, crop_w, crop_h: crop rectangle in source (or undistorted) coordinates
- undistort: "none" | "opencv"
- calibration_path: required if undistort == "opencv"
- resize_interpolation: e.g., "INTER_AREA"
- target_color_order: "RGB" | "BGR"
- target_value_range: "uint8_0_255" | "float32_0_1" | "float32_neg1_1" | "imagenet_norm"
- imagenet_mean, imagenet_std: for imagenet_norm
"""

import cv2
import json
import logging
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)


@dataclass
class CameraPreprocessConfig:
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    aspect_strategy: Literal["crop_then_resize"]
    crop_x0: int
    crop_y0: int
    crop_w: int
    crop_h: int
    undistort: Literal["none", "opencv"]
    calibration_path: str | None
    resize_interpolation: str
    target_color_order: Literal["RGB", "BGR"]
    target_value_range: Literal["uint8_0_255", "float32_0_1", "float32_neg1_1", "imagenet_norm"]
    imagenet_mean: list[float]
    imagenet_std: list[float]
    preserve_aspect: bool = False

    def __post_init__(self):
        # Validate aspect strategy
        if self.aspect_strategy != "crop_then_resize":
            raise ValueError(f"aspect_strategy must be 'crop_then_resize', got {self.aspect_strategy}")

        if self.preserve_aspect:
            if self.undistort != "none":
                raise ValueError("preserve_aspect mode currently requires undistort='none'")
            if self.target_color_order not in ("RGB", "BGR"):
                raise ValueError(f"target_color_order must be 'RGB' or 'BGR', got {self.target_color_order}")
            if self.target_value_range not in ("uint8_0_255", "float32_0_1"):
                raise ValueError("preserve_aspect mode requires uint8_0_255 or float32_0_1")
            return

        # Validate crop bounds
        if not (0 <= self.crop_x0 < self.source_width):
            raise ValueError(f"crop_x0={self.crop_x0} out of bounds [0, {self.source_width})")
        if not (0 <= self.crop_y0 < self.source_height):
            raise ValueError(f"crop_y0={self.crop_y0} out of bounds [0, {self.source_height})")
        if not (self.crop_x0 + self.crop_w <= self.source_width):
            raise ValueError(f"crop_x0 + crop_w = {self.crop_x0 + self.crop_w} exceeds source_width={self.source_width}")
        if not (self.crop_y0 + self.crop_h <= self.source_height):
            raise ValueError(f"crop_y0 + crop_h = {self.crop_y0 + self.crop_h} exceeds source_height={self.source_height}")

        # Validate crop aspect matches target aspect (within 1%)
        crop_aspect = self.crop_w / self.crop_h
        target_aspect = self.target_width / self.target_height
        aspect_diff = abs(crop_aspect - target_aspect) / target_aspect
        if aspect_diff > 0.01:
            raise ValueError(
                f"Crop aspect {crop_aspect:.4f} != target aspect {target_aspect:.4f} (diff={aspect_diff*100:.1f}% > 1%). "
                f"For {self.crop_h}px height, crop_w should be {int(self.crop_h * target_aspect)} for 4:3."
            )

        # Validate undistort
        if self.undistort not in ("none", "opencv"):
            raise ValueError(f"undistort must be 'none' or 'opencv', got {self.undistort}")
        if self.undistort == "opencv" and not self.calibration_path:
            raise ValueError("calibration_path required when undistort == 'opencv'")
        if self.undistort == "opencv" and not Path(self.calibration_path).exists():
            raise FileNotFoundError(f"Calibration file not found: {self.calibration_path}")

        # Validate color order
        if self.target_color_order not in ("RGB", "BGR"):
            raise ValueError(f"target_color_order must be 'RGB' or 'BGR', got {self.target_color_order}")

        # Validate value range
        if self.target_value_range not in ("uint8_0_255", "float32_0_1", "float32_neg1_1", "imagenet_norm"):
            raise ValueError(f"target_value_range must be one of: uint8_0_255, float32_0_1, float32_neg1_1, imagenet_norm")

        # Warn about canonical crop
        canonical_x0 = (self.source_width - int(self.source_height * 4 / 3)) // 2
        canonical_w = int(self.source_height * 4 / 3)
        canonical_h = self.source_height
        if (self.crop_x0 != canonical_x0 or self.crop_y0 != 0 or
            self.crop_w != canonical_w or self.crop_h != canonical_h):
            logger.warning(
                f"Crop differs from canonical centered 4:3 crop. "
                f"Config: x0={self.crop_x0}, y0={self.crop_y0}, w={self.crop_w}, h={self.crop_h}. "
                f"Canonical for {self.source_width}x{self.source_height}: x0={canonical_x0}, y0=0, w={canonical_w}, h={canonical_h}. "
                f"Ensure this matches training crop!"
            )

        # Log scale factors
        scale_x = self.crop_w / self.target_width
        scale_y = self.crop_h / self.target_height
        logger.info(f"Camera preprocess: crop ({self.crop_x0}, {self.crop_y0}, {self.crop_w}, {self.crop_h}), "
                    f"resize scale x={scale_x:.2f}, y={scale_y:.2f}")


def load_calibration(calibration_path: str, source_width: int, source_height: int) -> dict:
    """Load camera calibration and rescale intrinsics to source resolution."""
    with open(calibration_path, 'r') as f:
        cal = json.load(f)

    # Extract calibration resolution
    cal_size = cal.get("size_wh", [source_width, source_height])
    cal_w, cal_h = cal_size[0], cal_size[1]

    # Camera matrix K
    K = np.array(cal["K"], dtype=np.float64)
    D = np.array(cal["distortion"], dtype=np.float64)

    # Rescale K from calibration resolution to source resolution if needed
    if (cal_w, cal_h) != (source_width, source_height):
        sx = source_width / cal_w
        sy = source_height / cal_h
        K[0, 0] *= sx  # fx
        K[1, 1] *= sy  # fy
        K[0, 2] *= sx  # cx
        K[1, 2] *= sy  # cy
        logger.info(f"Rescaled K from calibration {cal_w}x{cal_h} to source {source_width}x{source_height} "
                    f"(sx={sx:.3f}, sy={sy:.3f})")

    # newCameraMatrix if present
    newK = None
    if "newCameraMatrix" in cal:
        newK = np.array(cal["newCameraMatrix"], dtype=np.float64)
        if (cal_w, cal_h) != (source_width, source_height):
            newK[0, 0] *= sx
            newK[1, 1] *= sy
            newK[0, 2] *= sx
            newK[1, 2] *= sy

    return {
        "K": K,
        "D": D,
        "newK": newK,
        "calibration_size": (cal_w, cal_h),
    }


def undistort_frame(frame: np.ndarray, K: np.ndarray, D: np.ndarray, newK: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Apply OpenCV undistortion. Returns (undistorted_frame, effective_K)."""
    if newK is not None:
        effective_K = newK
        undistorted = cv2.undistort(frame, K, D, None, newK)
    else:
        effective_K = K
        undistorted = cv2.undistort(frame, K, D, None, K)
    return undistorted, effective_K


def crop_frame(frame: np.ndarray, crop_x0: int, crop_y0: int, crop_w: int, crop_h: int) -> np.ndarray:
    """Crop frame to specified rectangle."""
    return frame[crop_y0:crop_y0 + crop_h, crop_x0:crop_x0 + crop_w]


def resize_frame(frame: np.ndarray, target_w: int, target_h: int, interpolation: str) -> np.ndarray:
    """Resize frame to target resolution."""
    interp_map = {
        "INTER_NEAREST": cv2.INTER_NEAREST,
        "INTER_LINEAR": cv2.INTER_LINEAR,
        "INTER_CUBIC": cv2.INTER_CUBIC,
        "INTER_AREA": cv2.INTER_AREA,
        "INTER_LANCZOS4": cv2.INTER_LANCZOS4,
    }
    interp = interp_map.get(interpolation, cv2.INTER_AREA)
    return cv2.resize(frame, (target_w, target_h), interpolation=interp)


def convert_color_order(frame: np.ndarray, target_order: Literal["RGB", "BGR"], source_order: Literal["RGB", "BGR"] = "BGR") -> np.ndarray:
    """Convert frame color order. Default source is BGR (OpenCV default)."""
    if source_order == target_order:
        return frame
    if source_order == "BGR" and target_order == "RGB":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if source_order == "RGB" and target_order == "BGR":
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    raise ValueError(f"Unsupported color conversion: {source_order} -> {target_order}")


def convert_value_range(frame: np.ndarray, target_range: str, mean: list[float] | None = None, std: list[float] | None = None) -> np.ndarray:
    """Convert frame value range and dtype."""
    if target_range == "uint8_0_255":
        return frame.astype(np.uint8)

    # Convert to float32 [0, 1] first
    if frame.dtype == np.uint8:
        frame = frame.astype(np.float32) / 255.0

    if target_range == "float32_0_1":
        return frame.astype(np.float32)

    if target_range == "float32_neg1_1":
        return ((frame * 2.0) - 1.0).astype(np.float32)

    if target_range == "imagenet_norm":
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]
        mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        return ((frame - mean) / std).astype(np.float32)

    raise ValueError(f"Unknown target_value_range: {target_range}")


def rescale_intrinsics_crop_resize(
    K: np.ndarray,
    D: np.ndarray,
    newK: np.ndarray | None,
    crop_x0: int,
    crop_y0: int,
    crop_w: int,
    crop_h: int,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transform intrinsics through the same geometric chain as the image:
      1. (Undistortion assumed applied upstream; D_out = zeros)
      2. Crop: translate principal point by (-crop_x0, -crop_y0)
      3. Resize: scale fx, fy, cx, cy by (target_w / crop_w, target_h / crop_h)

    Returns (K_out, D_out) with D_out = zeros_like(D).
    """
    K_base = newK if newK is not None else K
    sx = target_w / crop_w
    sy = target_h / crop_h

    K_out = np.array([
        [K_base[0, 0] * sx, 0.0,               (K_base[0, 2] - crop_x0) * sx],
        [0.0,               K_base[1, 1] * sy, (K_base[1, 2] - crop_y0) * sy],
        [0.0,               0.0,               1.0],
    ], dtype=np.float64)

    D_out = np.zeros_like(D)
    return K_out, D_out


class CameraPreprocessor:
    """Preprocesses camera frames for policy input."""

    def __init__(self, config: CameraPreprocessConfig, camera_name: str,
                 source_width: int | None = None, source_height: int | None = None):
        self.config = config
        self.camera_name = camera_name
        self.source_width = source_width or config.source_width
        self.source_height = source_height or config.source_height
        self.logger = logging.getLogger(__name__)

        # Load calibration if undistort enabled
        self.calibration = None
        self.effective_K = None
        if config.undistort == "opencv":
            self.calibration = load_calibration(config.calibration_path, self.source_width, self.source_height)
            self.logger.info(f"[{camera_name}] Loaded calibration from {config.calibration_path}")
            self.logger.info(f"[{camera_name}] K = {self.calibration['K']}")
            self.logger.info(f"[{camera_name}] D = {self.calibration['D']}")
            if self.calibration['newK'] is not None:
                self.logger.info(f"[{camera_name}] newK = {self.calibration['newK']}")

        # Rescale intrinsics through crop+resize for logging
        if self.calibration:
            K_out, D_out = rescale_intrinsics_crop_resize(
                self.calibration['K'], self.calibration['D'], self.calibration['newK'],
                config.crop_x0, config.crop_y0, config.crop_w, config.crop_h,
                config.target_width, config.target_height,
            )
            self.effective_K = K_out
            self.logger.info(f"[{camera_name}] Effective K after crop+resize:")
            self.logger.info(f"  fx={K_out[0,0]:.2f}, fy={K_out[1,1]:.2f}, cx={K_out[0,2]:.2f}, cy={K_out[1,2]:.2f}")
            # Check principal point is near center
            if abs(K_out[0, 2] - config.target_width / 2) > 5 or abs(K_out[1, 2] - config.target_height / 2) > 5:
                self.logger.warning(
                    f"[{camera_name}] Principal point ({K_out[0,2]:.1f}, {K_out[1,2]:.1f}) "
                    f"not centered in {config.target_width}x{config.target_height}. Check crop/calibration!"
                )

    def preprocess(self, frame: np.ndarray, source_color_order: Literal["RGB", "BGR"] = "BGR") -> np.ndarray:
        """
        Apply full preprocessing pipeline to a raw frame.

        Args:
            frame: Raw frame at source resolution (H, W, 3)
            source_color_order: Color order of input frame (default BGR for OpenCV)

        Returns:
            Preprocessed frame at target resolution with target color order and value range
        """
        # 1. Validate raw shape
        expected_shape = (self.source_height, self.source_width, 3)
        if frame.shape != expected_shape:
            raise ValueError(
                f"[{self.camera_name}] Raw frame shape {frame.shape} != expected {expected_shape}. "
                f"Camera driver may be resizing silently."
            )

        # SmolVLA's own resize_with_pad preserves the source aspect ratio.
        # Do not crop or resize camera frames in this mode.
        if self.config.preserve_aspect:
            frame = convert_color_order(frame, self.config.target_color_order, source_color_order)
            frame = convert_value_range(
                frame, self.config.target_value_range,
                self.config.imagenet_mean, self.config.imagenet_std
            )
            return frame

        # 2. Undistortion (on full frame, before crop)
        if self.config.undistort == "opencv":
            frame, self.effective_K = undistort_frame(
                frame, self.calibration['K'], self.calibration['D'], self.calibration['newK']
            )

        # 3. Crop
        frame = crop_frame(frame, self.config.crop_x0, self.config.crop_y0,
                           self.config.crop_w, self.config.crop_h)

        # 4. Resize
        frame = resize_frame(frame, self.config.target_width, self.config.target_height,
                             self.config.resize_interpolation)

        # 5. Color order
        frame = convert_color_order(frame, self.config.target_color_order, source_color_order)

        # 6. Value range / dtype
        frame = convert_value_range(
            frame, self.config.target_value_range,
            self.config.imagenet_mean, self.config.imagenet_std
        )

        # 7. Validate output
        expected_out_shape = (self.config.target_height, self.config.target_width, 3)
        if frame.shape != expected_out_shape:
            raise ValueError(f"[{self.camera_name}] Output shape {frame.shape} != expected {expected_out_shape}")

        if self.config.target_value_range == "uint8_0_255":
            if frame.dtype != np.uint8:
                raise ValueError(f"Expected uint8, got {frame.dtype}")
            if frame.min() < 0 or frame.max() > 255:
                raise ValueError(f"Values out of range [0, 255]: min={frame.min()}, max={frame.max()}")
        elif self.config.target_value_range == "float32_0_1":
            if frame.dtype != np.float32:
                raise ValueError(f"Expected float32, got {frame.dtype}")
            if frame.min() < -1e-5 or frame.max() > 1 + 1e-5:
                raise ValueError(f"Values out of range [0, 1]: min={frame.min():.3f}, max={frame.max():.3f}")
        elif self.config.target_value_range == "float32_neg1_1":
            if frame.dtype != np.float32:
                raise ValueError(f"Expected float32, got {frame.dtype}")
            if frame.min() < -1 - 1e-5 or frame.max() > 1 + 1e-5:
                raise ValueError(f"Values out of range [-1, 1]: min={frame.min():.3f}, max={frame.max():.3f}")
        elif self.config.target_value_range == "imagenet_norm":
            if frame.dtype != np.float32:
                raise ValueError(f"Expected float32, got {frame.dtype}")

        return frame

    def create_startup_check_image(self, raw_frame: np.ndarray) -> np.ndarray:
        """Create side-by-side visualization: raw | crop | preprocessed."""
        if self.config.preserve_aspect:
            processed = self.preprocess(raw_frame)
            if processed.dtype == np.float32:
                processed = (processed.clip(0, 1) * 255).astype(np.uint8)
            if self.config.target_color_order == "RGB":
                processed = cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)
            return np.concatenate([raw_frame, processed], axis=1)

        # Undistort if needed
        if self.config.undistort == "opencv":
            undistorted, _ = undistort_frame(
                raw_frame, self.calibration['K'], self.calibration['D'], self.calibration['newK']
            )
        else:
            undistorted = raw_frame.copy()

        # Crop
        cropped = crop_frame(undistorted, self.config.crop_x0, self.config.crop_y0,
                             self.config.crop_w, self.config.crop_h)

        # Draw crop rectangle on raw frame
        raw_with_rect = raw_frame.copy()
        cv2.rectangle(
            raw_with_rect,
            (self.config.crop_x0, self.config.crop_y0),
            (self.config.crop_x0 + self.config.crop_w, self.config.crop_y0 + self.config.crop_h),
            (0, 0, 255), 2
        )

        # Resize all to same height for side-by-side
        h = raw_frame.shape[0]
        # raw_with_rect is already at h
        cropped_resized = cv2.resize(cropped, (int(cropped.shape[1] * h / cropped.shape[0]), h))
        # Convert the policy input back to displayable BGR without changing its colors.
        preprocessed = self.preprocess(raw_frame)
        if self.config.target_value_range == "imagenet_norm":
            mean = np.asarray(self.config.imagenet_mean, dtype=np.float32).reshape(1, 1, 3)
            std = np.asarray(self.config.imagenet_std, dtype=np.float32).reshape(1, 1, 3)
            vis_preprocessed = ((preprocessed * std + mean).clip(0, 1) * 255).astype(np.uint8)
        elif self.config.target_value_range == "float32_neg1_1":
            vis_preprocessed = (((preprocessed + 1.0) * 127.5).clip(0, 255)).astype(np.uint8)
        elif self.config.target_value_range == "float32_0_1":
            vis_preprocessed = (preprocessed.clip(0, 1) * 255).astype(np.uint8)
        else:  # uint8_0_255
            vis_preprocessed = preprocessed.astype(np.uint8, copy=True)
        if self.config.target_color_order == "RGB":
            vis_preprocessed = cv2.cvtColor(vis_preprocessed, cv2.COLOR_RGB2BGR)
        vis_preprocessed = cv2.resize(vis_preprocessed, (int(vis_preprocessed.shape[1] * h / vis_preprocessed.shape[0]), h))

        # Concatenate horizontally
        combined = np.hstack([raw_with_rect, cropped_resized, vis_preprocessed])

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(combined, "RAW (1280x720)", (10, 30), font, 1, (255, 255, 255), 2)
        cv2.putText(combined, f"CROP ({self.config.crop_w}x{self.config.crop_h})", (raw_frame.shape[1] + 10, 30), font, 1, (255, 255, 255), 2)
        cv2.putText(combined, f"PREPROCESSED ({self.config.target_width}x{self.config.target_height})",
                    (raw_frame.shape[1] + cropped_resized.shape[1] + 10, 30), font, 1, (255, 255, 255), 2)

        return combined


def parse_config(config_dict: dict) -> CameraPreprocessConfig:
    """Parse camera_preprocess section from config dict."""
    cp = config_dict.get('camera_preprocess')
    if not cp:
        raise ValueError("Missing required 'camera_preprocess' section in config")

    # Check for REPLACE_ME
    for key, val in cp.items():
        if val == "REPLACE_ME":
            raise ValueError(f"camera_preprocess.{key} is REPLACE_ME - must be set explicitly")

    return CameraPreprocessConfig(**cp)
