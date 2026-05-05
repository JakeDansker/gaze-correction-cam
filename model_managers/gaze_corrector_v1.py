"""
Gaze Corrector V1 Module

This module provides the gaze correction model wrapper and inference logic,
with YAML-based configuration and database-backed user settings.
"""

import math
import yaml
import numpy as np
import tensorflow as tf
import cv2
from dataclasses import dataclass

from tf_models.gaze_corrector_v1 import gaze_warp_model
from utils.logger import Logger
from model_managers.user_settings_db import UserSettingsDB


################################################################################
# Configuration Classes
################################################################################


@dataclass
class GazeWarpModelConfig:
    """Hyperparameters for the gaze warp model."""

    height: int = 48
    width: int = 64
    encoded_angle_dim: int = 16


@dataclass
class GazeModelConfig:
    """Configuration for the gaze correction model."""

    model_dir: str = "./weights/warping_model/flx/12/"
    eye_input_size: tuple[int, int] = (48, 64)  # (height, width)
    ef_dim: int = 12
    channel: int = 3
    gaze_warp_model: GazeWarpModelConfig = None

    def __post_init__(self):
        if self.gaze_warp_model is None:
            self.gaze_warp_model = GazeWarpModelConfig()
        elif isinstance(self.gaze_warp_model, dict):
            self.gaze_warp_model = GazeWarpModelConfig(**self.gaze_warp_model)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "GazeModelConfig":
        """Load configuration from YAML file."""
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)

        # Convert eye_input_size from list to tuple
        if "eye_input_size" in data and isinstance(data["eye_input_size"], list):
            data["eye_input_size"] = tuple(data["eye_input_size"])

        return cls(**data)


@dataclass
class CameraUserSetting:
    """User-adjustable camera and screen geometry settings."""

    focal_length: float = 650.0
    ipd: float = 6.3  # Inter-pupillary distance in cm
    camera_offset: tuple[float, float, float] = (
        0,
        -21,
        -1,
    )  # relative to screen center
    eye_movement_strength: float = 2.2  # reading-assist multiplier

    def to_dict(self) -> dict:
        """Convert to dictionary for database storage."""
        return {
            "focal_length": self.focal_length,
            "ipd": self.ipd,
            "camera_offset": list(self.camera_offset),
            "eye_movement_strength": self.eye_movement_strength,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraUserSetting":
        """Load from dictionary."""
        if "camera_offset" in data and isinstance(data["camera_offset"], list):
            data["camera_offset"] = tuple(data["camera_offset"])
        return cls(**data)


################################################################################
# Gaze Correction Model
################################################################################


class GazeModel:
    """TensorFlow model wrapper for eye gaze correction."""

    def __init__(self, config: GazeModelConfig):
        self.cfg = config
        self.logger = Logger("GazeModel")
        self._load_models()

    def _load_models(self):
        """Load left and right eye models."""
        # Build ModelConfig for gaze_warp_model
        model_cfg = gaze_warp_model.ModelConfig(
            height=self.cfg.gaze_warp_model.height,
            width=self.cfg.gaze_warp_model.width,
            encoded_angle_dim=self.cfg.gaze_warp_model.encoded_angle_dim,
        )

        # Left eye model
        self.logger.log("Loading left eye model...")
        with tf.Graph().as_default() as g_left:
            with tf.name_scope("inputs"):
                self.le_img = tf.compat.v1.placeholder(
                    tf.float32,
                    [
                        None,
                        self.cfg.eye_input_size[0],
                        self.cfg.eye_input_size[1],
                        self.cfg.channel,
                    ],
                )
                self.le_fp = tf.compat.v1.placeholder(
                    tf.float32,
                    [
                        None,
                        self.cfg.eye_input_size[0],
                        self.cfg.eye_input_size[1],
                        self.cfg.ef_dim,
                    ],
                )
                self.le_ang = tf.compat.v1.placeholder(tf.float32, [None, 2])

            self.le_pred, _, _ = gaze_warp_model.build_inference_graph(
                self.le_img, self.le_fp, self.le_ang, False, model_cfg
            )
            self.l_sess = tf.compat.v1.Session(
                config=tf.compat.v1.ConfigProto(allow_soft_placement=True),
                graph=g_left,
            )
            self._restore_checkpoint(self.l_sess, self.cfg.model_dir + "L/")

        # Right eye model
        self.logger.log("Loading right eye model...")
        with tf.Graph().as_default() as g_right:
            with tf.name_scope("inputs"):
                self.re_img = tf.compat.v1.placeholder(
                    tf.float32,
                    [
                        None,
                        self.cfg.eye_input_size[0],
                        self.cfg.eye_input_size[1],
                        self.cfg.channel,
                    ],
                )
                self.re_fp = tf.compat.v1.placeholder(
                    tf.float32,
                    [
                        None,
                        self.cfg.eye_input_size[0],
                        self.cfg.eye_input_size[1],
                        self.cfg.ef_dim,
                    ],
                )
                self.re_ang = tf.compat.v1.placeholder(tf.float32, [None, 2])

            self.re_pred, _, _ = gaze_warp_model.build_inference_graph(
                self.re_img, self.re_fp, self.re_ang, False, model_cfg
            )
            self.r_sess = tf.compat.v1.Session(
                config=tf.compat.v1.ConfigProto(allow_soft_placement=True),
                graph=g_right,
            )
            self._restore_checkpoint(self.r_sess, self.cfg.model_dir + "R/")

        self.logger.log("Models loaded successfully")

    def _restore_checkpoint(self, sess, model_dir: str):
        """Restore model from checkpoint."""
        saver = tf.compat.v1.train.Saver(tf.compat.v1.global_variables())
        ckpt = tf.compat.v1.train.get_checkpoint_state(model_dir)
        if ckpt and ckpt.model_checkpoint_path:
            saver.restore(sess, ckpt.model_checkpoint_path)
        else:
            self.logger.log(f"Warning: No checkpoint found in {model_dir}")

    def infer_eye(
        self, eye: str, img: np.ndarray, anchor_map: np.ndarray, angle: list
    ) -> np.ndarray:
        """
        Run inference for a single eye.

        Args:
            eye: "L" or "R"
            img: Eye image normalized to [0, 1], shape (H, W, 3)
            anchor_map: Feature point map, shape (H, W, ef_dim)
            angle: [vertical, horizontal] correction angles

        Returns:
            Corrected eye image, shape (H, W, 3)
        """
        if eye == "L":
            result = self.l_sess.run(
                self.le_pred,
                feed_dict={
                    self.le_img: np.expand_dims(img, axis=0),
                    self.le_fp: np.expand_dims(anchor_map, axis=0),
                    self.le_ang: np.expand_dims(angle, axis=0),
                },
            )
        else:
            result = self.r_sess.run(
                self.re_pred,
                feed_dict={
                    self.re_img: np.expand_dims(img, axis=0),
                    self.re_fp: np.expand_dims(anchor_map, axis=0),
                    self.re_ang: np.expand_dims(angle, axis=0),
                },
            )
        return result.reshape(self.cfg.eye_input_size[0], self.cfg.eye_input_size[1], 3)

    def close(self):
        """Close TensorFlow sessions."""
        self.l_sess.close()
        self.r_sess.close()


################################################################################
# Gaze Corrector
################################################################################


class GazeCorrector:
    """
    High-level gaze correction interface with database-backed user settings.

    Takes FaceData from a FacePredictor and applies gaze correction.
    video_size is passed from outside via apply_correction.
    """

    def __init__(
        self,
        config_path: str = "./model_managers/gaze_corrector_v1_01.yaml",
        db_path: str = "./user_settings.db",
        setting_name: str = "camera_default",
        eye_movement_strength_min: float = 0.0,
        eye_movement_strength_max: float = 3.0,
        eye_movement_strength_override: float | None = None,
        eye_movement_vertical_gain: float = 30.0,
        eye_movement_horizontal_gain: float = 22.0,
        eye_movement_vertical_max_delta: float = 20.0,
        eye_movement_horizontal_max_delta: float = 16.0,
        eye_movement_smoothing: float = 0.50,
        eye_movement_downward_only: bool = False,
        eye_movement_confidence_floor: float = 0.0,
        eye_movement_delta_rate_limit: float | None = None,
    ):
        """
        Initialize gaze corrector.

        Args:
            config_path: Path to YAML configuration file
            db_path: Path to SQLite database
            setting_name: Name of camera setting to load from database
            eye_movement_strength_min: Minimum reading-assist strength multiplier
            eye_movement_strength_max: Maximum reading-assist strength multiplier
            eye_movement_strength_override: Optional startup strength override
            eye_movement_vertical_gain: Vertical gain for pupil-based correction
            eye_movement_horizontal_gain: Horizontal gain for pupil-based correction
            eye_movement_vertical_max_delta: Max vertical angle delta from pupil motion
            eye_movement_horizontal_max_delta: Max horizontal angle delta from pupil motion
            eye_movement_smoothing: Temporal smoothing for pupil-based correction
            eye_movement_downward_only: If True, only apply extra correction for downward gaze
            eye_movement_confidence_floor: Minimum confidence before applying pupil boost
            eye_movement_delta_rate_limit: Optional max change in delta angle per frame
        """
        self.logger = Logger("GazeCorrector")

        # Load model configuration from YAML
        self.model_cfg = GazeModelConfig.from_yaml(config_path)
        self.logger.log(f"Loaded model config from: {config_path}")

        # Initialize database
        self.db = UserSettingsDB(db_path)
        self.setting_name = setting_name

        # Load camera settings from database or use defaults
        self.camera_settings = self._load_camera_settings()

        # Initialize model
        self.model = GazeModel(self.model_cfg)

        # Pixel border to cut when replacing eyes (reduces edge artifacts)
        self.pixel_cut = (3, 4)

        # Last estimated eye position (for visualization)
        self.last_eye_position: list[float] = [0, 0, -60]

        # Extra eye-movement compensation (pupil shift inside eye crops).
        # This boosts correction when reading/downward eye movement is present.
        self.eye_movement_enabled = True
        self.eye_movement_strength_min = float(eye_movement_strength_min)
        self.eye_movement_strength_max = float(eye_movement_strength_max)
        if self.eye_movement_strength_max <= self.eye_movement_strength_min:
            self.logger.log(
                "Invalid read-assist range requested; falling back to 0.0-3.0"
            )
            self.eye_movement_strength_min = 0.0
            self.eye_movement_strength_max = 3.0

        startup_strength = (
            self.camera_settings.eye_movement_strength
            if eye_movement_strength_override is None
            else eye_movement_strength_override
        )
        self.eye_movement_strength = float(
            np.clip(
                startup_strength,
                self.eye_movement_strength_min,
                self.eye_movement_strength_max,
            )
        )
        self.eye_movement_vertical_gain = float(max(0.0, eye_movement_vertical_gain))
        self.eye_movement_horizontal_gain = float(
            max(0.0, eye_movement_horizontal_gain)
        )
        self.eye_movement_max_delta = (
            float(max(1.0, eye_movement_vertical_max_delta)),
            float(max(1.0, eye_movement_horizontal_max_delta)),
        )  # (vertical, horizontal) deg
        self.eye_movement_smoothing = float(np.clip(eye_movement_smoothing, 0.0, 0.95))
        self.eye_movement_downward_only = bool(eye_movement_downward_only)
        self.eye_movement_confidence_floor = float(
            np.clip(eye_movement_confidence_floor, 0.0, 1.0)
        )
        self.eye_movement_delta_rate_limit = (
            None
            if eye_movement_delta_rate_limit is None
            or eye_movement_delta_rate_limit <= 0
            else float(eye_movement_delta_rate_limit)
        )
        self._smoothed_eye_delta = np.zeros(2, dtype=np.float32)

        # Keep persisted value aligned with startup clip/override.
        self.camera_settings.eye_movement_strength = self.eye_movement_strength
        self.save_camera_settings()

    def _load_camera_settings(self) -> CameraUserSetting:
        """Load camera settings from database or return defaults."""
        saved = self.db.get_setting(self.setting_name)
        if saved:
            self.logger.log(
                f"Loaded camera settings from database: {self.setting_name}"
            )
            return CameraUserSetting.from_dict(saved)
        else:
            self.logger.log("Using default camera settings")
            settings = CameraUserSetting()
            # Save defaults to database
            self.db.save_setting(self.setting_name, settings.to_dict())
            return settings

    def save_camera_settings(self):
        """Save current camera settings to database."""
        self.db.save_setting(self.setting_name, self.camera_settings.to_dict())
        self.logger.log(f"Saved camera settings to database: {self.setting_name}")

    ############################################################################
    # Camera Offset Adjustment API
    ############################################################################

    def get_camera_offset(self) -> tuple[float, float, float]:
        """Get current camera offset (x, y, z) in cm."""
        return self.camera_settings.camera_offset

    def set_camera_offset(self, x: float, y: float, z: float) -> None:
        """
        Set camera offset relative to screen center.

        Args:
            x: Horizontal offset in cm (positive = right)
            y: Vertical offset in cm (positive = down)
            z: Depth offset in cm (negative = behind screen)
        """
        self.camera_settings.camera_offset = (x, y, z)
        self.save_camera_settings()
        self.logger.log(f"Camera offset set to: ({x:.1f}, {y:.1f}, {z:.1f})")

    def adjust_camera_offset(
        self, dx: float = 0, dy: float = 0, dz: float = 0
    ) -> tuple[float, float, float]:
        """
        Adjust camera offset by delta values.

        Args:
            dx: Change in X (horizontal)
            dy: Change in Y (vertical)
            dz: Change in Z (depth)

        Returns:
            New camera offset tuple
        """
        x, y, z = self.camera_settings.camera_offset
        self.camera_settings.camera_offset = (x + dx, y + dy, z + dz)
        self.save_camera_settings()
        return self.camera_settings.camera_offset

    def get_last_eye_position(self) -> list[float]:
        """Get the last estimated eye position [x, y, z] in cm."""
        return self.last_eye_position

    def get_eye_movement_strength(self) -> float:
        """Get current pupil-based correction strength multiplier."""
        return self.eye_movement_strength

    def get_eye_movement_strength_range(self) -> tuple[float, float]:
        """Get valid [min, max] range for pupil-based correction strength."""
        return (self.eye_movement_strength_min, self.eye_movement_strength_max)

    def set_eye_movement_strength(self, strength: float) -> float:
        """Set pupil-based correction strength multiplier."""
        self.eye_movement_strength = float(
            np.clip(
                strength,
                self.eye_movement_strength_min,
                self.eye_movement_strength_max,
            )
        )
        self.camera_settings.eye_movement_strength = self.eye_movement_strength
        self.save_camera_settings()
        return self.eye_movement_strength

    def adjust_eye_movement_strength(self, delta: float) -> float:
        """Adjust pupil-based correction strength multiplier."""
        return self.set_eye_movement_strength(self.eye_movement_strength + delta)

    ############################################################################
    # Focal Length Adjustment API
    ############################################################################

    def get_focal_length(self) -> float:
        """Get current focal length in pixels."""
        return self.camera_settings.focal_length

    def set_focal_length(self, focal_length: float) -> None:
        """
        Set focal length.

        Args:
            focal_length: Focal length in pixels (typically 500-1000)
        """
        self.camera_settings.focal_length = focal_length
        self.save_camera_settings()
        self.logger.log(f"Focal length set to: {focal_length:.1f}")

    def adjust_focal_length(self, delta: float) -> float:
        """
        Adjust focal length by delta value.

        Args:
            delta: Change in focal length (pixels)

        Returns:
            New focal length
        """
        self.camera_settings.focal_length += delta
        self.save_camera_settings()
        return self.camera_settings.focal_length

    ############################################################################
    # IPD Adjustment API
    ############################################################################

    def get_ipd(self) -> float:
        """Get inter-pupillary distance in cm."""
        return self.camera_settings.ipd

    def set_ipd(self, ipd: float) -> None:
        """
        Set inter-pupillary distance.

        Args:
            ipd: IPD in cm (typically 5.5-7.0)
        """
        self.camera_settings.ipd = ipd
        self.save_camera_settings()
        self.logger.log(f"IPD set to: {ipd:.1f} cm")

    ############################################################################
    # Gaze Estimation and Correction
    ############################################################################

    def estimate_gaze_angle(
        self,
        le_center: tuple[float, float],
        re_center: tuple[float, float],
        video_size: tuple[int, int],
    ) -> tuple[list[int], list[float]]:
        """
        Estimate gaze redirection angles based on eye positions.

        Args:
            le_center: Left eye center (x, y) in pixels
            re_center: Right eye center (x, y) in pixels
            video_size: (width, height) of video frame

        Returns:
            (alpha [vertical, horizontal], eye_position [x, y, z])
        """
        settings = self.camera_settings

        # Estimate eye depth from inter-pupillary distance
        ipd_pixels = np.sqrt(
            (le_center[0] - re_center[0]) ** 2 + (le_center[1] - re_center[1]) ** 2
        )
        eye_z = -(settings.focal_length * settings.ipd) / ipd_pixels

        # Estimate eye position in 3D (camera coordinates, cm)
        eye_x = (
            -abs(eye_z)
            * (le_center[0] + re_center[0] - video_size[0])
            / (2 * settings.focal_length)
            + settings.camera_offset[0]
        )
        eye_y = (
            abs(eye_z)
            * (le_center[1] + re_center[1] - video_size[1])
            / (2 * settings.focal_length)
            + settings.camera_offset[1]
        )

        eye_position = [eye_x, eye_y, eye_z]

        # Store for visualization
        self.last_eye_position = eye_position

        # Target gaze point (looking at camera)
        target = (0, 0, 0)

        # Calculate angles
        a_v = math.degrees(math.atan((target[1] - eye_y) / (target[2] - eye_z)))
        a_h = math.degrees(math.atan((target[0] - eye_x) / (target[2] - eye_z)))

        # Add camera offset angles
        a_v += math.degrees(
            math.atan(
                (eye_y - settings.camera_offset[1])
                / (settings.camera_offset[2] - eye_z)
            )
        )
        a_h += math.degrees(
            math.atan(
                (eye_x - settings.camera_offset[0])
                / (settings.camera_offset[2] - eye_z)
            )
        )

        return [int(a_v), int(a_h)], eye_position

    def correct_eye(self, eye_data, eye_side: str, angle: list[int]) -> np.ndarray:
        """
        Apply gaze correction to a single eye.

        Args:
            eye_data: Eye extraction data (EyeData from face_predictor)
            eye_side: "L" or "R"
            angle: [vertical, horizontal] correction angles

        Returns:
            Corrected eye image resized to original size
        """
        result = self.model.infer_eye(
            eye_side, eye_data.image, eye_data.anchor_map, angle
        )
        # Resize back to original size
        return cv2.resize(
            result, (eye_data.original_size[1], eye_data.original_size[0])
        )

    def _estimate_pupil_offset(self, eye_data) -> tuple[float, float, float]:
        """
        Estimate pupil offset from eye crop.

        Returns:
            (x_offset, y_offset, confidence), where offsets are normalized to [-1, 1]
            with positive y meaning pupil is lower in the eye image.
        """
        img = eye_data.image
        if img is None or img.size == 0:
            return (0.0, 0.0, 0.0)

        if img.dtype != np.uint8:
            img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        else:
            img_u8 = img

        gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if h < 6 or w < 6:
            return (0.0, 0.0, 0.0)

        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Keep the central eye region; this suppresses eyebrow/skin interference.
        yy, xx = np.mgrid[0:h, 0:w]
        cx_ref = (w - 1) * 0.5
        cy_ref = (h - 1) * 0.5
        nx = (xx - cx_ref) / max(1.0, w * 0.5)
        ny = (yy - cy_ref) / max(1.0, h * 0.5)
        central_mask = (nx * nx + (ny / 0.85) * (ny / 0.85)) <= 1.0

        # Pupil/iris tends to be among darkest pixels in eye crop.
        min_gray = float(np.min(gray))
        median_gray = float(np.median(gray))
        pct8 = float(np.percentile(gray, 8))
        dyn_thresh = min_gray + 0.35 * (median_gray - min_gray)
        dark_threshold = min(pct8, dyn_thresh)
        dark_mask = (gray <= dark_threshold) & central_mask
        count = int(np.count_nonzero(dark_mask))
        min_count = max(18, int(h * w * 0.015))
        if count < min_count:
            return (0.0, 0.0, 0.0)

        ys, xs = np.where(dark_mask)
        weights = (255.0 - gray[ys, xs]).astype(np.float32)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-6:
            return (0.0, 0.0, 0.0)

        px = float(np.sum(xs * weights) / weight_sum)
        py = float(np.sum(ys * weights) / weight_sum)

        x_off = (px - cx_ref) / max(1.0, w * 0.5)
        y_off = (py - cy_ref) / max(1.0, h * 0.5)
        x_off = float(np.clip(x_off, -1.0, 1.0))
        y_off = float(np.clip(y_off, -1.0, 1.0))

        confidence = min(1.0, count / max(1.0, h * w * 0.09))
        return (x_off, y_off, float(confidence))

    def _estimate_eye_movement_delta_angle(self, le, re) -> list[float]:
        """
        Estimate additional correction angle from pupil motion.

        Returns:
            [delta_vertical_deg, delta_horizontal_deg]
        """
        if not self.eye_movement_enabled:
            return [0.0, 0.0]

        lx, ly, lc = self._estimate_pupil_offset(le)
        rx, ry, rc = self._estimate_pupil_offset(re)
        conf_sum = lc + rc
        if conf_sum <= 1e-3:
            # Decay toward zero when eyes are not confidently tracked.
            self._smoothed_eye_delta *= self.eye_movement_smoothing
            return [
                float(self._smoothed_eye_delta[0]),
                float(self._smoothed_eye_delta[1]),
            ]

        avg_x = (lx * lc + rx * rc) / conf_sum
        avg_y = (ly * lc + ry * rc) / conf_sum

        # Ignore tiny pupil jitter/bias around center to avoid constant micro-correction.
        if abs(avg_x) < 0.06:
            avg_x = 0.0
        if abs(avg_y) < 0.08:
            avg_y = 0.0

        # Reading mode mostly needs downward-gaze compensation.
        if self.eye_movement_downward_only and avg_y < 0.0:
            avg_y = 0.0

        # Positive y means pupil lower (reading/downward gaze) -> need stronger upward correction.
        raw_v = -avg_y * self.eye_movement_vertical_gain * self.eye_movement_strength
        raw_h = -avg_x * self.eye_movement_horizontal_gain * self.eye_movement_strength

        raw_v = float(
            np.clip(
                raw_v, -self.eye_movement_max_delta[0], self.eye_movement_max_delta[0]
            )
        )
        raw_h = float(
            np.clip(
                raw_h, -self.eye_movement_max_delta[1], self.eye_movement_max_delta[1]
            )
        )

        # Confidence scaling plus temporal smoothing reduces jitter.
        confidence = min(1.0, conf_sum * 0.80)
        if confidence < self.eye_movement_confidence_floor:
            raw = np.zeros(2, dtype=np.float32)
        else:
            raw = np.array([raw_v * confidence, raw_h * confidence], dtype=np.float32)

        # Optional per-frame rate limit to avoid high-frequency jitter/warping artifacts.
        if self.eye_movement_delta_rate_limit is not None:
            step = self.eye_movement_delta_rate_limit
            raw = self._smoothed_eye_delta + np.clip(
                raw - self._smoothed_eye_delta, -step, step
            )

        keep = self.eye_movement_smoothing
        self._smoothed_eye_delta = keep * self._smoothed_eye_delta + (1.0 - keep) * raw

        return [float(self._smoothed_eye_delta[0]), float(self._smoothed_eye_delta[1])]

    def apply_correction(
        self, frame: np.ndarray, face_data, video_size: tuple[int, int]
    ) -> np.ndarray:
        """
        Apply gaze correction to a frame using extracted face data.

        Args:
            frame: BGR video frame to modify
            face_data: Extracted face/eye data from FacePredictor (FaceData)
            video_size: (width, height) of video frame

        Returns:
            Frame with corrected gaze
        """
        if face_data.left_eye is None or face_data.right_eye is None:
            return frame

        le = face_data.left_eye
        re = face_data.right_eye

        # Estimate gaze angle (video_size passed from outside)
        alpha, _ = self.estimate_gaze_angle(le.center, re.center, video_size)

        # Add aggressive correction from intra-eye pupil movement.
        delta = self._estimate_eye_movement_delta_angle(le, re)
        alpha = [
            int(np.clip(alpha[0] + delta[0], -35, 35)),
            int(np.clip(alpha[1] + delta[1], -30, 30)),
        ]

        # Correct both eyes
        le_corrected = self.correct_eye(le, "L", alpha)
        re_corrected = self.correct_eye(re, "R", alpha)

        # Replace eye regions in frame (with border cropping)
        pc = self.pixel_cut
        frame[
            le.top_left[0] + pc[0] : le.top_left[0] + le.original_size[0] - pc[0],
            le.top_left[1] + pc[1] : le.top_left[1] + le.original_size[1] - pc[1],
        ] = (
            le_corrected[pc[0] : -pc[0], pc[1] : -pc[1]] * 255
        )

        frame[
            re.top_left[0] + pc[0] : re.top_left[0] + re.original_size[0] - pc[0],
            re.top_left[1] + pc[1] : re.top_left[1] + re.original_size[1] - pc[1],
        ] = (
            re_corrected[pc[0] : -pc[0], pc[1] : -pc[1]] * 255
        )

        return frame

    def close(self):
        """Release model resources."""
        self.model.close()
