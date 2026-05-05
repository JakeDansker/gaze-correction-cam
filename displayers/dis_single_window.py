"""
Single Window Gaze Corrector

A simplified gaze correction application that:
- Uses a single window (no socket communication)
- Allows real-time toggle of gaze correction with 'g' key
- Supports injectable face predictor backends
- Decoupled architecture: FacePredictor -> GazeCorrector
- Calibration mode for camera offset adjustment
"""

import cv2
from dataclasses import dataclass
from typing import Optional

from utils.logger import Logger
from displayers.face_predictor import (
    FacePredictor,
    EyeExtractionConfig,
    create_face_predictor,
)
from model_managers.gaze_corrector_v1 import GazeCorrector


################################################################################
# Configuration
################################################################################


@dataclass
class DisplayConfig:
    """Configuration for the display application."""

    video_size: tuple[int, int] = (640, 480)
    face_detect_size: tuple[int, int] = (320, 240)
    window_name: str = "Gaze Correction"
    show_status_overlay: bool = True
    target_fps: Optional[float] = None

    @property
    def x_ratio(self) -> float:
        return self.video_size[0] / self.face_detect_size[0]

    @property
    def y_ratio(self) -> float:
        return self.video_size[1] / self.face_detect_size[1]


@dataclass
class CalibrationConfig:
    """Configuration for calibration mode."""

    step_xy: float = 0.5  # cm per key press for X/Y
    step_z: float = 0.5  # cm per key press for Z
    step_focal: float = 10.0  # pixels per key press for focal length


################################################################################
# Single Window Gaze Corrector
################################################################################


class SingleWindowGazeCorrector:
    """
    Single-window gaze correction application with real-time toggle.

    This class orchestrates:
    - FacePredictor: Detects faces and extracts eye data
    - GazeCorrector: Applies gaze correction model

    Controls:
        - 'g': Toggle gaze correction on/off
        - 'h': Toggle status overlay on/off
        - 'c': Toggle calibration mode
        - 'q': Quit

    Calibration Mode Controls:
        - Arrow keys: Adjust X/Y offset
        - '+'/'-': Adjust Z offset
        - '['/']': Adjust focal length
        - '1'/'2': Decrease/Increase reading assist strength
        - 'r': Reset to default
    """

    # Arrow key codes (platform-dependent)
    # KEY_UP = 82
    # KEY_DOWN = 84
    # KEY_LEFT = 81
    # KEY_RIGHT = 83
    KEY_UP = 0
    KEY_DOWN = 1
    KEY_LEFT = 2
    KEY_RIGHT = 3

    def __init__(
        self,
        face_predictor: Optional[FacePredictor] = None,
        gaze_corrector: Optional[GazeCorrector] = None,
        display_config: Optional[DisplayConfig] = None,
        calibration_config: Optional[CalibrationConfig] = None,
        camera_id: int = 0,
        config_path: str = "./model_managers/gaze_corrector_v1_01.yaml",
    ):
        self.logger = Logger(self.__class__.__name__)
        self.display_cfg = display_config or DisplayConfig()
        self.calib_cfg = calibration_config or CalibrationConfig()

        # Initialize face predictor (injectable)
        self.face_predictor = face_predictor or create_face_predictor("dlib")
        self.logger.log(f"Using face predictor: {self.face_predictor.get_name()}")

        # Initialize gaze corrector (injectable)
        self.gaze_corrector = gaze_corrector or GazeCorrector(config_path=config_path)

        # Eye extraction config (matches model requirements)
        self.eye_config = EyeExtractionConfig()

        # State
        self.gaze_correction_enabled = True
        self.calibration_mode = False
        self.camera_id = camera_id

        # Store default values for reset
        self.default_camera_offset = self.gaze_corrector.get_camera_offset()
        self.default_focal_length = self.gaze_corrector.get_focal_length()
        self.default_eye_movement_strength = (
            self.gaze_corrector.get_eye_movement_strength()
        )

        # Adaptive detection size for smoother profiles:
        # if low-res detection misses faces, we retry full-res for that frame and
        # boost the primary detect size to a more reliable level.
        self.active_face_detect_size = self.display_cfg.face_detect_size

    def draw_status(self, frame) -> None:
        """Draw status overlay on frame."""
        if not self.display_cfg.show_status_overlay:
            return

        status = "GAZE ON" if self.gaze_correction_enabled else "GAZE OFF"
        color = (0, 255, 0) if self.gaze_correction_enabled else (0, 0, 255)

        cv2.rectangle(frame, (10, 10), (150, 60), (0, 0, 0), -1)
        cv2.putText(
            frame,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"[{self.face_predictor.get_name()}]",
            (20, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    def draw_calibration_overlay(self, frame) -> None:
        """Draw calibration mode overlay with camera offset visualization."""
        h, w = frame.shape[:2]

        # Semi-transparent overlay background
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 260, 10), (w - 10, 270), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame,
            "CALIBRATION MODE",
            (w - 250, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Current camera offset
        offset = self.gaze_corrector.get_camera_offset()
        cv2.putText(
            frame,
            f"Camera Offset:",
            (w - 250, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"  X: {offset[0]:+.1f} cm",
            (w - 250, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (100, 200, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"  Y: {offset[1]:+.1f} cm",
            (w - 250, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (100, 255, 100),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"  Z: {offset[2]:+.1f} cm",
            (w - 250, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 150, 100),
            1,
            cv2.LINE_AA,
        )

        # Eye position (estimated)
        eye_pos = self.gaze_corrector.get_last_eye_position()
        cv2.putText(
            frame,
            f"Eye Position:",
            (w - 250, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"  X: {eye_pos[0]:+.1f} cm",
            (w - 250, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"  Y: {eye_pos[1]:+.1f} cm",
            (w - 250, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 255, 150),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"  Z: {eye_pos[2]:+.1f} cm",
            (w - 250, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 200, 150),
            1,
            cv2.LINE_AA,
        )

        # Focal length
        focal = self.gaze_corrector.get_focal_length()
        cv2.putText(
            frame,
            f"Focal Length: {focal:.0f} px",
            (w - 250, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 200, 255),
            1,
            cv2.LINE_AA,
        )

        # Reading assist strength (pupil-based compensation multiplier)
        read_strength = self.gaze_corrector.get_eye_movement_strength()
        read_min, read_max = self.gaze_corrector.get_eye_movement_strength_range()
        cv2.putText(
            frame,
            f"Read Assist: {read_strength:.2f}x [{read_min:.1f}-{read_max:.1f}]",
            (w - 250, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 230, 120),
            1,
            cv2.LINE_AA,
        )

        # Controls hint
        cv2.putText(
            frame,
            "[Arrows:XY] [+/-:Z] [[/]:F] [1/2:Read] [R:Reset]",
            (w - 250, 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # Draw camera position diagram (bottom left)
        self._draw_camera_diagram(frame, offset, eye_pos)

    def _draw_camera_diagram(self, frame, camera_offset: tuple, eye_pos: list) -> None:
        """Draw a simple diagram showing camera and eye positions."""
        h, w = frame.shape[:2]

        # Diagram area
        diagram_x, diagram_y = 10, h - 160
        diagram_w, diagram_h = 150, 150

        # Background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (diagram_x, diagram_y),
            (diagram_x + diagram_w, diagram_y + diagram_h),
            (30, 30, 30),
            -1,
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame,
            "Top View (X-Z)",
            (diagram_x + 10, diagram_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        # Center point (screen center, Z=0)
        center_x = diagram_x + diagram_w // 2
        center_y = diagram_y + diagram_h - 30

        # Scale: 1cm = 2 pixels
        scale = 2

        # Draw screen line
        cv2.line(
            frame,
            (diagram_x + 10, center_y),
            (diagram_x + diagram_w - 10, center_y),
            (100, 100, 100),
            2,
        )
        cv2.putText(
            frame,
            "Screen",
            (diagram_x + 50, center_y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (100, 100, 100),
            1,
            cv2.LINE_AA,
        )

        # Draw camera position (offset from screen center)
        cam_px = center_x + int(camera_offset[0] * scale)
        cam_py = center_y + int(camera_offset[2] * scale)  # Z goes up in diagram
        cv2.circle(frame, (cam_px, cam_py), 6, (0, 255, 255), -1)
        cv2.putText(
            frame,
            "Cam",
            (cam_px - 12, cam_py - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Draw eye position (estimated)
        eye_px = center_x + int(eye_pos[0] * scale)
        eye_py = center_y + int(eye_pos[2] * scale)
        cv2.circle(frame, (eye_px, eye_py), 5, (255, 100, 100), -1)
        cv2.putText(
            frame,
            "Eye",
            (eye_px - 10, eye_py - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (255, 100, 100),
            1,
            cv2.LINE_AA,
        )

        # Draw gaze line from eye to camera
        cv2.line(frame, (eye_px, eye_py), (cam_px, cam_py), (100, 255, 100), 1)

    def handle_calibration_key(self, key: int) -> bool:
        """
        Handle calibration mode key presses.

        Args:
            key: Key code

        Returns:
            True if key was handled
        """
        step_xy = self.calib_cfg.step_xy
        step_z = self.calib_cfg.step_z

        if key == self.KEY_LEFT:
            self.gaze_corrector.adjust_camera_offset(dx=-step_xy)
            return True
        elif key == self.KEY_RIGHT:
            self.gaze_corrector.adjust_camera_offset(dx=step_xy)
            return True
        elif key == self.KEY_UP:
            self.gaze_corrector.adjust_camera_offset(dy=-step_xy)
            return True
        elif key == self.KEY_DOWN:
            self.gaze_corrector.adjust_camera_offset(dy=step_xy)
            return True
        elif key == ord("+") or key == ord("="):
            self.gaze_corrector.adjust_camera_offset(dz=step_z)
            return True
        elif key == ord("-") or key == ord("_"):
            self.gaze_corrector.adjust_camera_offset(dz=-step_z)
            return True
        elif key == ord("["):
            self.gaze_corrector.adjust_focal_length(-self.calib_cfg.step_focal)
            return True
        elif key == ord("]"):
            self.gaze_corrector.adjust_focal_length(self.calib_cfg.step_focal)
            return True
        elif key == ord("1"):
            value = self.gaze_corrector.adjust_eye_movement_strength(-0.1)
            self.logger.log(f"Reading assist strength: {value:.2f}x")
            return True
        elif key == ord("2"):
            value = self.gaze_corrector.adjust_eye_movement_strength(0.1)
            self.logger.log(f"Reading assist strength: {value:.2f}x")
            return True
        elif key == ord("r"):
            x, y, z = self.default_camera_offset
            self.gaze_corrector.set_camera_offset(x, y, z)
            self.gaze_corrector.set_focal_length(self.default_focal_length)
            self.gaze_corrector.set_eye_movement_strength(
                self.default_eye_movement_strength
            )
            self.logger.log("Camera, focal length, and reading assist reset to default")
            return True

        return False

    def process_frame(self, frame):
        """
        Process a single frame with gaze correction.

        Args:
            frame: BGR video frame

        Returns:
            Processed frame with gaze correction applied
        """
        display_frame = frame.copy()

        # Get eye data for all detected faces using current primary detect size.
        face_data_list = self.face_predictor.list_eye_data(
            frame,
            self.eye_config,
            detect_size=self.active_face_detect_size,
        )

        # Fallback path: if primary detect size misses, retry at full frame.
        # This keeps smooth configs reliable when faces are small in frame.
        full_detect_size = (frame.shape[1], frame.shape[0])
        if not face_data_list and self.active_face_detect_size != full_detect_size:
            face_data_list = self.face_predictor.list_eye_data(
                frame,
                self.eye_config,
                detect_size=full_detect_size,
            )

            # If full-res fallback succeeds, boost primary detect size so future
            # frames are more likely to correct without always falling back.
            if face_data_list:
                boosted_detect_size = (
                    max(
                        self.display_cfg.face_detect_size[0], int(frame.shape[1] * 0.35)
                    ),
                    max(
                        self.display_cfg.face_detect_size[1], int(frame.shape[0] * 0.35)
                    ),
                )
                if boosted_detect_size != self.active_face_detect_size:
                    self.active_face_detect_size = boosted_detect_size
                    self.logger.log(
                        f"Auto-tuned face detect size to {self.active_face_detect_size} for stable correction"
                    )

        # Process first detected face
        for face_data in face_data_list:
            try:
                # Apply gaze correction (pass video_size)
                display_frame = self.gaze_corrector.apply_correction(
                    display_frame, face_data, self.display_cfg.video_size
                )
            except Exception as e:
                self.logger.log(f"Error: {e}")
            break  # Only process first face

        return display_frame

    def run(self):
        """Main application loop."""
        self.logger.log(f"Starting camera {self.camera_id}...")
        cap = cv2.VideoCapture(self.camera_id)

        # Request lower latency where backend supports it.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.display_cfg.video_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.display_cfg.video_size[1])
        if self.display_cfg.target_fps is not None:
            cap.set(cv2.CAP_PROP_FPS, self.display_cfg.target_fps)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        self.logger.log(f"Camera stream: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS")

        cv2.namedWindow(self.display_cfg.window_name)
        self.logger.log(
            "Press 'g' for gaze, 'h' for status, 'c' for calibration, 'q' to quit "
            "(in calibration: 1/2 adjusts reading assist)"
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                self.logger.log("Failed to read frame")
                break

            if self.gaze_correction_enabled:
                display_frame = self.process_frame(frame)
            else:
                display_frame = frame.copy()

            self.draw_status(display_frame)

            # Draw calibration overlay if enabled
            if self.calibration_mode:
                self.draw_calibration_overlay(display_frame)

            cv2.imshow(self.display_cfg.window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("g"):
                self.gaze_correction_enabled = not self.gaze_correction_enabled
                self.logger.log(
                    f"Gaze correction: {'enabled' if self.gaze_correction_enabled else 'disabled'}"
                )
            elif key == ord("h"):
                self.display_cfg.show_status_overlay = (
                    not self.display_cfg.show_status_overlay
                )
                self.logger.log(
                    f"Status overlay: {'shown' if self.display_cfg.show_status_overlay else 'hidden'}"
                )
            elif key == ord("c"):
                self.calibration_mode = not self.calibration_mode
                self.logger.log(
                    f"Calibration mode: {'enabled' if self.calibration_mode else 'disabled'}"
                )
            elif self.calibration_mode:
                self.handle_calibration_key(key)

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.gaze_corrector.close()
        self.logger.log("Shutdown complete")
