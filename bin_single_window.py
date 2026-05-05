#!/usr/bin/env python3
"""
Single Window Gaze Correction Application

A simplified gaze correction implementation using a single window.

Usage:
    python bin_single_window.py                      # Use dlib backend
    python bin_single_window.py --backend mediapipe  # Use mediapipe backend
    python bin_single_window.py --camera 1           # Use camera device 1

Controls:
    - 'g': Toggle gaze correction on/off
    - 'h': Toggle status overlay on/off
    - 'c': Toggle calibration mode
    - 'q': Quit
"""

import cv2
from displayers.dis_single_window import SingleWindowGazeCorrector, DisplayConfig
from displayers.face_predictor import create_face_predictor
from model_managers.gaze_corrector_v1 import GazeCorrector


def detect_camera_resolution(
    camera_id: int,
    requested_size: tuple[int, int] | None = None,
    requested_fps: float | None = None,
) -> tuple[tuple[int, int], float]:
    """
    Detect the actual resolution of the specified camera.

    Args:
        camera_id: Camera device ID
        requested_size: Optional (width, height) to request from camera
        requested_fps: Optional FPS to request from camera

    Returns:
        ((width, height), fps) tuple
    """
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"Warning: Could not open camera {camera_id}, using default resolution")
        return (640, 480), 0.0

    if requested_size is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_size[1])

    if requested_fps is not None:
        cap.set(cv2.CAP_PROP_FPS, requested_fps)

    # Get the actual resolution
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()

    print(f"Detected camera stream: {width}x{height} @ {fps:.1f} FPS")
    return (width, height), fps


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Single Window Gaze Correction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Controls:
  'g' - Toggle gaze correction on/off
  'h' - Toggle status overlay on/off
  'c' - Toggle calibration mode
  'q' - Quit the application

Calibration Mode Extras:
  '1'/'2' - Decrease/Increase reading assist strength

Examples:
  %(prog)s                         # Use default dlib backend
  %(prog)s --backend mediapipe     # Use MediaPipe for face detection
  %(prog)s --camera 1              # Use camera device 1
        """,
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="dlib",
        choices=["dlib", "mediapipe"],
        help="Face detection backend (default: dlib)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID (default: 0)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./model_managers/gaze_corrector_v1_01.yaml",
        help="Path to gaze corrector config file (default: ./model_managers/gaze_corrector_v1_01.yaml)",
    )
    parser.add_argument(
        "--settings-name",
        type=str,
        default="camera_default",
        help="DB profile name for saved calibration/tuning values",
    )
    parser.add_argument(
        "--hide-status",
        action="store_true",
        help="Hide top-left status overlay (GAZE ON/OFF)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Requested capture width (must be used with --height)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Requested capture height (must be used with --width)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Requested camera FPS (e.g. 30 or 60)",
    )
    parser.add_argument(
        "--detect-scale",
        type=float,
        default=0.5,
        help="Face detection scale relative to video size (0.1-1.0, lower is faster)",
    )
    parser.add_argument(
        "--read-assist",
        type=float,
        default=None,
        help="Optional startup reading-assist strength override",
    )
    parser.add_argument(
        "--read-assist-min",
        type=float,
        default=0.0,
        help="Minimum allowed reading-assist strength",
    )
    parser.add_argument(
        "--read-assist-max",
        type=float,
        default=3.0,
        help="Maximum allowed reading-assist strength",
    )
    parser.add_argument(
        "--read-vertical-gain",
        type=float,
        default=30.0,
        help="Vertical gain for pupil-based reading correction",
    )
    parser.add_argument(
        "--read-horizontal-gain",
        type=float,
        default=22.0,
        help="Horizontal gain for pupil-based reading correction",
    )
    parser.add_argument(
        "--read-vertical-max-delta",
        type=float,
        default=20.0,
        help="Max vertical pupil-based angle delta (degrees)",
    )
    parser.add_argument(
        "--read-horizontal-max-delta",
        type=float,
        default=16.0,
        help="Max horizontal pupil-based angle delta (degrees)",
    )
    parser.add_argument(
        "--read-smoothing",
        type=float,
        default=0.50,
        help="Temporal smoothing for pupil-based correction (0-0.95)",
    )
    parser.add_argument(
        "--read-downward-only",
        action="store_true",
        help="Apply extra pupil-based correction only for downward gaze",
    )
    parser.add_argument(
        "--read-confidence-floor",
        type=float,
        default=0.0,
        help="Minimum confidence (0-1) required before applying pupil boost",
    )
    parser.add_argument(
        "--read-rate-limit",
        type=float,
        default=None,
        help="Optional max delta-angle change per frame (degrees); <=0 disables",
    )
    args = parser.parse_args()

    if (args.width is None) != (args.height is None):
        parser.error("--width and --height must be provided together")
    if not (0.1 <= args.detect_scale <= 1.0):
        parser.error("--detect-scale must be between 0.1 and 1.0")
    if args.read_assist_max <= args.read_assist_min:
        parser.error("--read-assist-max must be greater than --read-assist-min")
    if not (0.0 <= args.read_smoothing <= 0.95):
        parser.error("--read-smoothing must be between 0.0 and 0.95")
    if not (0.0 <= args.read_confidence_floor <= 1.0):
        parser.error("--read-confidence-floor must be between 0.0 and 1.0")

    requested_size = None
    if args.width is not None and args.height is not None:
        requested_size = (args.width, args.height)

    # Detect camera stream characteristics
    video_size, detected_fps = detect_camera_resolution(
        args.camera, requested_size=requested_size, requested_fps=args.fps
    )

    # Very low detect scales can make dlib/mediapipe miss faces entirely at 720p.
    # Keep a practical floor so "smooth" stays smooth without disabling correction.
    min_reliable_detect_scale = 0.25
    effective_detect_scale = max(args.detect_scale, min_reliable_detect_scale)
    if effective_detect_scale != args.detect_scale:
        print(
            f"Requested detect scale {args.detect_scale:.2f} is too low for stable tracking; "
            f"using {effective_detect_scale:.2f} instead."
        )

    # Calculate face detection size from effective scale
    face_detect_size = (
        max(1, int(video_size[0] * effective_detect_scale)),
        max(1, int(video_size[1] * effective_detect_scale)),
    )

    # Create display config with detected resolution
    display_config = DisplayConfig(
        video_size=video_size,
        face_detect_size=face_detect_size,
        show_status_overlay=not args.hide_status,
        target_fps=args.fps,
    )

    print(
        f"Video size: {video_size}, Face detection size: {face_detect_size}, "
        f"Camera FPS: {detected_fps:.1f}, Detect Scale: {effective_detect_scale:.2f}"
    )

    # Create face predictor based on selected backend
    predictor = create_face_predictor(args.backend)

    # Create gaze corrector with configurable read-assist behavior.
    gaze_corrector = GazeCorrector(
        config_path=args.config,
        setting_name=args.settings_name,
        eye_movement_strength_min=args.read_assist_min,
        eye_movement_strength_max=args.read_assist_max,
        eye_movement_strength_override=args.read_assist,
        eye_movement_vertical_gain=args.read_vertical_gain,
        eye_movement_horizontal_gain=args.read_horizontal_gain,
        eye_movement_vertical_max_delta=args.read_vertical_max_delta,
        eye_movement_horizontal_max_delta=args.read_horizontal_max_delta,
        eye_movement_smoothing=args.read_smoothing,
        eye_movement_downward_only=args.read_downward_only,
        eye_movement_confidence_floor=args.read_confidence_floor,
        eye_movement_delta_rate_limit=args.read_rate_limit,
    )

    # Create and run the corrector
    corrector = SingleWindowGazeCorrector(
        face_predictor=predictor,
        gaze_corrector=gaze_corrector,
        display_config=display_config,
        camera_id=args.camera,
        config_path=args.config,
    )
    corrector.run()


if __name__ == "__main__":
    main()
