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
    args = parser.parse_args()

    if (args.width is None) != (args.height is None):
        parser.error("--width and --height must be provided together")
    if not (0.1 <= args.detect_scale <= 1.0):
        parser.error("--detect-scale must be between 0.1 and 1.0")

    requested_size = None
    if args.width is not None and args.height is not None:
        requested_size = (args.width, args.height)

    # Detect camera stream characteristics
    video_size, detected_fps = detect_camera_resolution(
        args.camera, requested_size=requested_size, requested_fps=args.fps
    )
    
    # Calculate face detection size from scale
    face_detect_size = (
        max(1, int(video_size[0] * args.detect_scale)),
        max(1, int(video_size[1] * args.detect_scale)),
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
        f"Camera FPS: {detected_fps:.1f}"
    )

    # Create face predictor based on selected backend
    predictor = create_face_predictor(args.backend)

    # Create and run the corrector
    corrector = SingleWindowGazeCorrector(
        face_predictor=predictor,
        display_config=display_config,
        camera_id=args.camera,
        config_path=args.config,
    )
    corrector.run()


if __name__ == "__main__":
    main()
