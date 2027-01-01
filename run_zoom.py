"""Make a clean circular close-up of one cricket delivery. No DRS graphics."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from drs_core.metrology import DEFAULT_PITCH_LENGTH
from drs_core.ball_input import add_ball_args, resolve_ball_model
from drs_core.inference import add_device_argument
from drs_core.zoom_detector import detect, find_model, from_bundle
from drs_core.zoom_renderer import Clock, render, visible_after


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True, help="One constant-frame-rate delivery")
    ap.add_argument("--output", type=Path, help="Default output/<stem>_zoom.mp4")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--bundle", type=Path, help="Use the saved tracking result without inference")
    mode.add_argument("--force-zoom", action="store_true", help="Use swing motion, even without a ball track")
    mode.add_argument("--impact-frame", type=int, help="Zero-based frame for peak slowdown")
    mode.add_argument("--impact-time", type=float, help="Source time in seconds for peak slowdown")
    ap.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"), help="Fixed source pixel coordinates")
    ap.add_argument("--zoom-factor", type=float, default=2., help="Magnification above 1 and up to 4")
    ap.add_argument("--diameter", type=float, default=.90, help="Fraction of the shorter side")
    ap.add_argument("--slow-speed", type=float, default=.2, help="Minimum playback rate from .1 to 1")
    ap.add_argument("--before", type=float, default=.58, help="Seconds of source before the target")
    ap.add_argument("--after", type=float, default=.56, help="Seconds of source after the target")
    ap.add_argument("--fade", type=float, default=.15, help="Transition seconds in output time")
    ap.add_argument("--mute", action="store_true", help="Omit original audio")
    ap.add_argument("--pitch-length", type=float, default=DEFAULT_PITCH_LENGTH, help="Pitch length in metres for crease pairing")
    ap.add_argument("--model-dir", type=Path, help="Folder of trusted local models")
    ap.add_argument("--landmarks", choices=("auto", "stumps", "creases"), default="auto",
                    help="Use crease fallback, require a wicket lock, or prefer crease framing")
    ap.add_argument("--cal-model", type=Path)
    add_ball_args(ap)
    ap.add_argument("--pose-model", type=Path)
    add_device_argument(ap)
    return ap


def run(args, check=False):
    video = args.video.resolve()
    output = (args.output or Path("output") / f"{video.stem}_zoom.mp4").resolve()
    if not 0 < args.pitch_length < math.inf:
        raise ValueError("Pitch length must be positive and finite.")
    if not video.is_file():
        raise ValueError(f"Input missing: {video}")
    if output.suffix.lower() != ".mp4" or output == video or (args.bundle and output == args.bundle.resolve()):
        raise ValueError("Choose an MP4 output separate from the source files.")
    if not 1. < args.zoom_factor <= 4. or not .1 <= args.slow_speed <= 1.:
        raise ValueError("Use 1 < zoom factor <= 4 and 0.1 <= slow speed <= 1.")
    if not .1 <= args.diameter <= 1. or not 0 <= args.fade < math.inf:
        raise ValueError("Use diameter 0.1 to 1 and a nonnegative transition time.")
    if not all(0 < t < math.inf for t in (args.before, args.after)):
        raise ValueError("Both zoom windows must be positive and finite.")
    cap = cv2.VideoCapture(str(video))
    try:
        w, h, fps, n = [cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                            cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)]
        if not cap.isOpened() or not (0 < fps < math.inf and n >= 1 and min(w,h) >= 16):
            raise ValueError("Cannot read video dimensions, frame rate or duration.")
        w, h, n = int(w), int(h), int(n)
    finally:
        cap.release()
    if h % 2 or w % 2:
        raise ValueError("Even frame dimensions required for H.264 4:2:0 output.")
    if args.center and not (0 <= args.center[0] < w and 0 <= args.center[1] < h):
        raise ValueError("Centre must be inside the source image.")
    manual = args.impact_frame
    if args.impact_time is not None:
        if not 0 <= args.impact_time < n/fps:
            raise ValueError("Impact time is outside the input clip.")
        manual = min(n-1, round(args.impact_time*fps))
    if manual is not None and not 0 <= manual < n:
        raise ValueError(f"Impact frame must be between 0 and {n-1}.")
    print(f"{video.name} | {w} x {h}, {n} frames at {fps:g} fps", flush=True)
    weights, ball_input = resolve_ball_model(args.ball_model, args.ball_input, args.model_dir)
    print(f"[Zoom] Ball input mode: {ball_input}", flush=True)
    if args.bundle:
        target = from_bundle(args.bundle, video, w, h, fps, n)
        if args.center:
            target.centers[:] = args.center
    else:
        def model(path, name):
            return find_model(path, name, video, args.model_dir)
        ball = None
        if manual is None and not args.force_zoom:
            ball = model(weights if args.ball_model or ball_input == "3frame" else None, "best.pt")
        target = detect(video, n, w, h, fps,
                        model(args.cal_model, "calibration.tflite"), ball,
                        model(args.pose_model, "yolov8n-pose.pt"), args.force_zoom, manual, args.center,
                        args.landmarks, args.pitch_length, getattr(args, "device", "auto"),
                        ball_input=ball_input,
                        delivery_window=getattr(args, "delivery_window", None),
                        batter_region=getattr(args, "batter_region", None))
    if not np.isfinite(target.centers).all():
        raise ValueError("Non-finite zoom coordinates.")
    i = target.frame
    x, y = target.centers[i]
    print(f"Focus frame {i} ({i/fps:.3f}s), centre ({x:.0f}, {y:.0f}) | {target.method}", flush=True)
    if check:
        return target
    after = visible_after(target, w, h, fps, args.after, args.zoom_factor, args.diameter)
    clock = Clock(n, fps, i, args.slow_speed, args.before, after, args.fade)
    audio = render(video, output, target, w, h, clock, args.zoom_factor, args.diameter, args.mute)
    print(f"{output} | {len(clock.indices)} frames, {clock.output[-1]:.3f}s, audio={audio}")
    return target


def main():
    ap = parser()
    args = ap.parse_args()
    cv2.setNumThreads(2)
    try:
        run(args)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OSError, ImportError, cv2.error) as ex:
        ap.error(str(ex))


if __name__ == "__main__":
    main()
