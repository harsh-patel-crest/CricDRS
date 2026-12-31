"""Calibration-free ball tracking in source pixels for one continuous delivery."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from .ball_input import stack_ball_frames
from .inference import InferenceDevice
from .perception import TwoPassBallPerception
from .physics_drs import _extract_candidate_chains
from .replay_layout import replay_size
from .zoom_detector import read_frames


def track(candidates, fps, short_edge, stride=1):
    """Use the existing motion gates at a common scale, retaining original measurements."""
    scale = 720 / short_edge
    rows = {i: [dict(u=p["u"]*scale, v=p["v"]*scale, frame=i, conf=p["conf"], point=p)
                for p in points] for i, points in candidates.items()}
    timing = {"t_true": {i: i/fps for i in rows}}
    chains = _extract_candidate_chains(rows, timing, max_gap_sec=max(.10, 1.01*stride/fps))
    for chain in chains:
        # A jittering detection on a stationary object is not a flight.
        span = np.ptp([[p["u"], p["v"]] for p in chain], axis=0)
        if np.linalg.norm(span) >= 12 and max(p["conf"] for p in chain) >= .15:
            return [p["point"] for p in chain]
    return []


def _frame_windows(cap):
    """Keep adjacent source frames even when detection uses a stride."""
    ok, current = cap.read()
    previous = current
    while ok:
        ok, following = cap.read()
        yield previous, current, following if ok else current
        previous, current = current, following


def scan(video, detector, args):
    start, end = 0, None
    if getattr(args, "frame_range", None):
        start, end = map(int, args.frame_range.split(":"))
        if not 0 <= start <= end:
            raise ValueError("Use an inclusive --frame-range start:end with 0 <= start <= end")
    stride = getattr(args, "frame_stride", 1)
    candidates = {}
    count = 0
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < float("inf"):
            fps = 30.
        for previous, image, following in _frame_windows(cap):
            if not count:
                height, width = image.shape[:2]
            i = count
            count += 1
            if i < start or (end is not None and i > end) or (i-start) % stride:
                continue
            if (i-start) % (20*stride) == 0:
                print(f"[Ball] Scanning frame {i}", flush=True)
            if detector.ball_input == "3frame":
                image = stack_ball_frames(previous, image, following)
            boxes = detector.ball_model.predict(image, imgsz=detector.imgsz_a, conf=.04,
                                                classes=detector.classes, max_det=5, verbose=False)[0].boxes
            if boxes is not None and len(boxes):
                candidates[i] = [
                    dict(frame=i, u=x, v=y, bw=w, bh=h, conf=conf)
                    for (x, y, w, h), conf in zip(boxes.xywh.tolist(), boxes.conf.tolist())
                ]
    finally:
        cap.release()
    if not count:
        raise ValueError("Cannot decode the input video")
    points = track(candidates, args.capture_fps or fps, min(width, height), stride)
    info = dict(width=width, height=height, fps=fps, total_frames=count,
                candidate_frames=len(candidates), tracked_frames=len(points))
    return info, points


def draw_trail(image, index, points, scale, length):
    """Mark only observed centres. Break the line at every missing frame."""
    ink, mint, gold = (35, 24, 12), (190, 251, 56), (32, 207, 255)
    unit = min(image.shape[:2])/720
    stroke = max(1, round(2*unit))
    current = points.get(index)
    if current:
        # Keep the ball itself visible even where the trail doubles back at a bounce.
        cx, cy = round(current["u"]*scale), round(current["v"]*scale)
        radius = round(max(14*unit, .65*max(current["bw"], current["bh"])*scale+4*unit))
        x, y = max(0, cx-radius), max(0, cy-radius)
        patch = image[y:cy+radius+1, x:cx+radius+1]
        original = patch.copy()
    previous = None
    for i in range(max(0, index-length), index+1):
        if i not in points:
            previous = None
            continue
        p = points[i]
        xy = round(p["u"]*scale), round(p["v"]*scale)
        if previous is not None:
            cv2.line(image, previous, xy, ink, stroke+2, cv2.LINE_AA)
            cv2.line(image, previous, xy, mint, stroke, cv2.LINE_AA)
        if i != index:
            cv2.circle(image, xy, stroke+2, ink, -1, cv2.LINE_AA)
            cv2.circle(image, xy, stroke+1, mint, -1, cv2.LINE_AA)
        previous = xy
    if current:
        mask = np.zeros(patch.shape[:2], np.uint8)
        cv2.circle(mask, (cx-x, cy-y), radius, 255, -1)
        cv2.copyTo(original, mask, patch)
        cv2.circle(image, (cx, cy), radius, ink, stroke+3, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), radius, gold, stroke+1, cv2.LINE_AA)


def render(video, destination, info, points, short_edge):
    width, height = replay_size(info["width"], info["height"], short_edge)
    scale = short_edge / min(info["width"], info["height"])
    observed = {p["frame"]: p for p in points}
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp)/"ball.mp4"
        cmd = [get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(info["fps"]), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, image in enumerate(read_frames(video)):
                if image.shape[1::-1] != (width, height):
                    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                draw_trail(image, i, observed, scale, round(.5*info["fps"]))
                proc.stdin.write(image.tobytes())
                count += 1
        if proc.returncode or count != info["total_frames"]:
            raise RuntimeError("Incomplete ball replay")
        path.replace(destination)


def review_clip(video, directory, prefix, args):
    result = dict(video=str(video), folder=str(directory))
    try:
        folder = getattr(args, "model_dir", Path(__file__).resolve().parents[1]/"downloads")
        weights = Path(getattr(args, "ball_model", None) or folder/"best.pt")
        if not weights.is_file():
            raise FileNotFoundError(f"Missing ball model {weights}")
        runtime = InferenceDevice(args.device)
        detector = TwoPassBallPerception(ball_weights=str(weights), runtime=runtime,
                                         ball_input=getattr(args, "ball_input", "rgb"))
        info, points = scan(video, detector, args)
        review = dict(status="tracked" if points else "unavailable", model=weights.name)
        result.update(info, ball_input=detector.ball_input, inference=runtime.report, reviews={"ball": review})
        if not points:
            review["reason"] = "No consistent moving ball track found"
        elif not args.check:
            replay = directory / f"{prefix}_ball.mp4"
            render(video, replay, info, points, args.width)
            review["replay"] = str(replay)
        path = directory / f"{prefix}_ball_bundle.json"
        path.write_text(json.dumps(dict(result, points=points), indent=2, allow_nan=False), encoding="utf8")
        result["bundle"] = str(path)
        print("[Ball]", review["status"].upper(), len(points), "tracked frames |", review.get("replay", path))
    except Exception as exc:
        # Keep the rest of a batch usable after a bad checkpoint, codec or clip.
        result["error"] = f"{type(exc).__name__} {exc}"
        print("[Ball] ERROR", result["error"])
    return result


def exit_code(result):
    if "error" in result:
        return 1
    return 0 if result["tracked_frames"] else 2
