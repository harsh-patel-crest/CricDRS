"""Review a checked delivery bundle without rerunning ball detection."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from drs_core.bundle import check_bundle, check_estimated_review, video_digest
from drs_core.lens import rectify
from drs_core.physics_drs import compute_true_frame_timing
from drs_core.review_images import save_review_images
from drs_core.reviews import add_delivery_args, additional_reviews, validate_delivery_args
from drs_core.wicket import wicket_motion


def _image_review(data, video):
    """Read only real detector points from an image-only Wide review."""
    est = data["recovery"]["estimate"]
    if (data.get("drs") is not None or data["lbw"].get("decision") is not None
            or est.get("decision_basis") != "estimated_only" or "verdict" in est
            or "curves_3d" in est or "projection_review" in est
            or data.get("video_sha256") != video_digest(video)):
        raise ValueError("Expected a matching, decision-free image estimate")
    cal = data["calibration"]
    points = est["points"]
    ids = [p["frame"] for p in points]
    if (not ids or sorted(set(ids)) != ids or ids[0] < 0 or ids[-1] >= len(cal["valid_pose"])
            or not all(cal["valid_pose"][ids[0]:ids[-1]+1])
            or any(ids[0] < j <= ids[-1] for j in cal.get("motion_breaks", ()))
            or any(not (0 <= p["u"] < cal["W"] and 0 <= p["v"] < cal["H"]) for p in points)):
        raise ValueError("Invalid image estimate")
    from drs_core.physics_drs import DETECTOR_SOURCES
    observed = [p for p in points if p["source"] in DETECTOR_SOURCES]
    if (len(observed) < 5 or points[:len(observed)] != observed
            or any(p["source"] != "prediction" for p in points[len(observed):])
            or est.get("predicted_frames") != len(points)-len(observed)):
        raise ValueError("Inconsistent image observations")
    return dict(points=observed, decision_basis="estimated_only", contact=est.get("contact", {}))


def review_saved(args, data):
    if not data.get("video_sha256") or not data.get("lbw"):
        raise ValueError("Supply a video-linked automatic analysis bundle with LBW evidence")
    estimate = None
    if data.get("tracking_status") == "estimated" and args.review_mode in ("auto","wide"):
        if "curves_3d" in data["recovery"]["estimate"]:
            estimate = check_estimated_review(data, args.video)
        else:
            estimate = _image_review(data, args.video)
    else:
        check_bundle(data, args.video)
    saved = data["lbw"]["inputs"]
    for option, key in (("batter_hand", "hand"), ("delivery", "delivery"),
                        ("first_contact", "first_contact")):
        previous = saved.get(key)
        if previous in (None, "unknown"):
            continue
        if getattr(args, option) not in (None, "unknown", previous):
            raise ValueError(f"{option} conflicts with saved review. Reanalyse the clip to change it.")
        setattr(args, option, previous)

    cal = dict(data["calibration"])
    for key in ("K", "dist", "rvecs", "tvecs", "valid_pose"):
        cal[key] = np.asarray(cal[key])
    cap = cv2.VideoCapture(str(args.video))
    frames = []
    try:
        for _ in cal["valid_pose"]:
            ok, image = cap.read()
            if not ok or image.shape[:2] != (cal["H"], cal["W"]):
                raise ValueError("Video frames differ from calibration")
            frames.append(image)
    finally:
        cap.release()
    saved_timing = data["timing"]
    timing = compute_true_frame_timing(frames, saved_timing["nominal_fps"],
                                       None if saved_timing.get("cadence") else saved_timing["capture_fps"])
    track = data["drs"]
    if track and any(abs(timing["t_true"][p["frame"]] - p["t_true"]) > 1e-5 for p in track["inliers"]):
        raise ValueError("Exposure times differ from saved analysis")
    frames = rectify(frames, cal.get("lens"))
    # Recheck persistent displacement from original pixels, including for older bundles.
    if track:
        contact = dict(track.get("contact", {}))
        contact["wicket_motion"] = wicket_motion(track, frames, cal, timing)
        track = dict(track, contact=contact)
    pose = None
    if args.wide_pose_model and args.review_mode in ("wide","auto"):
        from drs_core.inference import YoloDetector, InferenceDevice
        pose = YoloDetector(str(args.wide_pose_model), InferenceDevice(), "wide_pose")
    cached = data.get("reviews", {}).get("wide", {}).get("batter")
    extra = additional_reviews(args, track, cal, timing, frames=frames, estimate=estimate,
                               pose=pose, cached=cached)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="review-", dir=args.out_dir.resolve()))
    save_review_images(extra, frames, cal, directory, args.video.stem)
    if "wide" in extra["reviews"] and not getattr(args, "no_wide_replay", False):
        from drs_core.wide_replay import save_wide_replay
        save_wide_replay(extra, frames, cal, timing, directory, args.video.stem,
                         track, getattr(args, "width", 720))
    path = directory / "reviews.json"
    path.write_text(json.dumps(dict(video_sha256=data["video_sha256"], bundle=str(args.bundle.resolve()),
                                    **extra), indent=2, allow_nan=False), encoding="utf8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--wide-pose-model", type=Path, help="Optional local YOLO pose checkpoint")
    parser.add_argument("--no-wide-replay", action="store_true", help="Skip the separate Wide MP4")
    parser.add_argument("--width", type=int, default=720, help="Short edge of the Wide replay in pixels")
    parser.add_argument("--batter-hand", choices=("RHB", "LHB"))
    parser.add_argument("--delivery", choices=("legal", "no-ball", "unknown"), default="unknown")
    parser.add_argument("--first-contact", choices=("bat", "pad", "simultaneous", "none", "unknown"),
                        default="unknown")
    add_delivery_args(parser, saved=True)
    args = parser.parse_args(argv)
    if args.width < 180 or args.width % 18:
        parser.error("Use a width divisible by 18 and at least 180")
    validate_delivery_args(parser, args)
    try:
        path = review_saved(args, json.loads(args.bundle.read_text(encoding="utf8")))
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(f"Report saved in {path}")


if __name__ == "__main__":
    main()
