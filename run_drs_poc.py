#!/usr/bin/env python3
"""
CricDRS experimental replay runner
End-to-end single-camera DRS tracking, RK4 drag+swing 3D trajectory,
automatic bounce & impact localization, conditional LBW geometry estimate and replay.
"""
import argparse
from pathlib import Path
from drs_core.bundle import video_digest
from drs_core.ball_input import add_ball_args, resolve_ball_model
from drs_core.lens import profile as lens_profile, rectify
from drs_core.camera_recovery import calibrate
from drs_core.recovery import analyze
from drs_core.inference import InferenceDevice, InferenceError, add_device_argument
from drs_core.lbw import add_review_args, evidence, review_delivery
from drs_core.reviews import add_delivery_args, additional_reviews, validate_delivery_args
from drs_core.elevated import camera_profile
from drs_core.recovery_video import render_review
from drs_core.gating import filter_static_candidates
import json
import os
import time
import cv2
import numpy as np

from drs_core.metrology import DEFAULT_PITCH_LENGTH, StumpMetrology, TrackingUnavailable
from drs_core.physics_drs import RK4DragPhysicsDRS, compute_true_frame_timing
from drs_core.portrait import render_broadcast_drs_video
from drs_core.replay_review import replay_review


def main(argv=None):
    ap = argparse.ArgumentParser(description="CricDRS experimental single-camera replay")
    ap.add_argument("--video", required=True, help="Input delivery video (.mp4)")
    ap.add_argument("--cal-model", default="downloads/calibration.tflite", help="Stump keypoint TFLite model")
    ap.add_argument("--cal-fallback", help="Retry rejected poses with this model (default: sibling calibrationLarge.tflite)")
    add_ball_args(ap)
    ap.add_argument("--pitch-length", type=float, default=DEFAULT_PITCH_LENGTH, help="Pitch length in meters (ICC=20.1168)")
    ap.add_argument("--batter-hand", default=None, choices=["RHB", "LHB"], help="Batter handedness")
    ap.add_argument("--frame-stride", type=int, default=1, help="Pass 1 frame stride (e.g. 2 for 60fps clips)")
    ap.add_argument("--frame-range", default=None, help="Optional Pass 1 frame range 'start:end'")
    ap.add_argument("--out-dir", default="output", help="Output directory")
    ap.add_argument("--width", type=int, default=1080, help="Short edge in pixels")
    ap.add_argument("--pose-model", help="Optional YOLO pose checkpoint for pad localization")
    ap.add_argument("--extras", action="store_true", help="Also save diagnostics PNG and Three.js replay")
    ap.add_argument("--prefix", help="Output filename prefix (defaults to input stem)")
    ap.add_argument("--filter-static", action="store_true", help="Apply extra image motion filter in pass 1")
    ap.add_argument("--trim-tail", action="store_true", help="Stop rough chains at a sharp deviation")
    ap.add_argument("--recovery", choices=("off", "auto", "aggressive"), default="auto",
                    help="On failure, retry camera poses and search native ball crops")
    ap.add_argument("--recovery-debug", action="store_true", help="Write a separate slow tracking review MP4")
    ap.add_argument("--allow-estimated", action="store_true", help="Permit a labelled short 3D or 2D review without an LBW call")
    ap.add_argument("--landmarks", choices=("auto", "stumps", "creases", "mixed"), default="auto",
                    help="Select auto recovery, stump-only, crease-first, or full-clip mixed landmark fitting")
    ap.add_argument("--calibration-only", action="store_true",
                    help="Save camera measurements and stop before ball detection")
    ap.add_argument("--camera", choices=("auto", "close", "elevated"), default="auto",
                    help="Select the trajectory solver after camera calibration")
    ap.add_argument("--lens", default="auto", help="auto, off, or an OpenCV lens profile JSON file")
    ap.add_argument("--check", action="store_true", help="Run the full tracking checks without rendering videos")
    ap.add_argument("--save-calibration", action="store_true", help="Also save camera measurements and crease preview")
    ap.add_argument("--calibration-replay", action="store_true", help="Show projected creases and wickets on supported frames")
    add_review_args(ap)
    add_delivery_args(ap)
    add_device_argument(ap)
    ap.add_argument("--project-estimated", action="store_true",
                    help="Show an illustrative uninterrupted path for a supported short flight")
    ap.add_argument("--reference-video", help="Longer recording containing this exact clip")
    ap.add_argument("--reference-bundle", help="Analysis JSON from the longer recording")
    args = ap.parse_args(argv)
    validate_delivery_args(ap, args)
    if args.capture_fps is not None and not 0 < args.capture_fps < float("inf"):
        ap.error("--capture-fps must be finite and positive")
    if bool(args.reference_video) != bool(args.reference_bundle):
        ap.error("Provide --reference-video and --reference-bundle together")
    if args.project_estimated and not args.allow_estimated:
        ap.error("--project-estimated requires --allow-estimated")
    if args.contact_frame is not None and (args.contact_frame < 0 or args.first_contact not in
                                          ("bat","pad","simultaneous")):
        ap.error("A non-negative contact frame needs a reviewed first interception")
    try:
        weights, args.ball_input = resolve_ball_model(args.ball_model, args.ball_input)
        args.ball_model = str(weights)
    except ValueError as exc:
        ap.error(str(exc))
    if args.width < 180 or args.width % 18:
        ap.error("Width must be a multiple of 18 and at least 180")
    if args.frame_stride < 1 or not 0 < args.pitch_length < float("inf"):
        ap.error("Stride and pitch length must be positive")
    if args.prefix and (Path(args.prefix).name != args.prefix or "/" in args.prefix or "\\" in args.prefix):
        ap.error("Prefix must be a file name")
    args.prefix = args.prefix or os.path.splitext(os.path.basename(args.video))[0]

    print(f"[Ball] Input mode: {args.ball_input}", flush=True)
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.review_mode == "ball":
        from drs_core.ball_tracking import review_clip, exit_code
        return exit_code(review_clip(Path(args.video), Path(args.out_dir), args.prefix, args))
    if args.review_mode == "noball":
        from drs_core.noball import review_clip, exit_code
        return exit_code(review_clip(Path(args.video), Path(args.out_dir), args.prefix, args))
    if args.review_mode == "runout":
        from drs_core.runout import review_clip, exit_code
        return exit_code(review_clip(Path(args.video), Path(args.out_dir), args.prefix, args))
    suffix = "calibration" if args.calibration_only else "bundle"
    json_path = os.path.join(args.out_dir, f"{args.prefix}_{suffix}.json")
    report = {"mode": args.recovery, "landmarks": args.landmarks}
    try:
        run_delivery(args, t0, json_path, report)
    except TrackingUnavailable as exc:
        report["failure"] = str(exc)
        extra = additional_reviews(args, failure=str(exc), **getattr(args, "_wide_context", {}))
        if not args.check and "wide" in extra.get("reviews", {}) and hasattr(args, "review"):
            from drs_core.wide_replay import save_wide_replay
            frames, fps, cal = args.review
            if "frame" in extra["reviews"]["wide"]:
                from drs_core.review_images import save_review_images
                save_review_images(extra, frames, cal, Path(args.out_dir), args.prefix)
            save_wide_replay(extra, frames, cal, dict(nominal_fps=fps),
                             args.out_dir, args.prefix, width=args.width)
        with open(json_path, "w", encoding="utf8") as fp:
            json.dump({"video": os.path.basename(args.video), "tracking_status": "unavailable",
                       "tracking_result": "UNAVAILABLE", "recovery": report,
                       "lbw": dict(status="withheld",decision=None,reasons=[str(exc)],inputs=evidence(args)),
                       "reason": str(exc), "drs": None,
                       **extra}, fp, indent=2)
        if args.recovery_debug and not args.check and hasattr(args, "review"):
            review_video(args, report, "UNAVAILABLE")
        print(f"[Tracking unavailable] {exc}")
        print(f"No DRS verdict or full trajectory replay. See {json_path}")
        return 2
    return 0


def review_video(args, report, status, fit=None, estimate=False):
    name = "estimated" if estimate else "recovery_debug"
    path = Path(args.out_dir) / f"{args.prefix}_{name}.mp4"
    render_review(*args.review, report, status, path, fit, estimate)
    print(f"[Review] {path}")


def run_delivery(args, t0, json_path, report):
    ball_input = args.ball_input
    report["ball_input"] = ball_input

    runtime = None
    if not args.calibration_only:
        runtime = InferenceDevice(args.device)
        report["inference"] = runtime.report
    report["stage"] = "decode"
    # Load video frames
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        if not Path(args.video).is_file():
            raise FileNotFoundError(args.video)
        raise OSError(f"Cannot open the video stream in {args.video}. Check the file and codec.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < np.inf:
        fps = 30.0
    frames, timestamps = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
        timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.)
    cap.release()
    if not frames:
        raise TrackingUnavailable("No frames could be decoded from the video")

    # Layer 0: True Physical Frame Timing (auto-detects 3:2 pulldown / duplicate frames)
    timing = compute_true_frame_timing(frames, fps, args.capture_fps, timestamps)
    report["time_source"] = timing["time_source"]
    if timing["cadence"]:
        report["cadence"] = timing["cadence"]
        print(f"[Timing] Inferred repeating intervals {timing['cadence']['intervals_ms']} ms")
    print(f"[Timing] {len(frames)} frames @ {fps:.2f} nominal -> {timing['effective_fps']:.2f} effective fps ({timing['n_duplicates']} dups)")

    # Layer 1: 12-Keypoint Stump Metrology & Per-Frame 6-DOF Pose
    report.update(stage="calibration", total_frames=len(frames), duplicates=timing["n_duplicates"],
                  effective_fps=timing["effective_fps"], width=frames[0].shape[1], height=frames[0].shape[0])
    met = StumpMetrology(args.cal_model, pitch_length_m=args.pitch_length)
    lens = lens_profile(args.lens,frames)
    met.require_vertical = bool(lens)
    report["lens"] = lens
    original = frames
    if lens:
        print(f"[Lens] {lens}", flush=True)
        frames = rectify(original,lens)
    if not args.pose_model:
        pose_file = Path(args.cal_model).with_name("yolov8n-pose.pt")
        if pose_file.is_file():
            args.pose_model = str(pose_file)
    pose = None
    if (runtime is not None and args.pose_model and not args.reference_video
            and frames[0].shape[0] > frames[0].shape[1]):
        from drs_core.active_pitch import batter_region
        from drs_core.inference import YoloDetector
        pose = YoloDetector(args.pose_model, runtime, "pose")
        met.batter_region = batter_region(frames, pose)
        report["batter_region"] = met.batter_region
    args.review = (frames, fps, None)
    camera_cache = {}
    before_camera = report.copy()
    def measure_camera():
        from drs_core.stump_edges import recover as retry_stump_edges
        eligible = (args.review_mode == "lbw" and args.recovery != "off"
                    and not args.calibration_only and args.allow_estimated
                    and args.landmarks != "creases" and not lens)
        try:
            result = calibrate(met, frames, fps, args.cal_fallback, args.recovery, report,
                               args.landmarks, cache=camera_cache)
        except TrackingUnavailable:
            if not eligible:
                raise
            result = retry_stump_edges(met, frames, fps, report, camera_cache)
            if result is None:
                raise
        if eligible and result.get("alignment_only"):
            return retry_stump_edges(met, frames, fps, report, camera_cache) or result
        return result

    try:
        if args.reference_video:
            from drs_core.reference import load_reference
            cal = load_reference(args.reference_video,args.reference_bundle,original,fps,
                                 args.pitch_length,lens,report)
        else:
            cal = measure_camera()
    except TrackingUnavailable as exc:
        if args.reference_video:
            raise
        if not lens or args.lens != "auto":
            raise
        report["lens_retry"] = dict(profile=lens, failure=str(exc))
        print("[Lens] Retrying calibration on original pixels", flush=True)
        frames, lens = original, None
        if pose is not None:
            met.batter_region = batter_region(frames, pose)
            report["batter_region"] = met.batter_region
        met.require_vertical = False
        report["lens"] = None
        args.review = (frames, fps, None)
        camera_cache = {}
        before_camera = report.copy()
        cal = measure_camera()
    del original
    try:
        return _track_delivery(args, t0, json_path, report, frames, fps, timing, met, cal, lens, runtime, pose)
    except TrackingUnavailable as failure:
        if (args.calibration_only or args.review_mode != "lbw" or args.reference_video
                or args.recovery == "off" or not args.allow_estimated or args.frame_range
                or args.contact_frame is not None or report.get("estimate", {}).get("curves_3d")):
            raise
        from drs_core.camera_recovery import alternate_view
        retry = dict(before_camera, initial_failure=str(failure))
        alternate = alternate_view(met, frames, fps, cal, args.cal_fallback, args.recovery,
                                   retry, args.landmarks, camera_cache, pose=pose)
        if alternate is None:
            raise
    report.clear()
    report.update(retry)
    return _track_delivery(args, t0, json_path, report, frames, fps, timing, met, alternate, lens, runtime, pose)


def _track_delivery(args, t0, json_path, report, frames, fps, timing, met, cal, lens, runtime, pose):
    ball_input = args.ball_input
    args.review = (frames, fps, cal)
    profile = camera_profile(cal, args.camera)
    report.update(camera_profile=profile, valid_frames=int(cal["valid_pose"].sum()),
                  median_rmse_px=cal["median_rmse_px"])
    if args.recovery_debug or args.calibration_only or args.save_calibration:
        from drs_core.creases import calibration_preview
        base = Path(args.out_dir) / f"{args.prefix}_calibration"
        if "crease_keyframes" in report:
            calibration_preview(frames, cal, str(base)+".png")
        measurements = {
            "lens": lens,
            "video": Path(args.video).name, "video_sha256": video_digest(args.video),
            "pitch_length_m": args.pitch_length, "valid_frames": int(cal["valid_pose"].sum()),
            "total_frames": len(frames), "median_rmse_px": cal["median_rmse_px"],
            "reference": report.get("reference"),
            "quality": cal["quality"],
            "K": cal["K"].tolist(), "dist": cal["dist"].tolist(),
            "W": cal["W"], "H": cal["H"], "valid_pose": cal["valid_pose"].tolist(),
            "tracked_from": cal["tracked_from"], "sparse_calibration": cal["sparse_calibration"],
            "motion_breaks": cal["motion_breaks"],
            "rvecs": cal["rvecs"].tolist(), "tvecs": cal["tvecs"].tolist(),
            "keyframes": {str(i): {
                "sources": k.get("sources", {"bowler":"stumps","batter":"stumps"}),
                "rmse_px": k["rmse_px"],
                "uncertainty": k.get("uncertainty"),
                "landmarks": k.get("landmarks"),
                "pixels": k.get("landmarks_2d",k.get("pts_2d")).tolist(),
                "world_m": k.get("landmarks_3d",met.world_pts).tolist(),
                "stump_confidence": k["confs"].tolist() if "confs" in k else None
            } for i,k in cal["keyframes"].items()}
        }
        with open(str(base)+".json", "w", encoding="utf8") as fp:
            json.dump(measurements, fp, indent=2, allow_nan=False)
    print(f"[Metrology] Fallback frames={cal['fallback_frames']} | Rejected keyframes={cal['rejected_frames']}")
    print(
        f"[Metrology] f={cal['f_locked']:.1f}px | RMSE={cal['median_rmse_px']:.2f}px | "
        f"kfs={cal['n_valid_keyframes']} (span {cal['valid_frame_span'][0]}..{cal['valid_frame_span'][1]}) | "
        f"cam={np.round(cal['median_cam_pos'], 2)} m"
    )

    if args.calibration_replay and not args.check:
        path = Path(args.out_dir) / f"{args.prefix}_alignment.mp4"
        render_review(frames, fps, cal, {}, "CALIBRATION", path, calibration=True)
        print(f"[Camera alignment] {path}")
    if args.calibration_only:
        print(f"[Camera measurements] {json_path}")
        return
    if cal.get("alignment_only"):
        raise TrackingUnavailable("Camera uncertainty permits alignment review only")
    report["stage"] = "ball detection"
    print(f"[Trajectory] Camera profile {profile}")
    # Layer 2: Two-Pass Multi-Hypothesis 2D Ball Perception
    from drs_core.perception import TwoPassBallPerception
    perc = TwoPassBallPerception(ball_weights=args.ball_model, pose_weights=args.pose_model, runtime=runtime,
                                 ball_input=ball_input, pose_detector=pose)
    if args.review_mode in ("auto", "wide"):
        # A failed trajectory can still yield an independent pre-delivery stance.
        args._wide_context = dict(frames=frames, cal=cal, timing=timing,
                                  pose=perc.pose_model if args.pose_model else None)
    print(f"[Perception] model={perc.ball_weights} | classes={perc.classes} | imgsz=({perc.imgsz_a}, {perc.imgsz_b})")
    frange = None
    if args.frame_range:
        a, b = args.frame_range.split(":")
        frange = (int(a), int(b))
    cands1 = perc.detect_pass1_topk(
        frames, cal, fps, conf_thresh=0.04, top_k=5,
        frame_range=frange, frame_stride=args.frame_stride,
    )
    print(f"[Pass 1] {len(cands1)} active frames with ball candidates")

    if args.filter_static:
        cands1, stats = filter_static_candidates(frames, cands1, step=args.frame_stride)
        print(f"[Motion] {stats}")

    report.update(stage="incoming flight", candidate_frames=len(cands1))
    if args.review_mode in ("auto", "wide"):
        args._wide_context["candidates"] = cands1
    # Layer 3: Pre-Bounce RK4 RANSAC + Pass 2 Post-Bounce Cone + Batter Pad Localization
    if args.contact_frame is not None and (args.contact_frame >= len(frames)
            or timing["is_dup"][args.contact_frame] or not cal["valid_pose"][args.contact_frame]):
        raise TrackingUnavailable("Reviewed frame unavailable, duplicated or missing camera pose")
    solver = RK4DragPhysicsDRS(pitch_length_m=args.pitch_length, batter_hand=args.batter_hand or "RHB",
                               trim_tail=args.trim_tail, contact_frame=args.contact_frame)
    drs = None
    before_analysis = dict(report)
    try:
        failure = None
        try:
            drs, pad_info = analyze(args, met, frames, cal, fps, timing, perc, solver, cands1, frange, report)
        except TrackingUnavailable as exc:
            report["failure"] = str(exc)
            failure = exc
        if drs is None:
            if args.recovery != "off" and args.allow_estimated and profile == "close" and args.contact_frame is None:
                from drs_core.second_look import second_look
                drs, pad_info, cands1 = second_look(analyze, args, met, frames, cal, fps, timing, perc, solver,
                                                    cands1, frange, report, failure, before_analysis)
                if args.review_mode in ("auto", "wide"):
                    args._wide_context["candidates"] = cands1
            elif failure is not None:
                raise failure
        elif profile == "close" and args.recovery != "off" and args.contact_frame is None:
            from drs_core.second_look import compare_bounce
            check = compare_bounce(drs, report, cal, timing)
            report["whole_flight_check"] = check
            if check.get("review_required"):
                print(f"[Review] Bounce estimates differ by {check['difference_m']:.2f} m. Keeping strict track.")
    finally:
        if not args.check:
            from drs_core.visual_recovery import record_replay_estimate
            try:
                record_replay_estimate(report, fps, len(frames))
            except (TypeError, ValueError, RuntimeError) as exc:
                report["replay_estimate_error"] = str(exc)
            path = Path(args.out_dir) / f"{args.prefix}_overlay.mp4"
            try:
                render_review(frames, fps, cal, report, "2D", path, drs, overlay=cands1)
            except (OSError, RuntimeError, cv2.error) as exc:
                report["overlay_error"] = str(exc)
                print(f"[Overlay unavailable] {exc}")
            else:
                report["overlay"] = path.name
                print(f"[Ball overlay] {path}")
        else:
            from drs_core.visual_recovery import record_replay_estimate
            try:
                record_replay_estimate(report, fps, len(frames))
            except (TypeError, ValueError, RuntimeError) as exc:
                report["replay_estimate_error"] = str(exc)
    if drs is not None:
        print(f"[Joint] bounce {drs['t_bounce_abs']:.4f}s | Y={drs['r_bounce'][1]:.2f}m | "
              f"{drs['n_pre_inliers']} pre, {drs['n_post_inliers']} post | "
              f"RMSE={drs['rmse_px']:.2f}px | F{drs['impact_frame']} {drs['impact_source']}")
    lbw = review_delivery(drs,report.get("estimate"),frames,cands1,cal,timing,solver,
                          perc.detect_batter_pad_box if args.pose_model else None,
                          evidence(args),args.project_estimated,
                          perception=perc if args.recovery!="off" else None)
    print(f"[LBW] {lbw['decision'] or 'NO CALL'} | {' | '.join(lbw['reasons'])}")
    flight = drs or report.get("estimate")
    if flight and "curves_3d" in flight:
        contact = flight["contact"]
        print(f"[Contact] {contact.get('classification','unresolved')} | unverified visual evidence")
        bounce = flight["bounce_review"]
        if "margin_xy_m" in bounce:
            dx,dy = bounce["margin_xy_m"]
            print(f"[Pitching] {bounce['line']} | lateral +/-{dx:.3f} m | length +/-{dy:.3f} m")
        if flight.get("projection_check"):
            print(f"[Projection] {flight['projection_check']}")
        view = replay_review(flight,cal,timing)
        report["replay"] = dict(cards=view.display_cards, basis=view.basis, freeze_frame=int(view.frame),
                                contact_m=None if view.marker is None else view.marker.tolist())
        if view.video_frame is not None:
            report["replay"]["video_freeze_frame"] = int(view.video_frame)
        print(f"[Replay] F{view.frame} | {view.basis} | {view.display_cards}")
    if drs is None:
        status = "ESTIMATED"
    else:
        status = "RECOVERED" if "initial_failure" in report else "TRACKED"
    if drs is not None:
        report["stage"] = "complete"
    print(f"[Tracking] {status}")
    extra = additional_reviews(args, drs, cal, timing, frames=frames, estimate=report.get("estimate"),
                               candidates=cands1,
                               pose=perc.pose_model if args.pose_model and args.review_mode in ("auto", "wide") else None)
    if extra and not args.check:
        from drs_core.review_images import save_review_images
        save_review_images(extra, frames, cal, Path(args.out_dir), args.prefix)
        if "wide" in extra["reviews"]:
            from drs_core.wide_replay import save_wide_replay
            save_wide_replay(extra, frames, cal, timing, args.out_dir, args.prefix, drs, args.width)

    # Decide estimated 3D skip before writing bundle JSON so telemetry matches disk.
    skip_estimated_3d = False
    if drs is None and "curves_3d" in report.get("estimate", {}):
        from drs_core.portrait import MAX_ESTIMATED_BOUNCE_MARGIN_M, estimated_bounce_margin_too_high
        if estimated_bounce_margin_too_high(report["estimate"]):
            skip_estimated_3d = True
            margin_y = float(report["estimate"]["bounce_review"]["margin_xy_m"][1])
            report["estimated_3d_skipped"] = (
                f"Bounce-length uncertainty {margin_y:.2f} m exceeds "
                f"{MAX_ESTIMATED_BOUNCE_MARGIN_M:.1f} m; use 2D overlay instead"
            )

    # Layer 5: Render Broadcast MP4, 4-Panel Engineering Diagnostics, Interactive 3D Studio & JSON
    mp4_path = os.path.join(args.out_dir, f"{args.prefix}_fulltrack_replay.mp4")
    png_path = os.path.join(args.out_dir, f"{args.prefix}_diagnostics.png")
    html_path = os.path.join(args.out_dir, f"{args.prefix}_3d_replay.html")

    with open(json_path, "w", encoding="utf8") as fp:
        json.dump({
            "tracking_status": "available" if drs else "estimated",
            "tracking_result": status,
            "lbw": lbw,
            **extra,
            "recovery": report,
            "video_sha256": video_digest(args.video),
            "settings": {"camera": args.camera, "camera_profile": profile,
                         "filter_static": args.filter_static, "trim_tail": args.trim_tail,
                         "frame_range": args.frame_range, "frame_stride": args.frame_stride,
                         "pose_model": args.pose_model, "cal_model": args.cal_model,
                         "ball_input": ball_input},
            "video": os.path.basename(args.video),
            "ball_model": perc.ball_weights,
            "pitch_length_m": args.pitch_length,
            "timing": {k: v for k, v in timing.items() if k not in ("is_dup", "t_true")},
            "calibration": {
                "lens": lens,
                "K": cal["K"].tolist(),
                "dist": cal["dist"].tolist(),
                "rvecs": cal["rvecs"].tolist(),
                "tvecs": cal["tvecs"].tolist(),
                "W": cal["W"], "H": cal["H"],
                "pitch_length_m": args.pitch_length,
                "f_locked": cal["f_locked"],
                "quality": cal["quality"],
                "median_rmse_px": cal["median_rmse_px"],
                "n_valid_keyframes": cal["n_valid_keyframes"],
                "valid_frame_span": cal["valid_frame_span"],
                "valid_pose": cal["valid_pose"].tolist(),
                "motion_breaks": cal["motion_breaks"],
                "fallback_frames": cal["fallback_frames"],
                "rejected_frames": cal["rejected_frames"],
                "cam_pos_m": cal["median_cam_pos"].tolist(),
            },
            "drs": drs,
        }, fp, indent=2, allow_nan=False)

    if args.check:
        return
    if args.recovery_debug:
        review_video(args, report, status, drs)
    if drs is None:
        estimate = report["estimate"]
        if "curves_3d" in estimate:
            if skip_estimated_3d:
                print(f"[Estimated 3D skipped] {report['estimated_3d_skipped']}")
            else:
                path = Path(args.out_dir) / f"{args.prefix}_estimated_3d.mp4"
                render_broadcast_drs_video(frames, cal, timing, estimate, path, out_width=args.width)
                print(f"[Estimated 3D] {path}")
        else:
            review_video(args, report, status, estimate=True)
        print(f"[Estimated only] No verdict. Original fit rejected: {report['failure']}")
        return
    render_broadcast_drs_video(frames, cal, timing, drs, mp4_path, pad_info=pad_info, out_width=args.width)
    if args.extras:
        from drs_core.renderer import render_diagnostics_figure, render_3d_studio_html
        render_diagnostics_figure(frames, cal, drs, png_path, pad_info=pad_info)
        render_3d_studio_html(drs, cal, html_path)
        print(f"Diagnostics   : {png_path}, {html_path}")

    elapsed = time.time() - t0
    print(f"\n=== CRICDRS POC COMPLETE ({elapsed:.1f}s) ===")
    print(f"Inliers       : {drs['n_pre_inliers']} pre + {drs['n_post_inliers']} post | RMSE={drs['rmse_px']:.2f} px (max={drs['max_err_px']:.2f} px)")
    print(f"Speed         : Release {drs['release_speed_kmh']:.1f} km/h -> Arrival {drs['arrival_speed_kmh']:.1f} km/h")
    print(f"Bounce        : X={drs['r_bounce'][0]:+.3f} m, Y={drs['r_bounce'][1]:.2f} m ({drs['bounce_dist_from_stumps_m']:.2f} m from stumps)")
    label = "Impact" if drs["impact_source"] == "reviewed_frame" else "Track end"
    print(f"{label:14}: f={drs['impact_frame']}, X={drs['r_impact'][0]:+.3f} m, Y={drs['r_impact'][1]:.2f} m, Z={drs['r_impact'][2]:.2f} m ({drs['impact_dist_from_stumps_m']:.2f} m from stumps)")
    print(f"At Stumps     : X={drs['r_stumps'][0]:+.3f} m, Z={drs['r_stumps'][2]:.3f} m | Seam={drs['seam_deviation_deg']:+.2f} deg | COR={drs['cor_z']:.2f}")
    print(f"Uncertainty   : sigma_X={drs['uncertainty']['stumps_sigma_x_m']*100:.1f} cm, sigma_Z={drs['uncertainty']['stumps_sigma_z_m']*100:.1f} cm")
    print(f"Hit Prob      : Hitting={drs['uncertainty']['prob_hitting_pct']:.1f}%, Clipping={drs['uncertainty']['prob_clipping_pct']:.1f}%")
    print(f"MODEL ESTIMATE ({drs['batter_hand']}, {drs['impact_source']}) : {drs['verdict']}")
    print(f"Outputs       : {mp4_path}, {json_path}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InferenceError as exc:
        raise SystemExit(str(exc))
