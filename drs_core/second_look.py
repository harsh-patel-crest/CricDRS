"""Second attempts for a delivery the strict tracker declined.

An accepted strict track never reaches this module. Each step reuses the
normal detector and solvers; nothing here is specific to a video.
"""
import copy

from .metrology import TrackingUnavailable
from .whole_flight import whole_flight

# A rerun without the delivery cut-off can lock on to the ball after the shot.
# It must describe the same bounce as the whole-delivery fit.
AGREE_BOUNCE_M = 1.
AGREE_BOUNCE_S = .05


def _visual_points(report):
    return (report.get("visual") or {}).get("points") or []


def _agrees(fit, whole):
    return (abs(float(fit["r_bounce"][1])-whole["r_bounce"][1]) <= AGREE_BOUNCE_M
            and abs(float(fit["t_bounce_abs"])-whole["t_bounce_abs"]) <= AGREE_BOUNCE_S)


def _replace(report, new):
    # The inference record is shared with the live detector. Keep that object.
    shared = report.get("inference")
    report.clear()
    report.update(new)
    if shared is not None:
        report["inference"] = shared


def _attempt(analyze, args, met, frames, cal, fps, timing, perc, solver, cands, window, report):
    """Return a strict result, or None. The report always describes the attempt."""
    try:
        fit, pad = analyze(args, met, frames, cal, fps, timing, perc, solver, cands, window, report)
        return fit, pad, None
    except TrackingUnavailable as exc:
        report["failure"] = str(exc)
        return None, None, exc


def _accept(report, estimate):
    report["estimate"] = estimate
    report["image_turn_frame"] = estimate["image_turn_frame"]
    report.setdefault("failure", "Strict tracking declined")
    report["second_look"] = dict(report.get("second_look", {}), result="whole flight")


def second_look(analyze, args, met, frames, cal, fps, timing, perc, solver, cands, window, report, error):
    """Return (strict fit or None, pad, candidates). Raise the original error if all else fails."""
    clean = copy.deepcopy({k: v for k, v in report.items() if k in args._before_analysis})
    log = report.setdefault("second_look", {})
    whole, reason = whole_flight(_visual_points(report), cal, timing)
    log["first_reason"] = reason
    if whole and report.get("delivery_window"):
        retry = copy.deepcopy(clean)
        args.no_delivery_window = True
        fit, pad, _ = _attempt(analyze, args, met, frames, cal, fps, timing, perc, solver, cands, window, retry)
        args.no_delivery_window = False
        if fit is not None and _agrees(fit, whole):
            retry.setdefault("initial_failure", report.get("failure", "Delivery cut-off ended the track early"))
            retry["second_look"] = dict(log, result="without delivery cut-off")
            _replace(report, retry)
            return fit, pad, cands
    repaired = False
    if whole is None and window is None and not args.reference_video and not report.get("lens"):
        from .camera_repair import bound_focal
        before = dict(cal)
        change = bound_focal(frames, cal, met.world_pts, met.detect_keypoints)
        if change:
            print(f"[Second look] Implausible phone zoom {change['original_px']:.0f}px re-solved at "
                  f"{change['bounded_px']:.0f}px", flush=True)
            # Search windows follow the camera, so every frame is searched again.
            found = perc.detect_pass1_topk(frames, cal, fps, conf_thresh=.04, top_k=5)
            retry = copy.deepcopy(clean)
            retry.update(focal_bounded=change, valid_frames=int(cal["valid_pose"].sum()),
                         median_rmse_px=cal["median_rmse_px"])
            fit, pad, _ = _attempt(analyze, args, met, frames, cal, fps, timing, perc, solver, found, window, retry)
            whole, reason = whole_flight(_visual_points(retry), cal, timing)
            retry["second_look"] = dict(log, second_reason=reason)
            if whole:
                repaired = True
                cands = found
                _replace(report, retry)
                if fit is not None and _agrees(fit, whole):
                    report.setdefault("initial_failure", "Implausible camera zoom")
                    report["second_look"]["result"] = "zoom repaired"
                    return fit, pad, cands
            else:
                # The repair did not help. Leave the measured camera untouched.
                cal.clear()
                cal.update(before)
                log["zoom_repair"] = reason
    if whole is None and not repaired and not cal["valid_pose"].all() and window is None:
        from .camera_repair import extend_camera
        added = extend_camera(frames, cal, met.world_pts, met.detect_keypoints)
        if added:
            print(f"[Second look] Camera followed for {len(added)} more frames "
                  f"({added[0]}..{added[-1]})", flush=True)
            valid = cal["valid_pose"].copy()
            cal["valid_pose"][:] = False
            cal["valid_pose"][added] = True
            try:
                extra = perc.detect_pass1_topk(frames, cal, fps, conf_thresh=.04, top_k=5)
            finally:
                cal["valid_pose"][:] = valid
            merged = dict(sorted({**cands, **extra}.items()))
            retry = copy.deepcopy(clean)
            fit, pad, _ = _attempt(analyze, args, met, frames, cal, fps, timing, perc, solver, merged, window, retry)
            whole, reason = whole_flight(_visual_points(retry), cal, timing)
            retry["second_look"] = dict(log, camera_frames_added=len(added), second_reason=reason)
            # The new frames were needed, so a strict fit must also be a real delivery.
            if fit is not None and whole and _agrees(fit, whole):
                retry.setdefault("initial_failure", report.get("failure", "Camera pose missing during the delivery"))
                retry["second_look"]["result"] = "camera extended"
                _replace(report, retry)
                return fit, pad, merged
            if whole:
                _replace(report, retry)
                cands = merged
            else:
                log.update(camera_frames_added=len(added), second_reason=reason)
    if whole:
        _accept(report, whole)
        return None, None, cands
    log["result"] = "declined"
    # A path that cannot be a delivery must not be shown as an estimated one.
    if "estimate" in report and not reason.startswith("too few"):
        report.pop("estimate")
        report["failure"] = f"No believable delivery path: {reason}"
        raise TrackingUnavailable(report["failure"])
    if error is not None:
        raise error
    return None, None, cands
