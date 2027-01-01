"""Cross-check accepted tracks and retry deliveries the strict tracker declined."""
import copy

import numpy as np

from .metrology import TrackingUnavailable
from .whole_flight import whole_flight

# A rerun without the delivery cut-off can lock on to the ball after the shot.
# It must describe the same bounce as the whole-delivery fit.
AGREE_BOUNCE_M = 1.
AGREE_BOUNCE_S = .05


def _visual_points(report):
    return (report.get("visual") or {}).get("points") or []


def compare_bounce(track, report, cal, timing):
    """An independent estimate can flag disagreement but cannot replace a strict fit."""
    try:
        other, reason = whole_flight(_visual_points(report), cal, timing)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(status="declined", reason=str(exc))
    if other is None:
        return dict(status="declined", reason=reason)
    gap = abs(float(track["r_bounce"][1]) - other["r_bounce"][1])
    return dict(other["whole_flight"], r_bounce=other["r_bounce"],
                arrival_frame=other["arrival_frame"], difference_m=gap,
                review_required=gap > AGREE_BOUNCE_M)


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


def second_look(analyze, args, met, frames, cal, fps, timing, perc, solver, cands, window, report, error, clean):
    """Return (strict fit or None, pad, candidates). Raise the original error if all else fails."""
    log = report.setdefault("second_look", {})
    whole, reason = whole_flight(_visual_points(report), cal, timing)
    log["first_reason"] = reason
    if whole and report.get("delivery_window"):
        retry = copy.deepcopy(clean)
        options = copy.copy(args)
        options.no_delivery_window = True
        fit, pad, _ = _attempt(analyze, options, met, frames, cal, fps, timing, perc, solver, cands, window, retry)
        if fit is not None and _agrees(fit, whole):
            retry.setdefault("initial_failure", report.get("failure", "Delivery cut-off ended the track early"))
            retry["second_look"] = dict(log, result="without delivery cut-off")
            _replace(report, retry)
            return fit, pad, cands
    if whole is None and window is None and not args.reference_video and not report.get("lens"):
        from .camera_repair import bound_focal
        # All camera trials are private until the new detections support a delivery.
        trial = copy.deepcopy(cal)
        change = bound_focal(frames, trial, met.world_pts, met.detect_keypoints)
        if change:
            print(f"[Second look] Implausible phone zoom {change['original_px']:.0f}px re-solved at "
                  f"{change['bounded_px']:.0f}px", flush=True)
            # Search windows follow the camera, so every frame is searched again.
            found = perc.detect_pass1_topk(frames, trial, fps, conf_thresh=.04, top_k=5)
            retry = copy.deepcopy(clean)
            retry.update(focal_bounded=change, valid_frames=int(trial["valid_pose"].sum()),
                         median_rmse_px=trial["median_rmse_px"], candidate_frames=len(found))
            fit, pad, _ = _attempt(analyze, args, met, frames, trial, fps, timing, perc, solver, found, window, retry)
            whole, retry_reason = whole_flight(_visual_points(retry), trial, timing)
            retry["second_look"] = dict(log, second_reason=retry_reason)
            if whole:
                cal.update(trial)
                cands = found
                _replace(report, retry)
                if fit is not None and _agrees(fit, whole):
                    report.setdefault("initial_failure", "Implausible camera zoom")
                    report["second_look"]["result"] = "zoom repaired"
                    return fit, pad, cands
            else:
                log["zoom_repair"] = retry_reason
    incomplete_tail = (whole is not None and whole["whole_flight"]["status"] != "full"
                       and whole["outgoing_count"] == 0
                       and not cal["valid_pose"][whole["last_observation_frame"]+1:].all())
    if (whole is None or incomplete_tail) and not cal["valid_pose"].all() and window is None:
        from .camera_repair import extend_camera
        prev_whole, prev_reason = whole, reason
        trial = copy.deepcopy(cal)
        added = extend_camera(frames, trial, met.world_pts, met.detect_keypoints)
        if added:
            print(f"[Second look] Camera followed for {len(added)} more frames "
                  f"({added[0]}..{added[-1]})", flush=True)
            valid = trial["valid_pose"]
            ids = np.flatnonzero(valid)
            trial["valid_frame_span"] = [int(ids[0]), int(ids[-1])]
            search = np.zeros_like(valid)
            search[added] = True
            extra = perc.detect_pass1_topk(frames, dict(trial, valid_pose=search), fps, conf_thresh=.04, top_k=5)
            merged = dict(sorted({**cands, **extra}.items()))
            retry = copy.deepcopy(clean)
            retry.update(valid_frames=len(ids), candidate_frames=len(merged))
            fit, pad, _ = _attempt(analyze, args, met, frames, trial, fps, timing, perc, solver, merged, window, retry)
            whole, retry_reason = whole_flight(_visual_points(retry), trial, timing)
            retry["second_look"] = dict(log, camera_frames_added=len(added), second_reason=retry_reason)
            if whole and (prev_whole is None or whole["whole_flight"]["status"] == "full"
                          or whole["outgoing_count"] > prev_whole["outgoing_count"]):
                cal.update(trial)
                if fit is not None and _agrees(fit, whole):
                    retry.setdefault("initial_failure", report.get("failure", "Camera pose missing during the delivery"))
                    retry["second_look"]["result"] = "camera extended"
                    _replace(report, retry)
                    return fit, pad, merged
                _replace(report, retry)
                cands = merged
            elif prev_whole is not None:
                log.update(camera_frames_discarded=len(added), extend_reason=retry_reason)
                whole, reason = prev_whole, prev_reason
            else:
                log.update(camera_frames_added=len(added), second_reason=retry_reason)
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
