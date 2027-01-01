"""Conservative retries for missing camera poses. Never use the ball as a landmark."""
from pathlib import Path

import cv2
import numpy as np

from .metrology import StumpMetrology, TrackingUnavailable, transport
from .creases import detect_ends, solve_ends


def _baseline(met, frames, fps, fallback, mode, report, landmarks, cache):
    """Keep successful initial calibrations unchanged. Densify only on failure."""
    try:
        cal = met.calibrate_video(frames, fit_k1=False, fallback_model=fallback, fps=fps,
                                  landmarks="creases" if landmarks == "creases" else "stumps", _cache=cache)
    except TrackingUnavailable as exc:
        if mode == "off" or len(frames) < 3:
            raise
        report["initial_failure"] = str(exc)
        report["dense_calibration"] = True
        # Retry between the original keyframes. The normal model consensus,
        # physical camera limits and two-end visibility tests still apply.
        print("[Recovery] Retrying wicket calibration at higher sampling density", flush=True)
        cal = met.calibrate_video(frames, keyframe_step=1 if mode == "aggressive" else 2,
                                  fit_k1=False, fallback_model=fallback, fps=fps, landmarks=landmarks,
                                  recover_sparse=True, _cache=cache)
    return cal


def _prefer_partial(baseline, mixed):
    if mixed["alignment_only"]:
        return False
    if baseline.get("alignment_only"):
        return True
    from .camera_repair import implausible_focal
    base_bad, mix_bad = implausible_focal(baseline), implausible_focal(mixed)
    if base_bad != mix_bad:
        return base_bad
    coverage_gain = mixed["valid_pose"].sum() - baseline["valid_pose"].sum()
    return coverage_gain > 0 or (coverage_gain == 0 and
                                 mixed["median_rmse_px"] < baseline["median_rmse_px"])


def calibrate(met, frames, fps, fallback, mode, report, landmarks="auto", *, cache=None):
    """Keep complete solutions and try the full clip for missing or weak coverage."""
    cache = {} if cache is None else cache
    cal = None
    if landmarks != "mixed":
        try:
            cal = _baseline(met, frames, fps, fallback, mode, report, landmarks, cache)
        except TrackingUnavailable as exc:
            if mode == "off":
                raise
            report["baseline_failure"] = str(exc)
    from .landmarks import quality_report
    if cal is not None:
        if not isinstance(cal, dict):
            return cal
        cal["quality"] = quality_report(cal)
    from .camera_repair import implausible_focal
    incomplete = (cal is None or np.mean(cal["valid_pose"]) < .90 or
                  cal["median_rmse_px"] > 5. or cal.get("alignment_only") or implausible_focal(cal))
    if landmarks == "mixed" or (mode != "off" and incomplete):
        print("[Calibration] Checking individual landmarks across the full clip", flush=True)
        try:
            mixed = met.calibrate_partial(frames, fps, fallback, landmarks, cache)
        except TrackingUnavailable as exc:
            if cal is None:
                raise
            report["partial_failure"] = str(exc)
        else:
            if cal is None or _prefer_partial(cal, mixed):
                cal = mixed
                report["partial_recovery"] = True
    if "quality" not in cal:
        cal["quality"] = quality_report(cal)
    report["calibration_quality"] = cal["quality"]
    cal["landmark_mode"] = landmarks
    report["tracked_from"] = cal.get("tracked_from", {})
    report["sparse_calibration"] = cal.get("sparse_calibration", False)
    report["measured_frames"] = sorted(cal["keyframes"])
    report["motion_breaks"] = cal.get("motion_breaks", [])
    if report["tracked_from"]:
        print(f"[Calibration] {len(report['measured_frames'])} measured frames, "
              f"{len(report['tracked_from'])} verified by background tracking", flush=True)
    sources = {str(i):k["sources"] for i,k in cal["keyframes"].items() if "sources" in k}
    report["landmark_sources"] = sources
    sources = {i: labels for i, labels in sources.items()
               if any(s != "stumps" for s in labels.values())}
    if sources:
        report["crease_keyframes"] = sources
        print(f"[Calibration] Used crease landmarks on {len(sources)} keyframes", flush=True)
    return cal


def alternate_view(met, frames, fps, cal, fallback, mode, report, landmarks, cache, *, pose=None):
    """After a failed delivery, independently solve an unmeasured camera view.

    Reuse raw landmark detections, never intrinsics or poses from another
    shot. Keep the original frame numbers for timing and ball inference.
    """
    breaks = cal.get("motion_breaks", [])
    if not breaks:
        return None
    edges = [0, *breaks, len(frames)]
    from dataclasses import replace
    from .camera_repair import implausible_focal
    weak = cal.get("alignment_only") or implausible_focal(cal)
    spans = [(a, b) for a, b in zip(edges, edges[1:])
             if b-a >= max(12, round(.6*fps)) and (weak or not np.any(cal["valid_pose"][a:b]))]
    if not spans:
        return None
    # Try completely unmeasured spans before retrying a weakly measured one,
    # preferring the longest candidate in each group.
    spans.sort(key=lambda ab: (bool(np.any(cal["valid_pose"][ab[0]:ab[1]])), -(ab[1]-ab[0])))
    had_initial = "initial_failure" in report
    initial_failure = report.get("initial_failure")
    old_region = getattr(met, "batter_region", None) if met is not None else None
    other = start = stop = trial = win_region = None
    succeeded = False
    try:
        for cand_start, cand_stop in spans:
            if met is not None:
                if pose is not None and frames[0].shape[0] > frames[0].shape[1]:
                    from .active_pitch import batter_region
                    cand_region = batter_region(frames[cand_start:cand_stop], pose)
                else:
                    cand_region = None
                met.batter_region = cand_region
            else:
                cand_region = None
            local = {"motion": [None, *cal["frame_motion"][cand_start+1:cand_stop]]}
            # Cached heatmaps are masked by the original batter_region; only
            # reuse them when the alternate span has the exact same region.
            if cand_region == old_region:
                for key, value in cache.items():
                    if isinstance(key, tuple) and cand_start <= key[1] < cand_stop:
                        local[key[0], key[1]-cand_start] = value
            attempt_report = dict(report)
            print(f"[Recovery] Measuring independent view {cand_start}..{cand_stop-1}", flush=True)
            try:
                candidate = calibrate(met, frames[cand_start:cand_stop], fps, fallback, mode,
                                      attempt_report, landmarks, cache=local)
            except TrackingUnavailable:
                continue
            if (candidate.get("alignment_only") or implausible_focal(candidate)
                    or len(candidate["keyframes"]) < 2
                    or np.count_nonzero(candidate["valid_pose"]) < max(8, round(.3*fps))):
                continue
            other, start, stop, trial, win_region = candidate, cand_start, cand_stop, attempt_report, cand_region
            succeeded = True
            break
    finally:
        if met is not None:
            met.batter_region = win_region if succeeded else old_region
    if other is None:
        return None
    report.clear()
    report.update(trial)
    if had_initial:
        report["initial_failure"] = initial_failure
    if met is not None and pose is not None and frames[0].shape[0] > frames[0].shape[1]:
        report["batter_region"] = win_region
    for key in ("rvecs", "tvecs"):
        other[key] = np.pad(other[key], ((start, len(frames)-stop), (0, 0)), mode="edge")
    other["valid_pose"] = np.pad(other["valid_pose"], (start, len(frames)-stop))
    other["frame_motion"] = cal["frame_motion"]
    other["n_frames"] = len(frames)
    other["motion_breaks"] = report["motion_breaks"] = breaks
    for key in ("valid_frame_span", "fallback_frames", "rejected_frames"):
        other[key] = [start+i for i in other[key]]
    other["keyframes"] = {i+start: k for i, k in other["keyframes"].items()}
    for i, k in other["keyframes"].items():
        k["frame"] = i
        for mark in k.get("landmarks", []):
            mark["frames"] = [j+start for j in mark["frames"]]
        if "observations" in k:
            k["observations"] = {
                oid: replace(obs, frames=tuple(j+start for j in obs.frames))
                for oid, obs in k["observations"].items()
            }
    report["measured_frames"] = sorted(other["keyframes"])
    other["tracked_from"] = report["tracked_from"] = {
        i+start: j+start for i, j in other["tracked_from"].items()}
    for key in ("landmark_sources", "crease_keyframes"):
        if key in report:
            report[key] = {str(int(i)+start): v for i, v in report[key].items()}
    other["quality"]["coverage"] = float(np.mean(other["valid_pose"]))
    report["independent_view"] = [start, stop-1]
    return other


def project(cal, world, i):
    return cv2.projectPoints(world, cal["rvecs"][i], cal["tvecs"][i],
                             cal["K"], cal["dist"])[0][:, 0]


def consistent(a, b, tolerance):
    return bool(np.isfinite(a).all() and np.isfinite(b).all()
                and np.max(np.linalg.norm(a-b, axis=1)) <= tolerance)


def bridge(cal, world, left, right, fps):
    """Validate a short interpolated gap in both directions before committing it."""
    if right-left < 2 or (right-left)/fps > .16:
        return []
    p, q = project(cal, world, left), project(cal, world, right)
    tolerance = max(3., .004 * max(cal["W"], cal["H"]))
    staged = []
    for i in range(left+1, right):
        a = transport(p, cal["frame_motion"], left, i)
        b = transport(q, cal["frame_motion"], right, i)
        if a is None or b is None or not consistent(a, b, tolerance):
            return []
        t = (i-left)/(right-left)
        rv, tv = [(1-t)*cal[k][left] + t*cal[k][right] for k in ("rvecs", "tvecs")]
        reproj = cv2.projectPoints(world, rv, tv, cal["K"], cal["dist"])[0][:, 0]
        if not (consistent(a, reproj, tolerance) and consistent(b, reproj, tolerance)):
            return []
        staged.append((i, rv, tv))
    for i, rv, tv in staged:
        cal["rvecs"][i], cal["tvecs"][i] = rv, tv
        cal["valid_pose"][i] = True
    return [i for i, _, _ in staged]


def repair_poses(met, frames, cal, fps, lo, hi, fallback, report):
    """Retry raw keypoints at fixed intrinsics, then bridge verified interior gaps."""
    lo, hi = max(0, lo), min(len(frames)-1, hi)
    ids = np.flatnonzero(cal["valid_pose"])
    missing = [i for i in range(lo, hi+1) if not cal["valid_pose"][i]]
    if not missing or not len(ids):
        return []
    alt = Path(fallback) if fallback else met.model_path.with_name("calibrationLarge.tflite")
    models = [met]
    if alt.is_file() and alt.resolve() != met.model_path.resolve():
        models.insert(0, StumpMetrology(str(alt), met.pitch_length_m))
        models[0].batter_region = met.batter_region
    world = met.world_pts
    found = {}
    for i in missing:
        # Never extend a pose indefinitely from successive guessed poses.
        nearest = int(ids[np.argmin(abs(ids-i))])
        if abs(nearest-i) > max(2, round(.20*fps)):
            continue
        prior = transport(project(cal, world, nearest), cal["frame_motion"], nearest, i)
        if prior is None:
            continue
        mode = cal.get("landmark_mode", "stumps")
        corners = None
        for model in models:
            pts, conf = model.detect_keypoints(frames[i])
            try:
                sol = met.solve_camera(pts, conf, cal["W"], cal["H"],
                                       locked_f=cal["f_locked"], locked_k1=0., fit_k1=False)
            except (ValueError, RuntimeError, cv2.error):
                sol = None
            tolerance = max(6., .008*max(cal["W"], cal["H"]))
            if sol and (sol["rmse_px"] >= 9.5 or sol["median_err_px"] >= 4.5
                        or sol["n_far_hi"] < 3 or sol["n_near_hi"] < 3
                        or not consistent(sol["reproj_2d"], prior, tolerance)):
                sol = None
            if mode == "creases" or (not sol and mode in ("auto", "mixed")):
                if corners is None:
                    corners = detect_ends(frames[i],met.pitch_length_m)
                retry = solve_ends(frames[i].shape, met.pitch_length_m, corners, pts, conf,
                                   prefer=mode == "creases", locked_f=cal["f_locked"])
                if retry and consistent(retry["reproj_2d"], prior, tolerance):
                    sol = retry
            if sol is None:
                continue
            cal["rvecs"][i], cal["tvecs"][i] = sol["rvec"], sol["tvec"]
            cal["valid_pose"][i] = True
            found[i] = sol.get("sources",model.model_path.name)
            break
    supported = np.flatnonzero(cal["valid_pose"])
    for a, b in zip(supported, supported[1:]):
        if a+1 < lo or b-1 > hi or b <= a+1:
            continue
        for i in bridge(cal, world, int(a), int(b), fps):
            found[i] = "bidirectional_flow"
    valid = np.flatnonzero(cal["valid_pose"])
    cal["valid_frame_span"] = [int(valid[0]), int(valid[-1])]
    report.setdefault("pose_repairs", {}).update({str(i): kind for i, kind in found.items()})
    report["unsupported_frames"] = [i for i in missing if not cal["valid_pose"][i]]
    return sorted(found)

