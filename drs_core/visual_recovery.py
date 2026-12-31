"""Image-space association and bounded zoom searches, independent of the 3D verdict."""
import numpy as np

from .elevated import plane_map, stabilize
from .flight_recovery import _map, _search, _xy, continuous
from .physics_drs import DETECTOR_SOURCES, MAX_OBSERVATION_GAP
from .visual_flight import visual_flight


def record_visual(track, report, timing=None, cal=None):
    lead, post = track["incoming"], track["outgoing"]
    if not lead:
        return
    count = len(post)
    status = ("incoming only" if not count else "partial rebound" if count == 1 else
              "tentative rebound" if count == 2 else "observed rebound")
    turn = track.get("bounce_frame")
    report["visual"] = dict(
        basis="2D only", status=status, incoming=len(lead), outgoing=count,
        bounce_frame=int(turn) if turn is not None else None,
        points=[dict(frame=int(p["frame"]), u=float(p["u"]), v=float(p["v"]),
                     source=p["source"], confidence=float(p["conf"])) for p in lead + post])
    if timing is not None and cal is not None:
        from .trajectory_2d import build_trajectory
        report["trajectory_2d"] = build_trajectory(
            report["visual"], timing, cal["W"], cal["H"])


def _incoming_gap_brackets(lead, timing, cal=None, window=None):
    """Return unsearched non-dup frames inside incoming gaps > MAX_OBSERVATION_GAP."""
    if len(lead) < 2:
        return [], {}
    if cal is not None and cal.get("alignment_only"):
        return [], {}
    times = timing["t_true"]
    is_dup = timing.get("is_dup")
    lo = int(window[0]) if window else 0
    hi = min(len(times) - 1, int(window[1])) if window else len(times) - 1
    frames = []
    brackets = {}
    for a, b in zip(lead, lead[1:]):
        fa, fb = int(a["frame"]), int(b["frame"])
        if fa < 0 or fb >= len(times) or fb <= fa:
            continue
        if float(times[fb] - times[fa]) <= MAX_OBSERVATION_GAP + 1e-6:
            continue
        if cal is not None and not continuous(cal, fa, fb):
            continue
        start = max(fa + 1, lo)
        end = min(fb, hi + 1)
        for i in range(start, end):
            if is_dup is not None and is_dup[i]:
                continue
            if float(times[fa]) < float(times[i]) < float(times[fb]):
                frames.append(i)
                brackets[i] = (a, b)
    return frames, brackets


def _interpolate_bracket(a, b, ti, i, t, cal):
    """Interpolate a crop center between two detections, compensating camera motion."""
    ta, tb = float(t[int(a["frame"])]), float(t[int(b["frame"])])
    alpha = (ti - ta) / (tb - ta) if tb > ta else 0.5
    if cal is not None and "rvecs" in cal and "tvecs" in cal and "K" in cal:
        xy, ref = stabilize([a, b], cal)
        if xy is not None:
            return _map(xy[0] + alpha * (xy[1] - xy[0]), ref, plane_map(cal, i))
    return (1.0 - alpha) * _xy(a) + alpha * _xy(b)


def needs_zoom(track, timing, cal=None, window=None):
    """Trigger zoomed turn search for short departures, incoming/outgoing gaps, or early drop-offs."""
    outgoing = track["outgoing"]
    if len(outgoing) < 3:
        return True
    if not track["incoming"]:
        return False
    in_gaps, _ = _incoming_gap_brackets(track["incoming"], timing, cal=cal, window=window)
    if in_gaps:
        return True
    times = timing["t_true"]
    anchor = times[track["incoming"][-1]["frame"]]
    previous = anchor
    for p in outgoing:
        t = times[p["frame"]]
        if t - previous > MAX_OBSERVATION_GAP + 1e-6:
            return previous - anchor < .28
        previous = t
    # If the outgoing track stopped shortly after the bounce while camera
    # poses remain continuous, look ahead to bridge late post-bounce frames.
    if cal is not None and not cal.get("alignment_only"):
        last_seen = int(outgoing[-1]["frame"])
        elapsed = float(times[last_seen] - anchor)
        if elapsed < .35:
            is_dup = timing.get("is_dup")
            valid = cal.get("valid_pose")
            end = min(len(times) - 1, int(window[1])) if window else len(times) - 1
            if valid is not None and end < len(valid):
                non_dup_ahead = 0
                for i in range(last_seen + 1, end + 1):
                    if float(times[i] - anchor) > .45:
                        break
                    if not continuous(cal, last_seen, i):
                        break
                    if is_dup is None or not is_dup[i]:
                        non_dup_ahead += 1
                        if non_dup_ahead >= 2:
                            return True
    return False


def _merge_zoom_hit(row, hit, min_sep):
    """Insert hit or upgrade a weaker/non-detector entry at the same spot."""
    pos = _xy(hit)
    for idx, existing in enumerate(row):
        if np.linalg.norm(pos - _xy(existing)) <= min_sep:
            ex_det = existing.get("source") in DETECTOR_SOURCES
            if (not ex_det) or (hit.get("conf", 0.0) > existing.get("conf", 0.0)):
                row[idx] = hit
                return True
            return False
    row.append(hit)
    return True


def _plan_zoom_frames(lead, outgoing, timing, cal, last, max_search, window=None):
    """Prioritize incoming/outgoing gaps near the turn, then early-termination frames."""
    t = timing["t_true"]
    is_dup = timing["is_dup"]
    lead_last = lead[-1]
    k = int(lead_last["frame"])
    anchor_t = float(t[k])
    existing_out = {int(p["frame"]) for p in outgoing}
    incoming_gap_frames, brackets = _incoming_gap_brackets(lead, timing, cal=cal, window=window)
    gap_frames = []
    tail_frames = []
    max_frame = min(last, len(t) - 1)
    last_out = int(outgoing[-1]["frame"]) if outgoing else k
    for i in range(k + 1, max_frame + 1):
        elapsed = float(t[i] - anchor_t)
        if elapsed > .45 or not continuous(cal, k, i):
            break
        if is_dup[i] or elapsed <= 0:
            continue
        if i in existing_out:
            continue
        if not outgoing or i < last_out:
            gap_frames.append(i)
        else:
            tail_frames.append(i)
    return (incoming_gap_frames + gap_frames + tail_frames)[:max_search], brackets


def _predict_centers(i, low, speed, outgoing, t, size, cal, bracket=None):
    """Predict zoomed crop center(s) from bracketing detections or outgoing arc."""
    if bracket is not None:
        a, b = bracket
        return [_interpolate_bracket(a, b, float(t[i]), i, t, cal)]
    elapsed = float(t[i] - t[int(low["frame"])])
    if len(outgoing) >= 2:
        ti = float(t[i])
        before = [p for p in outgoing if int(p["frame"]) < i]
        after = [p for p in outgoing if int(p["frame"]) > i]
        # Internal gap: interpolate between bracketing real detections.
        if before and after:
            a, b = before[-1], after[0]
            ta, tb = float(t[int(a["frame"])]), float(t[int(b["frame"])])
            if tb > ta:
                return [_interpolate_bracket(a, b, ti, i, t, cal)]
        # Early termination: extrapolate gently from the latest outgoing leg.
        if len(before) >= 2:
            a, b = before[-2], before[-1]
            dt_out = float(t[int(b["frame"])] - t[int(a["frame"])])
            if dt_out > 0:
                v_out = (_xy(b) - _xy(a)) / dt_out
                step = ti - float(t[int(b["frame"])])
                return [_xy(b) + step * v_out]
    centers = [
        _xy(low) + elapsed * speed * [.8, -.72],
        _xy(low) + elapsed * speed * [.85, .8],
    ]
    out = []
    for j, c in enumerate(centers):
        if j and np.linalg.norm(c - centers[0]) < max(36., 5 * size):
            continue
        if 0 <= c[0] < cal["W"] and 0 <= c[1] < cal["H"]:
            out.append(c)
    return out


def zoom_turn(frames, cal, timing, first, perc, track, report, window=None):
    """Search missing post-bounce gaps and early drop-offs. Only detector hits can join."""
    lead = track["incoming"]
    if len(lead) < 5 or perc is None or cal.get("alignment_only"):
        return track
    t = timing["t_true"]
    low = lead[-1]
    k = int(low["frame"])
    start = lead[-3]
    dt = float(t[k] - t[int(start["frame"])])
    if dt <= 0 or not continuous(cal, int(start["frame"]), k):
        return track
    speed = (_xy(low) - _xy(start)) / dt
    if speed[1] <= 0:
        return track
    size = float(np.clip(np.median([min(p.get("bw", 8), p.get("bh", 8))
                                   for p in lead[-3:]]), 4, 18))
    outgoing = list(track.get("outgoing", ()))
    fps = float(timing.get("effective_fps") or 30.0)
    max_search = min(14, max(8, round(0.35 * fps)))
    last = min(len(frames) - 1, int(window[1])) if window else len(frames) - 1
    targets, brackets = _plan_zoom_frames(lead, outgoing, timing, cal, last, max_search, window=window)

    # Align both searches on source pixels. Do not mutate first.
    enlarged = {f: list(row) for f, row in first.items()}
    searched = 0
    added_hits = 0
    for i in targets:
        centers = [c for c in _predict_centers(i, low, speed, outgoing, t, size, cal, bracket=brackets.get(i))
                   if 0 <= c[0] < cal["W"] and 0 <= c[1] < cal["H"]]
        if not centers:
            continue
        searched += 1
        frame_det_found = False
        motion_centers = []
        for center in centers:
            hits = _search(frames, cal, timing, perc, i, center, size, report, refine=False)
            for p in hits:
                if p["source"] in DETECTOR_SOURCES and p["conf"] >= .08:
                    row = enlarged.setdefault(i, [])
                    if _merge_zoom_hit(row, p, .5 * size):
                        added_hits += 1
                    frame_det_found = True
                elif p["source"] == "recovery_motion":
                    motion_centers.append(_xy(p))
        # Recheck one localized motion blob with a tighter magnified crop when
        # the coarse search missed a detector confirmation.
        if not frame_det_found and motion_centers:
            mc = motion_centers[0]
            if 0 <= mc[0] < cal["W"] and 0 <= mc[1] < cal["H"]:
                hits = _search(frames, cal, timing, perc, i, mc, size, report, refine=True)
                for p in hits:
                    if p["source"] in DETECTOR_SOURCES and p["conf"] >= .08:
                        row = enlarged.setdefault(i, [])
                        if _merge_zoom_hit(row, p, .5 * size):
                            added_hits += 1
    report["visual_zoom_frames"] = searched
    report["visual_zoom_added"] = added_hits
    if not searched:
        return track
    revised = visual_flight(enlarged, timing)
    # A different moving object must not displace the original approach.
    original = {p["frame"]: _xy(p) for p in lead}
    shared = sum(p["frame"] in original and np.linalg.norm(original[p["frame"]] - _xy(p)) <= 5
                 for p in revised["incoming"])
    if shared < .75 * len(lead):
        return track
    if outgoing and not revised["outgoing"]:
        return track
    old_total = len(lead) + len(outgoing)
    new_total = len(revised["incoming"]) + len(revised["outgoing"])
    if new_total <= old_total:
        return track
    record_visual(revised, report, timing, cal)
    return revised


def record_replay_estimate(report, fps, frame_count):
    """Run the 2D replay estimator strictly for unverified display/export.

    Never mutates ``report["visual"]``, ``report["trajectory_2d"]``, or any
    3D/LBW solver input.
    """
    visual = report.get("visual")
    if not visual or not visual.get("points"):
        return None
    from .replay_estimate import estimate_replay
    est = estimate_replay(visual["points"], fps, frame_count)
    report["replay_estimate"] = est
    return est
