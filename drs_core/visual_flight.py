"""Independent 2D visual bounce detection and bidirectional ball tracking.

Given per-frame detector candidates and true frame timestamps, this module:
1. Suppresses persistent static background distractors without inventing points.
2. Finds the strongest long, smooth, moving descending path (incoming delivery).
3. Independently associates rising detections backward in time from later frames
   toward the incoming low point (falling back to 1-2 credible post-bounce
   observations when no longer rising track connects).

Every returned observation is an original dictionary from ``candidates``.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np

_STATIC_RADIUS_PX = 5.5
_STATIC_MIN_OTHER_FRAMES = 5
_STATIC_MIN_SPAN_SEC = 0.40

_MAX_GAP_SEC = 0.14
_SEED_MAX_GAP_SEC = 0.10
_POST_WINDOW_SEC = 0.60
_MIN_INCOMING_POINTS = 5
_MIN_INCOMING_DESCENT_PX = 35.0
_MIN_INCOMING_DURATION_SEC = 0.09
_MIN_CONF_KEEP = 0.02


def _finite_xy(point: dict[str, Any]) -> tuple[float, float] | None:
    try:
        u = float(point["u"])
        v = float(point["v"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def _pt_conf(point: dict[str, Any]) -> float:
    try:
        c = float(point.get("conf", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, c)) if math.isfinite(c) else 0.0


def _pt_sigma(point: dict[str, Any]) -> float:
    try:
        s = float(point.get("sigma", 2.0))
    except (TypeError, ValueError):
        return 2.0
    if not math.isfinite(s):
        return 2.0
    return max(0.5, min(6.0, s))


def _sanitize_candidates(
    candidates: dict[int, list[dict[str, Any]]],
    t_true: np.ndarray,
    is_dup: np.ndarray,
) -> dict[int, list[dict[str, Any]]]:
    """Filter out duplicate, out-of-range, non-finite, and ultra-low-conf points."""
    n = len(t_true)
    clean: dict[int, list[dict[str, Any]]] = {}
    for raw_frame, rows in candidates.items():
        try:
            frame = int(raw_frame)
        except (TypeError, ValueError):
            continue
        if frame < 0 or frame >= n or bool(is_dup[frame]):
            continue
        if not math.isfinite(float(t_true[frame])):
            continue
        kept = []
        for p in rows:
            if not isinstance(p, dict):
                continue
            if _finite_xy(p) is None:
                continue
            if _pt_conf(p) < _MIN_CONF_KEEP:
                continue
            kept.append(p)
        if kept:
            clean[frame] = kept
    return clean


def _reject_static_points(
    by_frame: dict[int, list[dict[str, Any]]],
    t_true: np.ndarray,
) -> dict[int, list[dict[str, Any]]]:
    """Remove detections belonging to persistent stationary clusters."""
    cell = _STATIC_RADIUS_PX
    grid: dict[tuple[int, int], list[tuple[int, float, float, float]]] = defaultdict(list)
    for frame, rows in by_frame.items():
        tf = float(t_true[frame])
        for p in rows:
            u, v = float(p["u"]), float(p["v"])
            key = (int(math.floor(u / cell)), int(math.floor(v / cell)))
            grid[key].append((frame, tf, u, v))

    r2 = _STATIC_RADIUS_PX * _STATIC_RADIUS_PX
    filtered: dict[int, list[dict[str, Any]]] = {}
    for frame, rows in by_frame.items():
        tf = float(t_true[frame])
        kept = []
        for p in rows:
            u, v = float(p["u"]), float(p["v"])
            gx = int(math.floor(u / cell))
            gy = int(math.floor(v / cell))
            other_frames: set[int] = set()
            t_min = tf
            t_max = tf
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = grid.get((gx + dx, gy + dy))
                    if not bucket:
                        continue
                    for oframe, ot, ou, ov in bucket:
                        if oframe == frame:
                            continue
                        du = ou - u
                        dv = ov - v
                        if du * du + dv * dv <= r2:
                            other_frames.add(oframe)
                            if ot < t_min:
                                t_min = ot
                            if ot > t_max:
                                t_max = ot
            is_static = (
                len(other_frames) >= _STATIC_MIN_OTHER_FRAMES
                and (t_max - t_min) >= _STATIC_MIN_SPAN_SEC
            )
            if not is_static:
                kept.append(p)
        if kept:
            filtered[frame] = kept
    return filtered


def _local_velocity(
    pts: list[dict[str, Any]],
    t_true: np.ndarray,
    window: int = 4,
) -> tuple[float, float, float, float, float]:
    """Return (u_ref, v_ref, t_ref, vx, vy) via weighted linear fit on tail points."""
    tail = pts[-window:]
    if len(tail) == 1:
        p = tail[0]
        return float(p["u"]), float(p["v"]), float(t_true[int(p["frame"])]), 0.0, 0.0
    if len(tail) == 2:
        p0, p1 = tail[0], tail[1]
        t0, t1 = float(t_true[int(p0["frame"])]), float(t_true[int(p1["frame"])])
        dt = t1 - t0
        if abs(dt) <= 1e-6:
            return float(p1["u"]), float(p1["v"]), t1, 0.0, 0.0
        vx = (float(p1["u"]) - float(p0["u"])) / dt
        vy = (float(p1["v"]) - float(p0["v"])) / dt
        return float(p1["u"]), float(p1["v"]), t1, vx, vy

    ts = np.array([float(t_true[int(p["frame"])]) for p in tail], dtype=float)
    us = np.array([float(p["u"]) for p in tail], dtype=float)
    vs = np.array([float(p["v"]) for p in tail], dtype=float)
    t_ref = ts[-1]
    dts = ts - t_ref
    # Slightly favor more recent observations for curved trajectories.
    weights = np.linspace(0.6, 1.0, len(tail))
    w_sum = float(weights.sum())
    t_mean = float((weights * dts).sum() / w_sum)
    u_mean = float((weights * us).sum() / w_sum)
    v_mean = float((weights * vs).sum() / w_sum)
    denom = float((weights * (dts - t_mean) ** 2).sum())
    if denom <= 1e-9:
        return u_mean, v_mean, t_ref, 0.0, 0.0
    vx = float((weights * (dts - t_mean) * (us - u_mean)).sum() / denom)
    vy = float((weights * (dts - t_mean) * (vs - v_mean)).sum() / denom)
    u_ref = u_mean - vx * t_mean
    v_ref = v_mean - vy * t_mean
    # Blend anchor toward the actual most recent point so small noise stays grounded.
    u_ref = 0.5 * u_ref + 0.5 * us[-1]
    v_ref = 0.5 * v_ref + 0.5 * vs[-1]
    return float(u_ref), float(v_ref), float(t_ref), vx, vy


def _smoothness_rms(pts: list[dict[str, Any]], t_true: np.ndarray) -> float:
    """Quadratic trajectory residual RMS in pixels (low for smooth ballistic arcs)."""
    if len(pts) < 4:
        return 0.0
    ts = np.array([float(t_true[int(p["frame"])]) for p in pts], dtype=float)
    t0 = ts[0]
    dt = ts - t0
    if dt[-1] <= 1e-6:
        return 0.0
    us = np.array([float(p["u"]) for p in pts], dtype=float)
    vs = np.array([float(p["v"]) for p in pts], dtype=float)
    deg = 2 if len(pts) >= 5 else 1
    A = np.vander(dt, N=deg + 1, increasing=True)
    cu, *_ = np.linalg.lstsq(A, us, rcond=None)
    cv, *_ = np.linalg.lstsq(A, vs, rcond=None)
    ru = us - A @ cu
    rv = vs - A @ cv
    return float(np.sqrt(np.mean(ru * ru + rv * rv)))


def _score_incoming_track(pts: list[dict[str, Any]], t_true: np.ndarray, gap_penalties: float) -> float:
    """Score a completed descending track."""
    n = len(pts)
    if n < _MIN_INCOMING_POINTS:
        return -1e9
    t0 = float(t_true[int(pts[0]["frame"])])
    t1 = float(t_true[int(pts[-1]["frame"])])
    dur = t1 - t0
    if dur < _MIN_INCOMING_DURATION_SEC:
        return -1e9
    net_dv = float(pts[-1]["v"]) - float(pts[0]["v"])
    if net_dv < _MIN_INCOMING_DESCENT_PX:
        return -1e9

    path_len = 0.0
    steps = []
    for a, b in zip(pts, pts[1:]):
        du = float(b["u"]) - float(a["u"])
        dv = float(b["v"]) - float(a["v"])
        dt = float(t_true[int(b["frame"])]) - float(t_true[int(a["frame"])])
        if dt <= 1e-6:
            continue
        path_len += math.hypot(du, dv)
        steps.append((du / dt, dv / dt))
    if not steps:
        return -1e9
    med_speed = float(np.median([math.hypot(vx, vy) for vx, vy in steps]))
    if med_speed < 45.0:
        return -1e9
    # Require meaningful downward component overall (reject near-horizontal pans).
    net_du = float(pts[-1]["u"]) - float(pts[0]["u"])
    if net_dv < 0.25 * abs(net_du):
        return -1e9

    rms = _smoothness_rms(pts, t_true)
    conf_sum = sum(_pt_conf(p) for p in pts)
    return (
        2.2 * n
        + 1.3 * conf_sum
        + 0.025 * min(net_dv, 400.0)
        + 0.008 * min(path_len, 500.0)
        - 0.35 * rms
        - 0.55 * gap_penalties
    )


def _find_incoming_tracks(
    by_frame: dict[int, list[dict[str, Any]]],
    t_true: np.ndarray,
    eff_dt: float,
    max_candidates: int = 8,
) -> list[tuple[float, list[dict[str, Any]]]]:
    """Forward multi-hypothesis tracking for long moving descending ball paths."""
    frames = sorted(by_frame.keys())
    if len(frames) < _MIN_INCOMING_POINTS:
        return []

    # Active tracks: dict with keys pts, score, last_t, last_frame, gaps
    active: list[dict[str, Any]] = []
    finished: list[tuple[float, list[dict[str, Any]]]] = []
    # Recent points to start new 2-point seeds: list of (frame, t, point)
    recent_seeds: list[tuple[int, float, dict[str, Any]]] = []

    def _retire(tr: dict[str, Any]) -> None:
        sc = _score_incoming_track(tr["pts"], t_true, tr["gaps"])
        if sc > -1e8:
            finished.append((sc, tr["pts"]))

    for frame in frames:
        t = float(t_true[frame])
        rows = by_frame[frame]

        # Retire tracks that timed out before this frame.
        still_active: list[dict[str, Any]] = []
        for tr in active:
            if t - tr["last_t"] > _MAX_GAP_SEC + 1e-6:
                _retire(tr)
            else:
                still_active.append(tr)
        active = still_active

        # Prune seed pool.
        recent_seeds = [s for s in recent_seeds if t - s[1] <= _SEED_MAX_GAP_SEC + 1e-6]

        new_tracks: list[dict[str, Any]] = []
        used_pairs: set[tuple[int, int]] = set()

        for tr in active:
            pts = tr["pts"]
            last_p = pts[-1]
            dt = t - tr["last_t"]
            if dt <= 1e-6:
                continue
            u_ref, v_ref, t_ref, vx, vy = _local_velocity(pts, t_true, window=4)
            pred_u = u_ref + vx * (t - t_ref)
            pred_v = v_ref + vy * (t - t_ref)
            pred_speed = math.hypot(vx, vy)
            # Track how many missed exposures this step spans.
            missed = max(0, int(round(dt / eff_dt)) - 1) if eff_dt > 1e-6 else 0

            matches: list[tuple[float, dict[str, Any], float]] = []
            for p in rows:
                pu, pv = float(p["u"]), float(p["v"])
                step_du = pu - float(last_p["u"])
                step_dv = pv - float(last_p["v"])
                # Strictly non-decreasing v on incoming descending arc so we stop at bounce.
                if step_dv < 0.0:
                    continue
                step_speed = math.hypot(step_du, step_dv) / dt
                if step_speed > 2600.0 or step_speed < 20.0:
                    continue
                if step_dv / dt < 15.0:
                    continue

                err = math.hypot(pu - pred_u, pv - pred_v)
                sigma_p = _pt_sigma(p)
                base_tol = 6.0 + 2.0 * sigma_p
                vel_unc = (220.0 if len(pts) == 2 else 130.0) * dt
                speed_unc = 0.22 * pred_speed * dt
                gate = min(38.0, base_tol + vel_unc + speed_unc)
                # Slightly allow downward gravity acceleration beyond linear prediction.
                if err > gate:
                    grav_err = math.hypot(pu - pred_u, max(0.0, pv - (pred_v + 12.0 * (dt / 0.0333))))
                    if not (pv >= pred_v and grav_err <= gate and err <= gate * 1.45):
                        continue

                # Direction and speed consistency with recent velocity.
                step_vx = step_du / dt
                step_vy = step_dv / dt
                if pred_speed > 1e-3:
                    cos_a = (step_vx * vx + step_vy * vy) / (step_speed * pred_speed)
                    min_cos = 0.62 if len(pts) == 2 else 0.72
                    if cos_a < min_cos:
                        continue
                    ratio = step_speed / pred_speed
                    if ratio < 0.35 or ratio > 2.6:
                        continue

                fit_score = (
                    1.0
                    + 0.7 * _pt_conf(p)
                    - 0.85 * (err / max(gate, 1.0))
                    - 0.45 * missed
                )
                matches.append((fit_score, p, float(missed)))

            if not matches:
                continue
            matches.sort(key=lambda item: -item[0])
            # Keep the track alive without extension if it might bridge a short gap/occlusion.
            if missed == 0 and len(matches) >= 1:
                new_tracks.append(tr)
            # Expand at most top 2 competing matches to survive close distractors.
            for rank, (fit_score, p, gap_add) in enumerate(matches[:2]):
                if rank == 1 and fit_score < matches[0][0] - 0.6:
                    continue
                used_pairs.add((id(last_p), id(p)))
                new_tracks.append(
                    {
                        "pts": pts + [p],
                        "score": tr["score"] + fit_score,
                        "last_t": t,
                        "last_frame": frame,
                        "gaps": tr["gaps"] + gap_add,
                    }
                )
                # Keep unextended version only if it was already added above.

        # Keep tracks that didn't match this frame alive until they time out.
        extended_ids = {id(tr["pts"][-2]) for tr in new_tracks if len(tr["pts"]) >= 2}
        # Only drop a track if it was superseded? No — preserve it if it can bridge a gap.
        next_active: list[dict[str, Any]] = []
        seen_tails: dict[tuple[int, int], dict[str, Any]] = {}

        # Merge previous unmatched tracks with newly extended tracks.
        for tr in active:
            if id(tr["pts"][-1]) not in extended_ids:
                next_active.append(tr)
            else:
                # Still allow bridging a 1-frame distractor only for longer tracks.
                if len(tr["pts"]) >= 3:
                    next_active.append(tr)

        for tr in new_tracks:
            if tr in active:
                continue
            pts = tr["pts"]
            if len(pts) >= 2:
                key = (id(pts[-2]), id(pts[-1]))
                prev = seen_tails.get(key)
                if prev is None or tr["score"] > prev["score"]:
                    seen_tails[key] = tr
            else:
                next_active.append(tr)
        next_active.extend(seen_tails.values())

        # Start new 2-point seed tracklets from recent_seeds -> rows.
        seed_tracks: list[dict[str, Any]] = []
        for sf, st, sp in recent_seeds:
            dt = t - st
            if dt <= 1e-6 or dt > _SEED_MAX_GAP_SEC + 1e-6:
                continue
            su, sv = float(sp["u"]), float(sp["v"])
            missed = max(0, int(round(dt / eff_dt)) - 1) if eff_dt > 1e-6 else 0
            for p in rows:
                if (id(sp), id(p)) in used_pairs:
                    continue
                pu, pv = float(p["u"]), float(p["v"])
                du = pu - su
                dv = pv - sv
                if dv <= 1.0:
                    continue
                speed = math.hypot(du, dv) / dt
                if not (45.0 <= speed <= 2500.0):
                    continue
                if abs(du) > 4.0 * dv:
                    continue
                sc = 1.0 + 0.5 * (_pt_conf(sp) + _pt_conf(p)) - 0.5 * missed
                seed_tracks.append(
                    {
                        "pts": [sp, p],
                        "score": sc,
                        "last_t": t,
                        "last_frame": frame,
                        "gaps": float(missed),
                    }
                )
        # Keep top seeds per frame to avoid blowup in dense clutter.
        if len(seed_tracks) > 40:
            seed_tracks.sort(key=lambda tr: -tr["score"])
            seed_tracks = seed_tracks[:40]
        next_active.extend(seed_tracks)

        # Deduplicate active tracks with identical last 2 points.
        dedup: dict[tuple[int, int], dict[str, Any]] = {}
        for tr in next_active:
            key = (id(tr["pts"][-2]), id(tr["pts"][-1]))
            prev = dedup.get(key)
            if prev is None or tr["score"] > prev["score"]:
                dedup[key] = tr
        active_list = list(dedup.values())

        # Cap active pool while keeping strong longer tracks and fresh seeds.
        if len(active_list) > 90:
            long_tr = [tr for tr in active_list if len(tr["pts"]) >= 3]
            short_tr = [tr for tr in active_list if len(tr["pts"]) < 3]
            long_tr.sort(key=lambda tr: -(tr["score"] + 0.4 * len(tr["pts"])))
            short_tr.sort(key=lambda tr: -tr["score"])
            active_list = long_tr[:55] + short_tr[:35]

        active = active_list
        for p in rows:
            recent_seeds.append((frame, t, p))

    for tr in active:
        _retire(tr)

    if not finished:
        return []

    finished.sort(key=lambda item: -item[0])

    # Keep diverse top tracks (avoid returning near-identical subsets of the same delivery).
    selected: list[tuple[float, list[dict[str, Any]]]] = []
    for sc, pts in finished:
        pt_ids = {(int(p["frame"]), id(p)) for p in pts}
        duplicate = False
        for _, kept in selected:
            kept_ids = {(int(p["frame"]), id(p)) for p in kept}
            overlap = len(pt_ids & kept_ids)
            if overlap >= 0.7 * min(len(pt_ids), len(kept_ids)):
                duplicate = True
                break
        if not duplicate:
            selected.append((sc, pts))
            if len(selected) >= max_candidates:
                break
    return selected


def _incoming_bounce_kinematics(
    inc: list[dict[str, Any]],
    t_true: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Return (u_b, v_b, t_b, vx_inc, vy_inc) estimated from the tail of incoming."""
    b = inc[-1]
    u_b, v_b = float(b["u"]), float(b["v"])
    t_b = float(t_true[int(b["frame"])])
    tail = inc[-4:]
    vxs, vys = [], []
    for p0, p1 in zip(tail, tail[1:]):
        dt = float(t_true[int(p1["frame"])]) - float(t_true[int(p0["frame"])])
        if dt <= 1e-6:
            continue
        vxs.append((float(p1["u"]) - float(p0["u"])) / dt)
        vys.append((float(p1["v"]) - float(p0["v"])) / dt)
    vx_inc = float(np.median(vxs)) if vxs else 0.0
    vy_inc = float(np.median(vys)) if vys else 150.0
    return u_b, v_b, t_b, vx_inc, max(60.0, vy_inc)


def _extrapolate_backward_to_bounce(
    out: list[dict[str, Any]],
    t_true: np.ndarray,
    t_b: float,
) -> tuple[float, float, float, float]:
    """Fit linear trend on the earliest points of ``out`` and extrapolate to ``t_b``."""
    head = out[: min(4, len(out))]
    ts = np.array([float(t_true[int(p["frame"])]) for p in head], dtype=float)
    us = np.array([float(p["u"]) for p in head], dtype=float)
    vs = np.array([float(p["v"]) for p in head], dtype=float)
    if len(head) == 1:
        return float(us[0]), float(vs[0]), 0.0, 0.0
    t0 = ts[0]
    dts = ts - t0
    if float(dts[-1] - dts[0]) <= 1e-6:
        return float(us[0]), float(vs[0]), 0.0, 0.0
    A = np.column_stack([np.ones_like(dts), dts])
    cu, *_ = np.linalg.lstsq(A, us, rcond=None)
    cv, *_ = np.linalg.lstsq(A, vs, rcond=None)
    dt_b = t_b - t0  # negative
    u_ext = float(cu[0] + cu[1] * dt_b)
    v_ext = float(cv[0] + cv[1] * dt_b)
    return u_ext, v_ext, float(cu[1]), float(cv[1])


def _trim_outgoing_tail(out: list[dict[str, Any]], t_true: np.ndarray) -> list[dict[str, Any]]:
    """Trim stray seed-end outliers on a rising track using prior local kinematics."""
    trimmed = list(out)
    while len(trimmed) >= 4:
        p = trimmed[-1]
        prev_pts = trimmed[:-1]
        u_ref, v_ref, t_ref, vx, vy = _local_velocity(prev_pts, t_true, window=4)
        t_p = float(t_true[int(p["frame"])])
        dt_tail = t_p - float(t_true[int(prev_pts[-1]["frame"])])
        if dt_tail <= 1e-6:
            break
        pred_u = u_ref + vx * (t_p - t_ref)
        pred_v = v_ref + vy * (t_p - t_ref)
        du_err = abs(float(p["u"]) - pred_u)
        dv_err = float(p["v"]) - pred_v  # > 0 is downward (expected gravity bend on rising arc)
        tol_u = 10.0 + 45.0 * dt_tail
        tol_v_up = 12.0 + 60.0 * dt_tail
        tol_v_down = 20.0 + 150.0 * dt_tail
        if du_err > tol_u or dv_err < -tol_v_up or dv_err > tol_v_down:
            trimmed.pop()
        else:
            break
    return trimmed


def _find_backward_outgoing(
    by_frame: dict[int, list[dict[str, Any]]],
    t_true: np.ndarray,
    eff_dt: float,
    inc: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    """Independently associate later rising ball detections backward toward ``inc[-1]``."""
    b = inc[-1]
    b_frame = int(b["frame"])
    u_b, v_b, t_b, vx_inc, vy_inc = _incoming_bounce_kinematics(inc, t_true)
    speed_inc = max(100.0, math.hypot(vx_inc, vy_inc))

    post_frames = sorted(
        f for f in by_frame.keys() if f > b_frame and 0.0 < float(t_true[f]) - t_b <= _POST_WINDOW_SEC + 1e-6
    )
    if not post_frames:
        return -1e9, []

    # Candidate points in the post-bounce window that are plausibly reachable from bounce.
    post_by_frame: dict[int, list[dict[str, Any]]] = {}
    for f in post_frames:
        dt_b = float(t_true[f]) - t_b
        max_dx = max(28.0, (abs(vx_inc) * 2.3 + 0.65 * speed_inc) * dt_b)
        max_up = max(30.0, (1.9 * vy_inc + 180.0) * dt_b)
        rows = []
        for p in by_frame[f]:
            pu, pv = float(p["u"]), float(p["v"])
            if abs(pu - u_b) > max_dx:
                continue
            # Allow a tiny flat turnaround only within the immediate post-bounce frames.
            if pv > v_b + (2.0 if dt_b <= 0.075 else -1.5):
                continue
            if (v_b - pv) > max_up:
                continue
            rows.append(p)
        if rows:
            post_by_frame[f] = rows

    if not post_by_frame:
        return -1e9, []

    # Walk backward from the latest post-bounce frames toward b_frame.
    rev_frames = sorted(post_by_frame.keys(), reverse=True)
    active: list[dict[str, Any]] = []  # pts stored latest -> earliest
    completed: list[list[dict[str, Any]]] = []
    recent_seeds: list[tuple[int, float, dict[str, Any]]] = []

    for frame in rev_frames:
        t = float(t_true[frame])
        rows = post_by_frame[frame]

        still_active: list[dict[str, Any]] = []
        for tr in active:
            if tr["last_t"] - t > _MAX_GAP_SEC + 1e-6:
                if len(tr["pts"]) >= 3:
                    completed.append(tr["pts"][::-1])
            else:
                still_active.append(tr)
        active = still_active
        recent_seeds = [s for s in recent_seeds if s[1] - t <= _MAX_GAP_SEC + 1e-6]

        new_tracks: list[dict[str, Any]] = []
        used_pairs: set[tuple[int, int]] = set()
        extended_last_ids: set[int] = set()

        for tr in active:
            pts = tr["pts"]  # latest -> earliest
            last_p = pts[-1]
            dt = tr["last_t"] - t  # positive (walking backward)
            if dt <= 1e-6:
                continue
            u_ref, v_ref, t_ref, vx_bw, vy_bw = _local_velocity(pts, t_true, window=4)
            pred_u = u_ref + vx_bw * (t - t_ref)
            pred_v = v_ref + vy_bw * (t - t_ref)
            pred_speed = math.hypot(vx_bw, vy_bw)
            missed = max(0, int(round(dt / eff_dt)) - 1) if eff_dt > 1e-6 else 0

            matches: list[tuple[float, dict[str, Any], float]] = []
            for p in rows:
                pu, pv = float(p["u"]), float(p["v"])
                # Walking backward in time along a rising ball: v increases (or flat by < 1px).
                step_du = pu - float(last_p["u"])
                step_dv = pv - float(last_p["v"])
                if step_dv < -1.0:
                    continue
                step_speed = math.hypot(step_du, step_dv) / dt
                if step_speed > max(1800.0, 2.2 * speed_inc + 250.0):
                    continue
                # Forward-in-time velocity must still be rising (or tiny flat near bounce).
                if step_dv / dt < -10.0:
                    continue

                err = math.hypot(pu - pred_u, pv - pred_v)
                sigma_p = _pt_sigma(p)
                base_tol = 6.5 + 2.0 * sigma_p
                vel_unc = (220.0 if len(pts) == 2 else 140.0) * dt
                speed_unc = 0.25 * pred_speed * dt
                gate = min(38.0, base_tol + vel_unc + speed_unc)

                # Gravity decelerates a rising ball forward in time, which means
                # walking backward the actual v can drop LOWER (larger v) than linear prediction.
                grav_margin = 16.0 * (dt / 0.0333)
                if err > gate:
                    grav_err = math.hypot(pu - pred_u, max(0.0, pv - (pred_v + grav_margin)))
                    if not (pv >= pred_v and grav_err <= gate and err <= gate + grav_margin):
                        continue

                if pred_speed > 1e-3 and step_speed > 1e-3:
                    # step_du/dt points backward in time; negate to compare with forward velocity (vx_bw, vy_bw).
                    cos_a = ((-step_du / dt) * vx_bw + (-step_dv / dt) * vy_bw) / (step_speed * pred_speed)
                    if cos_a < (0.60 if len(pts) == 2 else 0.70):
                        continue
                    ratio = step_speed / pred_speed
                    if ratio < 0.35 or ratio > 2.8:
                        continue

                fit_score = (
                    1.0
                    + 0.65 * _pt_conf(p)
                    - 0.8 * (err / max(gate, 1.0))
                    - 0.4 * missed
                )
                matches.append((fit_score, p, float(missed)))

            if not matches:
                continue
            matches.sort(key=lambda item: -item[0])
            extended_last_ids.add(id(last_p))
            for rank, (fit_score, p, gap_add) in enumerate(matches[:2]):
                if rank == 1 and fit_score < matches[0][0] - 0.55:
                    continue
                used_pairs.add((id(last_p), id(p)))
                new_tracks.append(
                    {
                        "pts": pts + [p],
                        "score": tr["score"] + fit_score,
                        "last_t": t,
                        "gaps": tr["gaps"] + gap_add,
                    }
                )
                # Also record prefix as a potential completed rising track once len >= 3.
                if len(pts) + 1 >= 3:
                    completed.append((pts + [p])[::-1])

        next_active: list[dict[str, Any]] = []
        for tr in active:
            if id(tr["pts"][-1]) not in extended_last_ids or len(tr["pts"]) >= 3:
                next_active.append(tr)
        next_active.extend(new_tracks)

        # Start new backward 2-point seeds from later rising pairs.
        seed_tracks: list[dict[str, Any]] = []
        for sf, st, sp in recent_seeds:
            if _pt_conf(sp) < 0.10:
                continue
            dt = st - t  # positive
            if dt <= 1e-6 or dt > _SEED_MAX_GAP_SEC + 1e-6:
                continue
            su, sv = float(sp["u"]), float(sp["v"])
            missed = max(0, int(round(dt / eff_dt)) - 1) if eff_dt > 1e-6 else 0
            for p in rows:
                if _pt_conf(p) < 0.10:
                    continue
                if (id(sp), id(p)) in used_pairs:
                    continue
                pu, pv = float(p["u"]), float(p["v"])
                du = pu - su
                dv = pv - sv  # positive when rising forward in time
                if dv <= 1.5:
                    continue
                speed = math.hypot(du, dv) / dt
                if speed > max(1800.0, 2.2 * speed_inc + 250.0) or speed < 35.0:
                    continue
                # Rising segment shouldn't be nearly horizontal.
                if dv < 0.22 * abs(du):
                    continue
                # Forward-in-time x velocity shouldn't violently reverse against clear angled delivery.
                vx_fwd = -du / dt
                if abs(vx_inc) > 100.0:
                    if vx_fwd * vx_inc < -0.45 * abs(vx_inc) * speed and abs(vx_fwd - vx_inc) > max(180.0, 1.3 * speed_inc):
                        continue
                sc = 1.0 + 0.5 * (_pt_conf(sp) + _pt_conf(p)) - 0.5 * missed
                seed_tracks.append(
                    {
                        "pts": [sp, p],
                        "score": sc,
                        "last_t": t,
                        "gaps": float(missed),
                    }
                )
        if len(seed_tracks) > 40:
            seed_tracks.sort(key=lambda tr: -tr["score"])
            seed_tracks = seed_tracks[:40]
        next_active.extend(seed_tracks)

        dedup: dict[tuple[int, int], dict[str, Any]] = {}
        for tr in next_active:
            key = (id(tr["pts"][-2]), id(tr["pts"][-1]))
            prev = dedup.get(key)
            if prev is None or tr["score"] > prev["score"]:
                dedup[key] = tr
        active = list(dedup.values())
        if len(active) > 80:
            active.sort(key=lambda tr: -(tr["score"] + 0.4 * len(tr["pts"])))
            active = active[:80]

        for p in rows:
            recent_seeds.append((frame, t, p))

    for tr in active:
        if len(tr["pts"]) >= 3:
            completed.append(tr["pts"][::-1])

    # Evaluate completed rising tracks (>= 3 pts) by backward intersection with bounce point.
    best_score = -1e9
    best_out: list[dict[str, Any]] = []
    seen_out: set[tuple[int, ...]] = set()
    for out in completed:
        out = _trim_outgoing_tail(out, t_true)
        if len(out) < 3:
            continue
        key = tuple(id(p) for p in out)
        if key in seen_out:
            continue
        seen_out.add(key)

        # Reject tracks anchored only on ultra-low-confidence noise points.
        if _pt_conf(out[-1]) < 0.10:
            continue
        if sum(1 for p in out if _pt_conf(p) >= 0.12) < 2:
            continue

        o0 = out[0]
        t0 = float(t_true[int(o0["frame"])])
        dt0 = t0 - t_b
        if not (0.0 < dt0 <= _MAX_GAP_SEC + 1e-6):
            continue
        # Must genuinely rise above bounce point.
        if float(out[-1]["v"]) >= v_b - 4.0:
            continue
        if float(o0["v"]) > v_b + 1.0:
            continue

        # Direct distance from bounce to first rising point.
        dist0 = math.hypot(float(o0["u"]) - u_b, float(o0["v"]) - v_b)
        max_dist0 = max(36.0, (1.85 * speed_inc + 220.0) * dt0)
        if dist0 > max_dist0:
            continue

        # Backward extrapolation from rising track back to bounce time t_b.
        u_ext, v_ext, vx_out, vy_out = _extrapolate_backward_to_bounce(out, t_true, t_b)
        if vy_out >= -15.0:
            continue
        # Ensure rising track isn't moving wildly opposite to incoming horizontal flow.
        if abs(vx_inc) > 100.0:
            speed_out = math.hypot(vx_out, vy_out)
            if vx_out * vx_inc < -0.40 * abs(vx_inc) * speed_out and abs(vx_out - vx_inc) > max(180.0, 1.3 * speed_inc):
                continue

        du_b = u_b - u_ext
        dv_b = v_b - v_ext  # > 0 means bounce is slightly below linear back-extrapolation (expected with gravity)
        tol_u = max(14.0, 15.0 + 160.0 * dt0 + 0.03 * speed_inc * dt0 * 30.0)
        tol_v_up = max(16.0, 18.0 + 140.0 * dt0)
        tol_v_down = max(24.0, 26.0 + 280.0 * dt0)
        if abs(du_b) > tol_u:
            continue
        if dv_b < -tol_v_up or dv_b > tol_v_down:
            continue

        # Vertical rebound speed plausibility.
        rise_speed = -vy_out
        if rise_speed > 2.2 * vy_inc + 200.0 or rise_speed < 0.08 * vy_inc:
            continue

        # Mild gravity-adjusted error at bounce.
        adj_dv = max(0.0, dv_b - 12.0 * (dt0 / 0.0333)) if dv_b > 0 else dv_b
        err_b = math.hypot(du_b, adj_dv)
        rms = _smoothness_rms(out, t_true)
        conf_sum = sum(_pt_conf(p) for p in out)
        total_gaps = 0.0
        for a, c in zip(out, out[1:]):
            dt_ac = float(t_true[int(c["frame"])]) - float(t_true[int(a["frame"])])
            if eff_dt > 1e-6:
                total_gaps += max(0.0, round(dt_ac / eff_dt) - 1.0)
        if eff_dt > 1e-6:
            total_gaps += max(0.0, round(dt0 / eff_dt) - 1.0)

        score = (
            2.4 * len(out)
            + 1.4 * conf_sum
            - 0.14 * err_b
            - 0.35 * rms
            - 0.65 * total_gaps
            - 0.08 * (dt0 / max(eff_dt, 1e-3))
        )
        if score > best_score:
            best_score = score
            best_out = out

    if best_out:
        return best_score, best_out

    # Fallback: credible 2-point post-bounce rising pair immediately after bounce.
    best_short_score = -1e9
    best_short: list[dict[str, Any]] = []

    near_frames = [f for f in post_frames if float(t_true[f]) - t_b <= 0.075 + 1e-6]
    for i, f0 in enumerate(near_frames):
        t0 = float(t_true[f0])
        dt0 = t0 - t_b
        for o0 in post_by_frame.get(f0, ()):
            u0, v0 = float(o0["u"]), float(o0["v"])
            c0 = _pt_conf(o0)
            if v0 > v_b + 1.0:
                continue
            pred_u0 = u_b + vx_inc * dt0
            tol_u0 = max(12.0, 120.0 * dt0 + 0.55 * abs(vx_inc) * dt0)
            if abs(u0 - pred_u0) > tol_u0:
                continue
            vy0 = (v_b - v0) / dt0
            if vy0 > 1.85 * vy_inc + 90.0:
                continue

            # Try credible 2-point pairs (o0, o1).
            for f1 in post_frames:
                if f1 <= f0:
                    continue
                t1 = float(t_true[f1])
                dt1 = t1 - t0
                if dt1 > 0.10 + 1e-6:
                    break
                for o1 in post_by_frame.get(f1, ()):
                    u1, v1 = float(o1["u"]), float(o1["v"])
                    c1 = _pt_conf(o1)
                    if c0 < 0.12 or c1 < 0.12 or (c0 + c1) < 0.35:
                        continue
                    if v1 >= v_b - 5.0 or v1 >= v0 - 3.0:
                        continue
                    vx1 = (u1 - u0) / dt1
                    vy1 = (v0 - v1) / dt1  # positive upward
                    if not (0.20 * vy_inc <= vy1 <= 1.85 * vy_inc + 90.0):
                        continue
                    if abs(vx1 - vx_inc) > max(140.0, 0.85 * abs(vx_inc) + 90.0):
                        continue
                    # If o0 already rose meaningfully, check directional continuity b->o0->o1.
                    if (v_b - v0) >= 4.0:
                        vx0 = (u0 - u_b) / dt0
                        if abs(vx1 - vx0) > max(150.0, 0.8 * math.hypot(vx1, vy1)):
                            continue
                    sc = 2.8 + 1.4 * (c0 + c1) - 0.08 * abs(u0 - pred_u0) - 0.03 * abs(vx1 - vx_inc) * dt1
                    if sc > best_short_score:
                        best_short_score = sc
                        best_short = [o0, o1]

            # Try single credible post-bounce observation (o0).
            if c0 >= 0.25 and dt0 <= 0.07 + 1e-6:
                if (v_b - v0) >= 3.0 and (0.25 * vy_inc <= vy0 <= 1.65 * vy_inc + 60.0):
                    tol_u_single = max(10.0, 110.0 * dt0 + 0.5 * abs(vx_inc) * dt0)
                    if abs(u0 - pred_u0) <= tol_u_single:
                        sc = 1.2 + 1.5 * c0 - 0.10 * abs(u0 - pred_u0)
                        if sc > best_short_score:
                            best_short_score = sc
                            best_short = [o0]

    if best_short:
        return best_short_score, best_short
    return -1e9, []


def visual_flight(
    candidates: dict[int, list[dict[str, Any]]],
    timing: dict[str, Any],
) -> dict[str, Any]:
    """Track incoming descending ball and independently associated rising post-bounce ball.

    Args:
        candidates: Mapping ``int(frame) -> list[dict(frame, u, v, conf, source, sigma)]``.
        timing: Mapping containing ``t_true`` (seconds array) and ``is_dup`` (bool array).

    Returns:
        Dict with keys:
        - ``incoming``: list of original point dicts in ascending frame order.
        - ``outgoing``: list of original point dicts strictly after ``incoming[-1]``.
        - ``bounce_frame``: ``int`` frame of ``incoming[-1]`` when a credible bounce
          reversal is found, else ``None``.
    """
    t_true = np.asarray(timing["t_true"], dtype=float)
    n = len(t_true)
    if n == 0 or not candidates:
        return {"incoming": [], "outgoing": [], "bounce_frame": None}
    raw_dup = timing.get("is_dup")
    is_dup = np.zeros(n, dtype=bool) if raw_dup is None else np.asarray(raw_dup, dtype=bool)

    valid_times = t_true[~is_dup & np.isfinite(t_true)]
    diffs = np.diff(valid_times)
    pos_diffs = diffs[diffs > 1e-6]
    eff_dt = float(np.median(pos_diffs)) if len(pos_diffs) else (1.0 / 30.0)

    clean = _sanitize_candidates(candidates, t_true, is_dup)
    if not clean:
        return {"incoming": [], "outgoing": [], "bounce_frame": None}

    dynamic = _reject_static_points(clean, t_true)
    incoming_options = _find_incoming_tracks(dynamic, t_true, eff_dt, max_candidates=8)
    if not incoming_options:
        return {"incoming": [], "outgoing": [], "bounce_frame": None}

    best_total = -1e9
    best_inc: list[dict[str, Any]] = []
    best_out: list[dict[str, Any]] = []

    # One delivery per clip. A long return after the shot can outscore the
    # delivery itself. Prefer the first substantial descent when paths are
    # disjoint, but don't let a brief hand movement suppress a later delivery.
    strong = [path for score, path in incoming_options
              if score >= .50 * incoming_options[0][0] and len(path) >= 6
              and path[-1]["v"] - path[0]["v"] >= 90
              and np.mean([_pt_conf(p) for p in path]) >= .35]
    first_end = min((path[-1]["frame"] for path in strong), default=None)
    for inc_score, inc in incoming_options:
        if first_end is not None and inc[0]["frame"] > first_end:
            continue
        out_score, out = _find_backward_outgoing(dynamic, t_true, eff_dt, inc)
        # If the final incoming point didn't connect, check one-frame tail trim for a strong >=3 post track.
        cand_inc = inc
        if not out and len(inc) >= _MIN_INCOMING_POINTS + 1:
            trim_score, trim_out = _find_backward_outgoing(dynamic, t_true, eff_dt, inc[:-1])
            if len(trim_out) >= 3 and trim_score > out_score:
                cand_inc = inc[:-1]
                out = trim_out
                out_score = trim_score

        bonus = (out_score + (6.0 if len(out) >= 3 else 1.5)) if out else 0.0
        total = inc_score + bonus
        if total > best_total:
            best_total = total
            best_inc = cand_inc
            best_out = out

    bounce_frame = int(best_inc[-1]["frame"]) if best_out else None
    return {
        "incoming": best_inc,
        "outgoing": best_out,
        "bounce_frame": bounce_frame,
    }
