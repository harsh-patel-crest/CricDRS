"""Conservative 2D replay estimator for cricket incoming observations.

Compares competing image-space hypotheses over ``recovery.visual.points``:
- ``rebound``: descending incoming arc followed by a supported rising leg
  with a plausible hinge and decisive improvement over a single smooth arc.
- ``no_bounce_candidate``: single gravity-consistent smooth arc with enough
  span, observations, confidence, and no competing reversal cue. Never asserts
  a confirmed full toss.
- ``insufficient_evidence``: too few points, too short, sparse/gappy, noisy,
  stalled, low confidence, or ambiguous turning cues.

Pure Python + NumPy. Image coordinates assume ``+u`` right and ``+v`` down,
so gravity produces non-negative vertical acceleration (``d^2v/dt^2 >= 0``).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# Input hygiene / timing bounds
_MIN_CONF_KEEP = 0.02
_MAX_GAP_SEC = 0.14
_MAX_GAP_FILL_FRAMES = 6

# Bounded post-track continuation
_MAX_CONT_SEC = 0.10
_MAX_CONT_FRAMES = 4

# No-bounce candidate gates
_MIN_NO_BOUNCE_POINTS = 7
_MIN_NO_BOUNCE_SPAN_SEC = 0.20
_MIN_NO_BOUNCE_MEAN_CONF = 0.12
_MIN_NO_BOUNCE_NET_DISP_PX = 45.0
_MIN_NO_BOUNCE_V_SPAN_PX = 35.0
_MIN_NO_BOUNCE_SPEED_PX_S = 45.0
_MAX_NO_BOUNCE_RMS_PX = 4.5
_MAX_NO_BOUNCE_ERR_PX = 9.0

# Rebound gates
_MIN_REBOUND_IN_POINTS = 4
_MIN_REBOUND_IN_DESCENT_PX = 25.0
_MIN_REBOUND_OUT_POINTS = 2
_MIN_REBOUND_OUT_RISE_2PT_PX = 10.0
_MIN_REBOUND_OUT_RISE_3PT_PX = 12.0
_MAX_REBOUND_LEG_RMS_PX = 5.0
_MAX_REBOUND_LEG_ERR_PX = 10.5
_MAX_JUNCTION_ERR_PX = 12.0
_MAX_JUNCTION_ERR_2PT_PX = 10.0
_MAX_TOTAL_REBOUND_RMS_PX = 4.8

# Mild tolerance for negative quadratic v'' caused by noise or lens distortion
# (never enough to absorb an actual bounce reversal).
_GRAVITY_NEG_TOL = 80.0


def _result(
    mode: str,
    reason: str,
    estimated: list[dict[str, Any]] | None = None,
    bounce_frame: int | None = None,
) -> dict[str, Any]:
    """Return a strictly JSON-safe output dictionary."""
    clean_est: list[dict[str, Any]] = []
    if estimated:
        for pt in estimated:
            u = float(pt["u"])
            v = float(pt["v"])
            if math.isfinite(u) and math.isfinite(v):
                clean_est.append({"frame": int(pt["frame"]), "u": u, "v": v})
    return {
        "mode": str(mode),
        "reason": str(reason),
        "estimated": clean_est,
        "bounce_frame": int(bounce_frame) if bounce_frame is not None else None,
    }


def _to_finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_int_frame(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    idx = int(round(f))
    if abs(f - idx) > 1e-6:
        return None
    return idx


def _clean_points(
    points: Any,
    frame_count: int,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Sanitize, deduplicate (highest confidence per frame), and sort observations.

    Returns ``(kept_points, all_valid_measured_frames)`` so that even low-conf
    valid-coordinate measured frames are never duplicated in ``estimated``.
    """
    if not points:
        return [], set()
    try:
        iterator = iter(points)
    except TypeError:
        return [], set()

    all_measured_frames: set[int] = set()
    best_by_frame: dict[int, dict[str, Any]] = {}

    for raw in iterator:
        if not isinstance(raw, dict):
            continue
        frame = _to_int_frame(raw.get("frame"))
        if frame is None or frame < 0 or frame >= frame_count:
            continue
        u = _to_finite_float(raw.get("u"))
        v = _to_finite_float(raw.get("v"))
        if u is None or v is None:
            continue
        all_measured_frames.add(frame)

        raw_conf = raw.get("confidence") if "confidence" in raw else raw.get("conf", 0.0)
        conf = _to_finite_float(raw_conf)
        if conf is None:
            continue
        conf = max(0.0, min(1.0, conf))
        if conf < _MIN_CONF_KEEP:
            continue

        source = raw.get("source")
        src_str = str(source) if source is not None else "unknown"
        cand = {
            "frame": frame,
            "u": u,
            "v": v,
            "confidence": conf,
            "source": src_str,
        }
        prev = best_by_frame.get(frame)
        if prev is None or conf > prev["confidence"]:
            best_by_frame[frame] = cand

    kept = [best_by_frame[f] for f in sorted(best_by_frame)]
    return kept, all_measured_frames


def _fit_poly1d(
    t: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    degree: int,
    min_c2: float | None = None,
    ridge_c2: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Fit weighted polynomial ``c0 + c1*dt + c2*dt^2`` anchored at ``t0 = t[0]``.

    When ``degree == 2`` and ``min_c2 is not None``, enforces ``c2 >= min_c2``
    exactly via KKT boundary projection (since there is a single inequality
    constraint on a convex quadratic least-squares objective).
    """
    t0 = float(t[0])
    dt = t - t0
    span = float(dt[-1] - dt[0])
    sw = np.sqrt(np.maximum(w, 1e-6))

    if len(t) < 2 or span <= 1e-9:
        mean_y = float(np.average(y, weights=np.maximum(w, 1e-6)))
        return t0, np.array([mean_y, 0.0, 0.0], dtype=float)

    use_deg = 2 if (degree >= 2 and len(t) >= 4) else 1
    s = dt / span  # normalized time in [0, 1] for conditioning

    def _solve_linear() -> np.ndarray:
        A = np.column_stack([np.ones_like(s), s])
        Aw = A * sw[:, None]
        yw = y * sw
        coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        return np.array([coeff[0], coeff[1] / span, 0.0], dtype=float)

    if use_deg == 1:
        return t0, _solve_linear()

    A = np.column_stack([np.ones_like(s), s, s * s])
    Aw = A * sw[:, None]
    yw = y * sw
    if ridge_c2 > 0.0:
        reg_row = np.array([[0.0, 0.0, math.sqrt(ridge_c2)]], dtype=float)
        Aw = np.vstack([Aw, reg_row])
        yw = np.append(yw, 0.0)
    coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    c0, c1, c2 = coeff[0], coeff[1] / span, coeff[2] / (span * span)

    if min_c2 is not None and c2 < min_c2:
        # Exact constrained optimum on boundary c2 = min_c2:
        # fit (y - min_c2 * dt^2) with linear model.
        y_adj = y - min_c2 * (dt * dt)
        Al = np.column_stack([np.ones_like(s), s])
        Alw = Al * sw[:, None]
        ylw = y_adj * sw
        lin, *_ = np.linalg.lstsq(Alw, ylw, rcond=None)
        return t0, np.array([lin[0], lin[1] / span, float(min_c2)], dtype=float)

    return t0, np.array([c0, c1, c2], dtype=float)


def _eval_poly(t0: float, c: np.ndarray, t: float | np.ndarray) -> float | np.ndarray:
    dt = t - t0
    return c[0] + c[1] * dt + c[2] * (dt * dt)


def _eval_vel(t0: float, c: np.ndarray, t: float) -> float:
    return float(c[1] + 2.0 * c[2] * (t - t0))


def _fit_arc(
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    deg_u: int = 1,
    deg_v: int = 2,
    gravity_constrained: bool = True,
) -> dict[str, Any]:
    """Fit a 2D image-space arc with optional downward-gravity constraint on ``v``."""
    min_c2 = (-0.5 * _GRAVITY_NEG_TOL) if gravity_constrained else None
    t0_u, cu = _fit_poly1d(t, u, w, degree=deg_u, ridge_c2=1e-2 if deg_u >= 2 else 0.0)
    t0_v, cv = _fit_poly1d(t, v, w, degree=deg_v, min_c2=min_c2, ridge_c2=1e-3 if deg_v >= 2 else 0.0)
    pu = _eval_poly(t0_u, cu, t)
    pv = _eval_poly(t0_v, cv, t)
    ru = u - pu
    rv = v - pv
    errs = np.hypot(ru, rv)
    return {
        "t0_u": t0_u,
        "cu": cu,
        "t0_v": t0_v,
        "cv": cv,
        "ru": ru,
        "rv": rv,
        "errs": errs,
        "rms": float(np.sqrt(np.mean(errs * errs))) if len(errs) else 0.0,
        "max_err": float(np.max(errs)) if len(errs) else 0.0,
    }


def _eval_arc(arc: dict[str, Any], t: float) -> tuple[float, float]:
    return float(_eval_poly(arc["t0_u"], arc["cu"], t)), float(_eval_poly(arc["t0_v"], arc["cv"], t))


def _arc_velocity(arc: dict[str, Any], t: float) -> tuple[float, float]:
    return _eval_vel(arc["t0_u"], arc["cu"], t), _eval_vel(arc["t0_v"], arc["cv"], t)


def _median_step_px(u: np.ndarray, v: np.ndarray, frames: np.ndarray) -> float:
    if len(frames) < 2:
        return 0.0
    du = np.diff(u)
    dv = np.diff(v)
    df = np.diff(frames)
    mask = df > 0
    if not np.any(mask):
        return 0.0
    return float(np.median(np.hypot(du[mask], dv[mask]) / df[mask]))


def _has_end_stall_or_kink(
    u: np.ndarray,
    v: np.ndarray,
    t: np.ndarray,
    single_arc: dict[str, Any],
) -> str | None:
    """Detect trailing upward reversals, flattening, or sharp tail residuals."""
    n = len(t)
    if n < 5:
        return None
    dv = np.diff(v)
    dt = np.diff(t)
    vy_steps = dv / np.maximum(dt, 1e-6)

    # Check for any trailing upward step after a descending section.
    v_max_idx = int(np.argmax(v))
    if v_max_idx < n - 1:
        drop_after = float(v[v_max_idx] - np.min(v[v_max_idx + 1 :]))
        descent_before = float(v[v_max_idx] - np.min(v[: v_max_idx + 1]))
        if descent_before >= 18.0 and drop_after >= 2.5:
            count_after = n - 1 - v_max_idx
            return (
                f"Trailing upward movement ({count_after} observation(s), {drop_after:.1f}px) "
                "after low point; cannot confirm no-bounce or rebound"
            )

    # Check for sharp deceleration/flattening near the end of a descending arc.
    if n >= 6:
        early_vy = float(np.median(vy_steps[:-2]))
        tail_vy = float(np.median(vy_steps[-2:]))
        if early_vy > 120.0 and tail_vy < 0.30 * early_vy:
            return "Sharp vertical deceleration near end of track; possible unseen turn or stall"

    # Check terminal residual spike relative to the body of the arc.
    tail_err = float(np.max(single_arc["errs"][-2:]))
    body_rms = float(np.sqrt(np.mean(single_arc["errs"][:-2] ** 2)))
    if tail_err > max(6.5, 3.2 * max(body_rms, 1.0)):
        return "Unmodeled residual jump at end of track"

    return None


def _find_hinge_time(
    in_arc: dict[str, Any],
    out_arc: dict[str, Any],
    t_left: float,
    t_right: float,
) -> tuple[float, float]:
    """Find ``t`` in ``[t_left, t_right]`` minimizing distance between incoming & outgoing legs."""
    if t_right <= t_left + 1e-9:
        iu, iv = _eval_arc(in_arc, t_left)
        ou, ov = _eval_arc(out_arc, t_left)
        return t_left, math.hypot(iu - ou, iv - ov)
    grid = np.linspace(t_left, t_right, 25)
    best_t = t_left
    best_d = float("inf")
    for tg in grid:
        tf = float(tg)
        iu, iv = _eval_arc(in_arc, tf)
        ou, ov = _eval_arc(out_arc, tf)
        d = math.hypot(iu - ou, iv - ov)
        if d < best_d:
            best_d = d
            best_t = tf
    return best_t, best_d


def _evaluate_rebound_candidate(
    frames: np.ndarray,
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    conf: np.ndarray,
    w: np.ndarray,
    k: int,
    single_arc: dict[str, Any],
) -> dict[str, Any] | None:
    """Test whether splitting at index ``k`` yields a strongly supported rebound."""
    n = len(frames)
    n_in = k + 1
    n_out = n - k - 1
    if n_in < _MIN_REBOUND_IN_POINTS or n_out < _MIN_REBOUND_OUT_POINTS:
        return None

    # Bounce gap must not be too large.
    dt_gap = float(t[k + 1] - t[k])
    if dt_gap <= 0.0 or dt_gap > _MAX_GAP_SEC + 1e-6:
        return None

    # Internal gaps on each leg must also stay bounded.
    if np.max(np.diff(t[: k + 1])) > _MAX_GAP_SEC + 1e-6:
        return None
    if n_out >= 2 and np.max(np.diff(t[k + 1 :])) > _MAX_GAP_SEC + 1e-6:
        return None

    # Confidence requirements on the outgoing rising observations.
    conf_out = conf[k + 1 :]
    if n_out == 2:
        if float(np.min(conf_out)) < 0.20 or float(np.sum(conf_out)) < 0.50:
            return None
    else:
        if int(np.sum(conf_out >= 0.10)) < 2 or float(conf_out[-1]) < 0.08:
            return None

    t_in, u_in, v_in, w_in = t[: k + 1], u[: k + 1], v[: k + 1], w[: k + 1]
    t_out, u_out, v_out, w_out = t[k + 1 :], u[k + 1 :], v[k + 1 :], w[k + 1 :]

    # Incoming must genuinely descend to a low point near k.
    net_dv_in = float(v_in[-1] - v_in[0])
    if net_dv_in < _MIN_REBOUND_IN_DESCENT_PX:
        return None
    if float(v[k]) < float(np.max(v_in)) - 4.0:
        return None

    # Outgoing must genuinely rise away from the low point (allowing the bounce
    # itself to fall inside a short missing-frame gap when n_out >= 3).
    has_bounce_gap = int(frames[k + 1] - frames[k]) > 1
    if has_bounce_gap and n_out >= 3:
        vy_in_tail = max(0.0, float((v_in[-1] - v_in[-2]) / max(t_in[-1] - t_in[-2], 1e-6)))
        if float(v_out[0]) > float(v[k]) + max(4.0, 1.15 * vy_in_tail * dt_gap):
            return None
    else:
        if float(v_out[0]) > float(v[k]) + 2.0:
            return None
    min_rise = _MIN_REBOUND_OUT_RISE_2PT_PX if n_out == 2 else _MIN_REBOUND_OUT_RISE_3PT_PX
    if n_out == 2:
        if float(v[k] - np.min(v_out)) < min_rise:
            return None
        if float(v_out[1]) >= float(v_out[0]) - 2.5:
            return None

    # Fit gravity-consistent incoming and outgoing arcs.
    in_arc = _fit_arc(
        t_in, u_in, v_in, w_in,
        deg_u=2 if n_in >= 6 else 1,
        deg_v=2 if n_in >= 5 else 1,
        gravity_constrained=True,
    )
    out_arc = _fit_arc(
        t_out, u_out, v_out, w_out,
        deg_u=2 if n_out >= 6 else 1,
        deg_v=2 if n_out >= 5 else 1,
        gravity_constrained=True,
    )

    if in_arc["rms"] > _MAX_REBOUND_LEG_RMS_PX or in_arc["max_err"] > _MAX_REBOUND_LEG_ERR_PX:
        return None
    if out_arc["rms"] > _MAX_REBOUND_LEG_RMS_PX or out_arc["max_err"] > _MAX_REBOUND_LEG_ERR_PX:
        return None

    # Check direction & speed plausibility around the hinge.
    t_h, junction_err = _find_hinge_time(in_arc, out_arc, float(t[k]), float(t[k + 1]))
    max_jerr = _MAX_JUNCTION_ERR_2PT_PX if n_out == 2 else _MAX_JUNCTION_ERR_PX
    # Slightly relax junction tolerance for larger bounce gaps, still capped.
    tol_jerr = min(18.0, max_jerr + 40.0 * max(0.0, dt_gap - 0.04))
    if junction_err > tol_jerr:
        return None

    vx_in, vy_in = _arc_velocity(in_arc, t_h)
    vx_out, vy_out = _arc_velocity(out_arc, t_h)

    if vy_in < 35.0:
        return None
    max_vy_out = -35.0 if n_out == 2 else -25.0
    if vy_out > max_vy_out:
        return None

    _, v_hinge = _eval_arc(in_arc, t_h)
    total_rise = float(max(v[k], v_hinge) - np.min(v_out))
    if total_rise < min_rise:
        return None
    if float(v_out[0]) > max(float(v[k]), v_hinge) + 2.0:
        return None

    rise_speed = -vy_out
    if rise_speed > 2.2 * vy_in + 200.0 or rise_speed < 0.08 * vy_in:
        return None

    # Reject violent horizontal reversal on clearly angled deliveries.
    speed_in = math.hypot(vx_in, vy_in)
    speed_out = math.hypot(vx_out, vy_out)
    if abs(vx_in) > 100.0 and speed_out > 1e-3:
        if vx_out * vx_in < -0.40 * abs(vx_in) * speed_out and abs(vx_out - vx_in) > max(180.0, 1.3 * speed_in):
            return None

    # Also verify outgoing start point isn't wildly displaced from incoming endpoint.
    end_dist = math.hypot(float(u_out[0] - u_in[-1]), float(v_out[0] - v_in[-1]))
    max_end_dist = max(36.0, (1.85 * speed_in + 220.0) * dt_gap)
    if end_dist > max_end_dist:
        return None

    # Overall rebound fit error vs single gravity-consistent arc.
    all_errs = np.concatenate([in_arc["errs"], out_arc["errs"]])
    rms_rebound = float(np.sqrt(np.mean(all_errs * all_errs)))
    if rms_rebound > _MAX_TOTAL_REBOUND_RMS_PX:
        return None

    rms_single = single_arc["rms"]
    rms_out_under_single = float(np.sqrt(np.mean(single_arc["errs"][k + 1 :] ** 2)))

    # Must decisively beat the competing gravity-consistent single arc.
    min_single_rms = 9.0 if n_out == 2 else 6.0
    min_out_misfit = max(12.0 if n_out == 2 else 8.0, 2.2 * max(out_arc["rms"], 1.0))
    if rms_single < min_single_rms:
        return None
    if rms_rebound > 0.55 * rms_single or (rms_single - rms_rebound) < 3.0:
        return None
    if rms_out_under_single < min_out_misfit:
        return None

    # Pick integer bounce frame closest to the hinge time.
    if has_bounce_gap:
        frac = (t_h - float(t[k])) / max(dt_gap, 1e-9)
        raw_bf = int(round(float(frames[k]) + frac * float(frames[k + 1] - frames[k])))
        bounce_frame = max(int(frames[k]), min(int(frames[k + 1]), raw_bf))
    elif float(v[k + 1]) > float(v[k]) + 1.0:
        bounce_frame = int(frames[k + 1])
    elif abs(t_h - float(t[k])) <= abs(float(t[k + 1]) - t_h) + 1e-6:
        bounce_frame = int(frames[k])
    else:
        bounce_frame = int(frames[k + 1])

    # Score prefers more outgoing support, better confidence, tighter fit and hinge.
    score = (
        2.5 * n_out
        + 0.4 * n_in
        + 1.0 * float(np.mean(conf_out))
        + 0.12 * min(rms_single - rms_rebound, 60.0)
        - 0.7 * rms_rebound
        - 0.35 * junction_err
    )
    return {
        "score": score,
        "k": k,
        "n_in": n_in,
        "n_out": n_out,
        "bounce_frame": bounce_frame,
        "t_h": t_h,
        "junction_err": junction_err,
        "in_arc": in_arc,
        "out_arc": out_arc,
        "rms_rebound": rms_rebound,
        "rms_single": rms_single,
        "rms_out_under_single": rms_out_under_single,
        "total_rise": total_rise,
    }


def _fill_segment_gaps(
    frames: np.ndarray,
    t: np.ndarray,
    arc: dict[str, Any],
    fps: float,
    measured_frames: set[int],
) -> list[dict[str, Any]]:
    """Interpolate short internal missing-frame gaps along a fitted arc."""
    est: list[dict[str, Any]] = []
    for i in range(len(frames) - 1):
        f0 = int(frames[i])
        f1 = int(frames[i + 1])
        gap = f1 - f0 - 1
        if gap <= 0 or gap > _MAX_GAP_FILL_FRAMES:
            continue
        dt_span = float(t[i + 1] - t[i])
        if dt_span <= 0.0 or dt_span > _MAX_GAP_SEC + 1e-6:
            continue
        ru0, rv0 = float(arc["ru"][i]), float(arc["rv"][i])
        ru1, rv1 = float(arc["ru"][i + 1]), float(arc["rv"][i + 1])
        for f in range(f0 + 1, f1):
            if f in measured_frames:
                continue
            tf = f / fps
            alpha = (tf - float(t[i])) / dt_span
            pu, pv = _eval_arc(arc, tf)
            u_val = pu + (1.0 - alpha) * ru0 + alpha * ru1
            v_val = pv + (1.0 - alpha) * rv0 + alpha * rv1
            est.append({"frame": f, "u": u_val, "v": v_val})
    return est


def _fill_bounce_gap(
    f_left: int,
    f_right: int,
    t_h: float,
    in_arc: dict[str, Any],
    out_arc: dict[str, Any],
    fps: float,
    measured_frames: set[int],
) -> list[dict[str, Any]]:
    """Fill short missing frames straddling the bounce hinge without smoothing across it."""
    gap = f_right - f_left - 1
    if gap <= 0 or gap > _MAX_GAP_FILL_FRAMES:
        return []
    dt_span = (f_right - f_left) / fps
    if dt_span <= 0.0 or dt_span > _MAX_GAP_SEC + 1e-6:
        return []
    est: list[dict[str, Any]] = []
    for f in range(f_left + 1, f_right):
        if f in measured_frames:
            continue
        tf = f / fps
        arc = in_arc if tf <= t_h else out_arc
        u_val, v_val = _eval_arc(arc, tf)
        est.append({"frame": f, "u": u_val, "v": v_val})
    return est


def _bounded_continuation(
    last_frame: int,
    last_u: float,
    last_v: float,
    arc: dict[str, Any],
    fps: float,
    frame_count: int,
    measured_frames: set[int],
    med_step_px: float,
    max_frames: int,
    max_sec: float,
) -> list[dict[str, Any]]:
    """Produce a short, spatially bounded continuation strictly after ``last_frame``."""
    count = min(max_frames, max(1, int(round(max_sec * fps))))
    if count <= 0 or last_frame + 1 >= frame_count:
        return []
    t_last = last_frame / fps
    # Anchor continuation to the observed terminal velocity for stability,
    # keeping only mild gravity acceleration in v.
    vx_last, vy_last = _arc_velocity(arc, t_last)
    ay_v = float(2.0 * arc["cv"][2])
    ay_v = max(0.0, min(ay_v, 1800.0))

    step_limit = max(35.0, 2.2 * med_step_px) if med_step_px > 0.0 else 60.0
    total_limit = max(65.0, 2.5 * max(med_step_px, 10.0) * count)

    est: list[dict[str, Any]] = []
    prev_u, prev_v = last_u, last_v
    for d in range(1, count + 1):
        f = last_frame + d
        if f >= frame_count:
            break
        if f in measured_frames:
            continue
        dt = d / fps
        if dt > max_sec + 1e-6:
            break
        u_val = last_u + vx_last * dt
        v_val = last_v + vy_last * dt + 0.5 * ay_v * dt * dt
        if not (math.isfinite(u_val) and math.isfinite(v_val)):
            break
        if math.hypot(u_val - prev_u, v_val - prev_v) > step_limit:
            break
        if math.hypot(u_val - last_u, v_val - last_v) > total_limit:
            break
        est.append({"frame": f, "u": float(u_val), "v": float(v_val)})
        prev_u, prev_v = u_val, v_val
    return est


def estimate_replay(points: Any, fps: float, frame_count: int) -> dict[str, Any]:
    """Conservatively estimate a 2D replay path from visual ball observations.

    Args:
        points: Sequence of dicts containing ``frame``, ``u``, ``v``,
            ``confidence``, ``source`` (as produced in ``recovery.visual.points``).
        fps: Source frame rate in frames per second (must be finite and > 0).
        frame_count: Total number of frames in the clip (must be > 0).

    Returns:
        JSON-safe dict with keys:
        - ``mode``: ``"rebound"``, ``"no_bounce_candidate"``, or
          ``"insufficient_evidence"``.
        - ``reason``: concise human-readable explanation.
        - ``estimated``: list of ``{"frame": int, "u": float, "v": float}``
          dashed gap fills / short bounded continuation with no duplicate
          measured frames.
        - ``bounce_frame``: ``int`` frame index when ``mode == "rebound"``,
          else ``None``.
    """
    fps_val = _to_finite_float(fps)
    if fps_val is None or fps_val <= 0.0:
        return _result("insufficient_evidence", "Invalid frame rate (fps must be finite and > 0)")
    fc_val = _to_int_frame(frame_count)
    if fc_val is None or fc_val <= 0:
        return _result("insufficient_evidence", "Invalid frame count (must be positive integer)")

    cleaned, all_measured_frames = _clean_points(points, fc_val)
    n = len(cleaned)
    if n < _MIN_REBOUND_IN_POINTS + _MIN_REBOUND_OUT_POINTS:
        return _result(
            "insufficient_evidence",
            f"Too few valid observations ({n}); cannot distinguish rebound from no-bounce",
        )

    frames = np.array([p["frame"] for p in cleaned], dtype=int)
    t = frames.astype(float) / fps_val
    u = np.array([p["u"] for p in cleaned], dtype=float)
    v = np.array([p["v"] for p in cleaned], dtype=float)
    conf = np.array([p["confidence"] for p in cleaned], dtype=float)
    w = np.maximum(0.05, conf)

    span = float(t[-1] - t[0])
    if span <= 1e-6:
        return _result("insufficient_evidence", "Observation time span is zero")

    med_step = _median_step_px(u, v, frames)
    dts = np.diff(t)
    step_speeds = np.hypot(np.diff(u), np.diff(v)) / np.maximum(dts, 1e-6)
    med_speed = float(np.median(step_speeds)) if len(step_speeds) else 0.0
    if med_speed < _MIN_NO_BOUNCE_SPEED_PX_S:
        return _result(
            "insufficient_evidence",
            f"Insufficient object motion ({med_speed:.1f} px/s median)",
        )

    # Fit competing gravity-consistent single smooth arc (no-bounce hypothesis).
    single_arc = _fit_arc(
        t, u, v, w,
        deg_u=2 if n >= 6 else 1,
        deg_v=2 if n >= 5 else 1,
        gravity_constrained=True,
    )

    # Search competing rebound splits.
    best_rebound: dict[str, Any] | None = None
    for k in range(_MIN_REBOUND_IN_POINTS - 1, n - _MIN_REBOUND_OUT_POINTS):
        cand = _evaluate_rebound_candidate(frames, t, u, v, conf, w, k, single_arc)
        if cand is not None and (best_rebound is None or cand["score"] > best_rebound["score"]):
            best_rebound = cand

    if best_rebound is not None:
        k = best_rebound["k"]
        in_arc = best_rebound["in_arc"]
        out_arc = best_rebound["out_arc"]
        t_h = best_rebound["t_h"]

        est: list[dict[str, Any]] = []
        est.extend(_fill_segment_gaps(frames[: k + 1], t[: k + 1], in_arc, fps_val, all_measured_frames))
        est.extend(
            _fill_bounce_gap(
                int(frames[k]), int(frames[k + 1]), t_h, in_arc, out_arc, fps_val, all_measured_frames
            )
        )
        est.extend(_fill_segment_gaps(frames[k + 1 :], t[k + 1 :], out_arc, fps_val, all_measured_frames))

        # Only continue beyond the last frame for >=3 outgoing observations.
        if best_rebound["n_out"] >= 3:
            out_med_step = _median_step_px(u[k + 1 :], v[k + 1 :], frames[k + 1 :])
            est.extend(
                _bounded_continuation(
                    int(frames[-1]),
                    float(u[-1]),
                    float(v[-1]),
                    out_arc,
                    fps_val,
                    fc_val,
                    all_measured_frames,
                    out_med_step if out_med_step > 0.0 else med_step,
                    max_frames=min(3, _MAX_CONT_FRAMES),
                    max_sec=0.08,
                )
            )
        est.sort(key=lambda p: p["frame"])
        strength = "supported" if best_rebound["n_out"] >= 3 else "strong tentative"
        reason = (
            f"{strength.capitalize()} rebound near frame {best_rebound['bounce_frame']} "
            f"({best_rebound['n_in']} incoming, {best_rebound['n_out']} rising; "
            f"rms {best_rebound['rms_rebound']:.1f}px vs single-arc {best_rebound['rms_single']:.1f}px, "
            f"hinge {best_rebound['junction_err']:.1f}px)"
        )
        return _result("rebound", reason, estimated=est, bounce_frame=best_rebound["bounce_frame"])

    # No rebound met acceptance criteria; evaluate competing no-bounce candidate conservatively.
    if n < _MIN_NO_BOUNCE_POINTS:
        return _result(
            "insufficient_evidence",
            f"Too few observations ({n}) for a no-bounce candidate and no supported rebound",
        )
    if span < _MIN_NO_BOUNCE_SPAN_SEC:
        return _result(
            "insufficient_evidence",
            f"Time span too short ({span:.2f}s) to distinguish no-bounce from an unseen turn",
        )
    if float(np.mean(conf)) < _MIN_NO_BOUNCE_MEAN_CONF:
        return _result(
            "insufficient_evidence",
            f"Mean detection confidence too low ({float(np.mean(conf)):.2f})",
        )
    if float(np.max(dts)) > _MAX_GAP_SEC + 1e-6:
        return _result(
            "insufficient_evidence",
            f"Internal gap too large ({float(np.max(dts)):.2f}s); an unseen bounce cannot be ruled out",
        )

    net_disp = math.hypot(float(u[-1] - u[0]), float(v[-1] - v[0]))
    v_span = float(np.max(v) - np.min(v))
    if net_disp < _MIN_NO_BOUNCE_NET_DISP_PX or v_span < _MIN_NO_BOUNCE_V_SPAN_PX:
        return _result(
            "insufficient_evidence",
            f"Insufficient 2D vertical/net travel ({v_span:.1f}px vertical, {net_disp:.1f}px net)",
        )

    if single_arc["rms"] > _MAX_NO_BOUNCE_RMS_PX or single_arc["max_err"] > _MAX_NO_BOUNCE_ERR_PX:
        return _result(
            "insufficient_evidence",
            f"Single gravity-consistent arc fit too poor (rms {single_arc['rms']:.1f}px, "
            f"max {single_arc['max_err']:.1f}px) and no supported rebound",
        )

    _, vy_end = _arc_velocity(single_arc, float(t[-1]))
    if vy_end < 25.0:
        return _result(
            "insufficient_evidence",
            "Track is not descending at the end; cannot treat as incoming no-bounce candidate",
        )

    kink_reason = _has_end_stall_or_kink(u, v, t, single_arc)
    if kink_reason is not None:
        return _result("insufficient_evidence", kink_reason)

    est = _fill_segment_gaps(frames, t, single_arc, fps_val, all_measured_frames)
    est.extend(
        _bounded_continuation(
            int(frames[-1]),
            float(u[-1]),
            float(v[-1]),
            single_arc,
            fps_val,
            fc_val,
            all_measured_frames,
            med_step,
            max_frames=_MAX_CONT_FRAMES,
            max_sec=_MAX_CONT_SEC,
        )
    )
    est.sort(key=lambda p: p["frame"])
    reason = (
        f"Smooth gravity-consistent single-arc candidate only (not a confirmed full toss; "
        f"{n} observations over {span:.2f}s, rms {single_arc['rms']:.1f}px, no reversal cue)"
    )
    return _result("no_bounce_candidate", reason, estimated=est, bounce_frame=None)
