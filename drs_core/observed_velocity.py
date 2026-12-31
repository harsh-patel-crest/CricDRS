"""Infer outgoing 3D velocity from calibrated detector pixels on a verified visual turn."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .elevated import anchored_fit
from .metrology import BALL_RADIUS_M, TrackingUnavailable
from .physics_drs import (DETECTOR_SOURCES, MAX_OBSERVATION_GAP,
                          integrate_rk4_drag, project_per_frame)

_GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)
_ABS_V1_LB = np.array([-6.0, 9.0, 0.4], dtype=np.float64)
_ABS_V1_UB = np.array([6.0, 40.0, 10.0], dtype=np.float64)
_MAX_LEADING_TRIM = 6
_MAX_INCOMING_TRIALS = 4
_MAX_NFEV = 35
_SOFT_L1_SCALE = 2.0
_CAUCHY_SCALE = 2.0


def _continuous(cal, start, end):
    valid = cal["valid_pose"]
    if not (0 <= start <= end < len(valid)):
        return False
    return (all(valid[start:end + 1])
            and not any(start < i <= end for i in cal.get("motion_breaks", ())))


def _dedupe_by_frame(points):
    by_frame = {}
    for p in points:
        frame = int(p["frame"])
        prev = by_frame.get(frame)
        if prev is None:
            by_frame[frame] = p
            continue
        cur_det = p.get("source") in DETECTOR_SOURCES
        prev_det = prev.get("source") in DETECTOR_SOURCES
        if (cur_det and not prev_det) or (
            cur_det == prev_det and float(p.get("conf", 0.0)) > float(prev.get("conf", 0.0))
        ):
            by_frame[frame] = p
    return by_frame


def _weights(points):
    return np.array([
        np.sqrt(max(0.15, float(p.get("conf", 0.5)))) / max(1.0, float(p.get("sigma", 1.5)))
        for p in points
    ], dtype=np.float64)


def _velocity_bounds(v_imp):
    vy_in = float(v_imp[1])
    vz_down = max(0.0, -float(v_imp[2]))
    if vy_in <= 0.0 or vz_down <= 0.0:
        return None, None
    lb = np.array([
        _ABS_V1_LB[0],
        max(_ABS_V1_LB[1], 0.45 * vy_in),
        max(_ABS_V1_LB[2], 0.22 * vz_down),
    ], dtype=np.float64)
    ub = np.array([
        _ABS_V1_UB[0],
        min(_ABS_V1_UB[1], max(12.0, 1.15 * vy_in)),
        min(_ABS_V1_UB[2], max(1.5, 1.05 * vz_down)),
    ], dtype=np.float64)
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)) and np.all(lb < ub)):
        return None, None
    return lb, ub


def _ray_velocity_seed(points, t_bounce, r_bounce, v_prior, cal, timing, k_d, lb, ub):
    """Solve a weighted, damped ray-constraint linear system in real exposure time."""
    if len(points) < 2:
        return None
    K = np.asarray(cal["K"], dtype=np.float64)
    dist = np.asarray(cal["dist"], dtype=np.float64)
    f_px = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    times = timing["t_true"]
    wts = _weights(points)
    rows_A = []
    rows_b = []
    dts = []
    for p, w in zip(points, wts):
        frame = int(p["frame"])
        dt = float(times[frame] - t_bounce)
        if dt <= 0.0:
            continue
        uv = np.array([[[float(p["u"]), float(p["v"])]]], dtype=np.float64)
        norm = cv2.undistortPoints(uv, K, dist).ravel()
        d_cam = np.array([norm[0], norm[1], 1.0], dtype=np.float64)
        d_cam /= np.linalg.norm(d_cam)
        R = cv2.Rodrigues(cal["rvecs"][frame])[0]
        t = np.asarray(cal["tvecs"][frame], dtype=np.float64).reshape(3)
        eye = -R.T @ t
        ray = R.T @ d_cam
        depth = max(0.5, float(np.dot(r_bounce - eye, ray)))
        scale = w * f_px / depth
        ref = np.array([0.0, 0.0, 1.0]) if abs(ray[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(ray, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ray, e1)
        offset = r_bounce + 0.5 * _GRAVITY * (dt * dt) - eye
        for basis in (e1, e2):
            rows_A.append(scale * dt * basis)
            rows_b.append(-scale * float(np.dot(offset, basis)))
        dts.append(dt)
    if len(rows_A) < 4:
        return None
    # Light ridge damping toward the physical bounce prior stabilizes depth
    # when the camera is nearly behind the bowler over a short arc.
    reg = np.array([0.4, 0.8, 0.6], dtype=np.float64)
    A = np.vstack([np.asarray(rows_A, dtype=np.float64), np.diag(reg)])
    b = np.concatenate([np.asarray(rows_b, dtype=np.float64), reg * v_prior])
    v_lin, *_ = np.linalg.lstsq(A, b, rcond=None)
    if not np.all(np.isfinite(v_lin)):
        return None
    drag_scale = min(1.25, 1.0 + 0.5 * k_d * float(np.linalg.norm(v_lin)) * float(np.mean(dts)))
    return np.clip(v_lin * drag_scale, lb, ub)


def infer_outgoing_velocity(post_points, t_bounce, r_bounce, v_imp, cal, timing, solver):
    """Robustly fit outgoing 3D velocity (vx, vy, vz) to calibrated detector pixels."""
    times = timing["t_true"]
    is_dup = timing["is_dup"]
    valid = cal["valid_pose"]
    r_bounce = np.asarray(r_bounce, dtype=np.float64)
    v_imp = np.asarray(v_imp, dtype=np.float64)
    if not (np.isfinite(t_bounce) and np.all(np.isfinite(r_bounce)) and np.all(np.isfinite(v_imp))):
        return None

    filtered = []
    seen_t = set()
    for p in sorted(_dedupe_by_frame(post_points).values(), key=lambda q: int(q["frame"])):
        frame = int(p["frame"])
        if not (0 <= frame < len(times) and valid[frame] and not is_dup[frame]):
            continue
        if p.get("source") not in DETECTOR_SOURCES:
            continue
        t_val = float(times[frame])
        if t_val <= t_bounce + 0.005 or t_val in seen_t:
            continue
        if not (np.isfinite(p["u"]) and np.isfinite(p["v"])):
            continue
        filtered.append(p)
        seen_t.add(t_val)
    if len(filtered) < 3:
        return None

    lb, ub = _velocity_bounds(v_imp)
    if lb is None:
        return None

    ids = np.array([int(p["frame"]) for p in filtered], dtype=np.int32)
    dts = times[ids] - float(t_bounce)
    uv = np.array([[float(p["u"]), float(p["v"])] for p in filtered], dtype=np.float64)
    wts = _weights(filtered)
    heading_in = np.arctan2(v_imp[0], v_imp[1])
    v_prior = np.clip(
        np.array([v_imp[0] * 0.90, v_imp[1] * 0.86, max(0.8, -v_imp[2] * 0.56)], dtype=np.float64),
        lb, ub,
    )
    k_d = float(solver.k_d)

    def residual(v1):
        pos = integrate_rk4_drag(r_bounce, v1, dts, k_d=k_d, a_swing_x=0.0, dt_step=0.01)[0]
        pr = project_per_frame(pos, ids, cal)
        data = ((pr - uv) * wts[:, None]).ravel()
        ez = v1[2] / max(0.5, -v_imp[2])
        fric = v1[1] / max(5.0, v_imp[1])
        dev = np.arctan2(v1[0], v1[1]) - heading_in
        # Light physical priors break depth degeneracy without blocking real
        # seam deviation, pace loss, or restitution changes supported by pixels.
        priors = np.array([
            (ez - 0.56) * 1.2,
            (fric - 0.86) * 1.8,
            dev * 1.2,
        ], dtype=np.float64)
        return np.concatenate([data, priors])

    def solve(seed, loss="soft_l1", f_scale=_SOFT_L1_SCALE, max_nfev=_MAX_NFEV):
        x0 = np.clip(seed, lb + 1e-4, ub - 1e-4)
        sol = least_squares(
            residual, x0, bounds=(lb, ub), loss=loss,
            f_scale=f_scale, max_nfev=max_nfev, x_scale="jac",
        )
        if not np.all(np.isfinite(sol.x)):
            return None
        pos = integrate_rk4_drag(r_bounce, sol.x, dts, k_d=k_d, a_swing_x=0.0)[0]
        pr = project_per_frame(pos, ids, cal)
        errs = np.linalg.norm(pr - uv, axis=1)
        return float(sol.cost), sol.x, errs, pos, bool(sol.success)

    rot_cache = {int(f): cv2.Rodrigues(cal["rvecs"][int(f)])[0] for f in ids}

    def count_in_cone(errs, pos):
        count = 0
        for frame, dt, err, p3 in zip(ids, dts, errs, pos):
            R = rot_cache[int(frame)]
            depth = float(R[2] @ p3 + np.ravel(cal["tvecs"][frame])[2])
            diameter = max(2.0, 2.0 * BALL_RADIUS_M * float(cal["K"][0, 0]) / max(0.1, depth))
            radius = float(np.clip(diameter * (1.6 + 14.0 * dt), 12.0, 65.0))
            if err < radius:
                count += 1
        return count

    seeds = [v_prior]
    full_seed = _ray_velocity_seed(filtered, t_bounce, r_bounce, v_prior, cal, timing, k_d, lb, ub)
    if full_seed is not None and np.linalg.norm(full_seed - v_prior) > 0.25:
        seeds.insert(0, full_seed)

    best = None
    for seed in seeds:
        cand = solve(seed)
        if cand is not None and (best is None or cand[0] < best[0]):
            best = cand

    if best is None:
        return None

    # Data-driven outlier-resistant reseeding (no fixed velocity grid).
    if len(filtered) >= 4 and float(np.max(best[2])) > 5.0:
        extra = []
        prefix_seed = _ray_velocity_seed(filtered[:3], t_bounce, r_bounce, v_prior, cal, timing, k_d, lb, ub)
        if prefix_seed is not None:
            extra.append(prefix_seed)
        errs = best[2]
        thresh = max(8.0, 2.0 * float(np.median(errs)))
        inliers = [p for p, e in zip(filtered, errs) if e <= thresh]
        if 3 <= len(inliers) < len(filtered):
            inlier_seed = _ray_velocity_seed(inliers, t_bounce, r_bounce, v_prior, cal, timing, k_d, lb, ub)
            if inlier_seed is not None:
                extra.append(inlier_seed)
        for seed in extra:
            if all(np.linalg.norm(seed - prev) > 0.25 for prev in seeds):
                seeds.append(seed)
                cand = solve(seed)
                if cand is not None and cand[0] < best[0]:
                    best = cand

        # Redescending polish eliminates constant-tail outlier pull along the
        # depth-elevation ridge once initialized inside the inlier basin.
        # Keep the polish only when it does not lose in-cone support or fail
        # with worse median error.
        polished = solve(best[1], loss="cauchy", f_scale=_CAUCHY_SCALE, max_nfev=25)
        if polished is not None:
            base_cone = count_in_cone(best[2], best[3])
            pol_cone = count_in_cone(polished[2], polished[3])
            if (pol_cone >= max(3, base_cone)
                    and (polished[4] or float(np.median(polished[2])) <= float(np.median(best[2])))):
                best = polished

    _, v1_opt, errs, pos, _ = best
    # Verify enough detector observations fall within fit_joint_drs's own cone.
    if count_in_cone(errs, pos) < 3:
        return None
    return v1_opt


def _incoming_starts(pre_points, timing, cal, end_frame):
    """Return conservative starting indices for the incoming visual seed."""
    n = len(pre_points)
    if n < 5:
        return []
    times = timing["t_true"]
    is_dup = timing["is_dup"]
    valid = cal["valid_pose"]
    breaks = set(cal.get("motion_breaks", ()))

    # First skip past any hard time gap, duplicate frame, or pose break near the start.
    base = 0
    for j in range(1, n):
        a, b = int(pre_points[j - 1]["frame"]), int(pre_points[j]["frame"])
        if (not valid[a] or is_dup[a] or not valid[b] or is_dup[b]
                or times[b] - times[a] > MAX_OBSERVATION_GAP + 1e-6
                or any(a < k <= b for k in breaks)):
            base = j
    if n - base < 5:
        return []

    rem = n - base
    max_trim = min(_MAX_LEADING_TRIM, rem - 5, max(2, rem // 3))
    starts = []
    for offset in range(max_trim + 1):
        start = base + offset
        seg = pre_points[start:]
        if len(seg) < 5:
            break
        f0 = int(seg[0]["frame"])
        if not _continuous(cal, f0, end_frame):
            continue
        det_times = {float(times[int(p["frame"])]) for p in seg
                     if p.get("source") in DETECTOR_SOURCES and not is_dup[int(p["frame"])]}
        if len(det_times) < 5:
            break
        starts.append(start)
        if len(starts) >= _MAX_INCOMING_TRIALS:
            break
    return starts


def retry_visual_fit(chain, split, hit, bounce, cal, timing, solver):
    """Retry a verified visual turn with inferred 3D outgoing velocity.

    Handles conservative leading-outlier trimming on the incoming seed and
    reuses ``solver.fit_joint_drs(..., recovery_velocity=...)`` along with all
    original acceptance gates. Returns the accepted fit dict or ``None``.
    """
    if cal.get("alignment_only") or not chain:
        return None
    if not isinstance(split, (int, np.integer)) or not (5 <= int(split) < len(chain)):
        return None
    split = int(split)
    hit = float(hit)
    bounce = np.asarray(bounce, dtype=np.float64)
    if (not np.isfinite(hit) or bounce.shape != (3,) or not np.all(np.isfinite(bounce))
            or abs(bounce[0]) > 2.0 or not (3.0 <= bounce[1] < solver.pitch_length_m - 0.3)
            or abs(bounce[2] - BALL_RADIUS_M) > 0.02):
        return None

    times = timing["t_true"]
    is_dup = timing["is_dup"]
    valid = cal["valid_pose"]
    rvecs = cal["rvecs"]
    tvecs = cal["tvecs"]
    for p in chain:
        f = int(p["frame"])
        if not (0 <= f < len(times) and f < len(is_dup) and f < len(valid)
                and f < len(rvecs) and f < len(tvecs)):
            return None

    pre_all = list(chain[:split])
    post_all = list(chain[split:])
    post_det = [
        p for p in post_all
        if p.get("source") in DETECTOR_SOURCES
        and not is_dup[int(p["frame"])]
        and valid[int(p["frame"])]
        and float(times[int(p["frame"])]) > hit + 0.005
    ]
    if len({float(times[int(p["frame"])]) for p in post_det}) < 3:
        return None

    end_frame = int(post_all[-1]["frame"])
    starts = _incoming_starts(pre_all, timing, cal, end_frame)
    for start in starts:
        pre_pts = pre_all[start:]
        pre = anchored_fit(pre_pts, hit, bounce, cal, timing, solver)
        if pre is None:
            continue
        sub_chain = pre_pts + post_all
        trial = {f: [p] for f, p in _dedupe_by_frame(sub_chain).items()}

        # Filter post-bounce observations against the later of the observed turn
        # and the fitted bounce time, while passing pre["t_bounce_abs"] to keep
        # it paired with pre["r_bounce"].
        t_bounce = max(hit, float(pre["t_bounce_abs"]))
        post_valid = [p for p in post_det if float(times[int(p["frame"])]) > t_bounce + 0.005]
        v1_obs = infer_outgoing_velocity(
            post_valid, float(pre["t_bounce_abs"]), pre["r_bounce"], pre["v_at_bounce"],
            cal, timing, solver,
        )
        if v1_obs is None:
            continue
        try:
            return solver.fit_joint_drs(
                dict(pre, full_chain=sub_chain), trial, cal, timing,
                recovery_velocity=v1_obs,
            )
        except TrackingUnavailable:
            continue
    return None
