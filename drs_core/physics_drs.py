"""
Layer 3 & 4: RK4 Drag + Swing 3D Ballistic Integrator, Automatic Duplicate-Frame/Pulldown
Timing Normalization, Stump-Relative Clutter Rejection, Minimal-Subset RANSAC Inlier Selection,
Automatic Continuous Bounce Kink, Dual-Signal Impact Truncation, Handedness-Aware
conditional LBW estimate, and Fast Jacobian Covariance Propagation.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.optimize import least_squares
from .gating import trim_chain_tail, validate_delivery
from .metrology import (DEFAULT_PITCH_LENGTH, STUMP_HEIGHT, WICKET_OUTER_HALF_W,
                        BALL_RADIUS_M, TrackingUnavailable)

G_VEC = np.array([0.0, 0.0, -9.81], dtype=np.float64)
DEFAULT_KD_LEATHER = 0.0072  # rho * Cd * A / (2m) for 156g, 7.2cm leather ball
MAX_IMPACT_DISTANCE = 4.0
MAX_OBSERVATION_GAP = .10
DETECTOR_SOURCES = frozenset(("winA", "winB", "pass2_yolo", "recovery_yolo"))


def tracking_issues(drs, cal):
    """Validate the final fit, including old automatic bundles before re-encoding."""
    reasons = []
    start, end = drs["f0"], drs["impact_frame"]
    length = cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH)
    reasons.extend(validate_delivery(drs, length))
    if not np.isfinite([drs[k] for k in ("r_bounce", "r_impact", "r_stumps")]).all():
        reasons.append("Non-finite trajectory")
    if abs(drs["r_bounce"][2] - BALL_RADIUS_M) > .02:
        reasons.append("Bounce failed to reach the ground")
    if abs(drs["r_stumps"][1] - length) > .001:
        reasons.append("Projection did not reach the wicket plane")
    if drs.get("post_bounce_tracked") is False:
        reasons.append("Post-bounce flight was lost")
    if not 0 < drs["r_bounce"][1] < drs["r_impact"][1] <= length + 1e-5:
        reasons.append("Invalid bounce/impact sequence")
    if not 0 <= drs["impact_dist_from_stumps_m"] <= MAX_IMPACT_DISTANCE:
        reasons.append("Impact outside the striker zone")
    valid = cal.get("valid_pose")
    lo, hi = cal.get("valid_frame_span", (0, len(cal["rvecs"]) - 1))
    if not lo <= start < end <= hi or (valid is not None and not all(valid[start:end+1])):
        reasons.append("Unsupported camera pose during flight")
    if any(start < i <= end for i in cal.get("motion_breaks", ())):
        reasons.append("Unverified camera continuity during flight")

    # The fitted bounce can move during optimization. Count only distinct,
    # well-fitting observations after that bounce and up to the impact frame.
    pre = {d["t_true"] for d in drs["inliers"] if d["phase"] == "pre"
           and start <= d["frame"] <= end and d["t_true"] <= drs["t_bounce_abs"]
           and 0 <= d["err_px"] <= 7.}
    if len(pre) < 5:
        reasons.append("Fewer than five reliable pre-bounce observations")
    if "recovered_bracket" in drs or any(d["source"] == "incoming_motion" for d in drs["inliers"]):
        anchors = {d["frame"]:d for d in drs["inliers"] if d["phase"] == "pre"
                   and start <= d["frame"] <= end and d["source"] in DETECTOR_SOURCES
                   and d["t_true"] in pre and 0 <= d["err_px"] <= 7.}
        if len({d["t_true"] for d in anchors.values()}) < 5:
            reasons.append("Insufficient detector evidence before recovered bounce")
        for d in drs["inliers"]:
            if d["source"] == "incoming_motion":
                a,b = d.get("bracket",(-1,-1))
                if (a not in anchors or b not in anchors or d["phase"] != "pre" or not a < d["frame"] < b
                        or not anchors[a]["t_true"] < d["t_true"] < anchors[b]["t_true"]
                        or anchors[b]["t_true"]-anchors[a]["t_true"] > .14):
                    reasons.append("Incoming motion lacks flanking detector support")
    post = {d["frame"]: d for d in drs["inliers"]
            if d["phase"] == "post" and d["t_true"] > drs["t_bounce_abs"]
            and start <= d["frame"] <= end and 0 <= d["err_px"] <= 7.}
    # Three isolated detections can still fit a curve. Require one supported
    # run, allowing a single missed frame between successive observations.
    detectors = DETECTOR_SOURCES
    ids = sorted(post)
    if "recovered_bracket" in drs:
        left,right = drs["recovered_bracket"]
        if (left not in anchors or right not in post or left >= right or post[right]["source"] not in detectors
                or post[right]["t_true"]-anchors[left]["t_true"] > .14+1e-6
                or post[right]["t_true"]-drs["t_bounce_abs"] > MAX_OBSERVATION_GAP+1e-6
                or not 0 <= drs["t_bounce_abs"]-anchors[left]["t_true"] <= MAX_OBSERVATION_GAP+1e-6
                or len({d["t_true"] for d in post.values() if d["source"] in detectors}) < 3):
            reasons.append("Recovered bounce lacks detector support on both sides")
    if len(ids) < 3:
        reasons.append("Fewer than three reliable post-bounce observations")
    elif not any(c-b <= 2 and b-a <= 2 and
                 post[a]["t_true"] < post[b]["t_true"] < post[c]["t_true"] and
                 any(post[i]["source"] in detectors for i in (a, b, c))
                 for a, b, c in zip(ids, ids[1:], ids[2:])):
        reasons.append("No continuous detector-supported post-bounce track")
    if not any(d["source"] in detectors for d in post.values()):
        reasons.append("No detector confirmation after bounce")
    times = [drs["t_bounce_abs"]] + sorted(d["t_true"] for d in post.values())
    times.append(drs["t0_abs"] + drs["t_impact_rel"])
    if np.max(np.diff(times)) > MAX_OBSERVATION_GAP + 1e-6:
        reasons.append("Gap in tracking between bounce and impact")
    cov = drs["uncertainty"]
    if not (0 <= cov["stumps_sigma_x_m"] <= WICKET_OUTER_HALF_W
            and 0 <= cov["stumps_sigma_z_m"] <= .15):
        reasons.append("Excessive projection uncertainty")
    return reasons


def compute_true_frame_timing(frames: list[np.ndarray], nominal_fps: float,
                              capture_fps: float | None = None, timestamps=None) -> dict:
    """Keep local presentation intervals. A quiet background is not a repeated exposure."""
    n = len(frames)
    is_dup = np.zeros(n, dtype=bool)
    for i in range(1, n):
        # Confirm across all pixels, including a ball smaller than the sampling grid.
        if np.array_equal(frames[i][::8, ::8], frames[i-1][::8, ::8]):
            is_dup[i] = np.array_equal(frames[i], frames[i-1])

    n_unique = int(np.sum(~is_dup))
    # Capture rate and container playback rate can differ on slow-motion exports.
    rate = nominal_fps if capture_fps is None else capture_fps
    if not 0 < rate < np.inf:
        raise ValueError("Capture FPS must be finite and positive")
    eff_fps = rate * (n_unique - 1) / (n - 1) if n_unique > 1 else rate

    pts = np.asarray(timestamps, dtype=float)
    valid_pts = (capture_fps is None and n > 1 and pts.shape == (n,)
                 and np.isfinite(pts).all() and np.all(np.diff(pts) > 0))
    variable = valid_pts and np.max(np.abs(np.diff(pts)*rate-1)) > .08
    cadence = None
    if capture_fps is None and n_unique == n and not variable:
        from .cadence import detect_cadence
        cadence = detect_cadence(frames)
    if cadence:
        source = "optical_flow"
        pattern = cadence["pattern"]
        unit = 1. / (eff_fps * float(np.mean(pattern)))
        t_true = np.r_[0, np.cumsum(np.resize(pattern, n-1))] * unit
        cadence["intervals_ms"] = [round(1000*unit*p, 4) for p in pattern]
    elif (valid_pts or n_unique == n or is_dup[-1] or n_unique < 3
          or np.ptp(np.diff(np.flatnonzero(~is_dup))) > 1):
        source = "presentation" if valid_pts else "capture" if capture_fps else "nominal"
        clock = pts-pts[0] if valid_pts else np.arange(n)/rate
        # A repeated image adds no observation but time continues to elapse.
        # In particular a freeze at the end must never stretch the run-up.
        t_true = clock[np.maximum.accumulate(np.where(is_dup, 0, np.arange(n)))]
        if n_unique > 1:
            eff_fps = 1. / np.median(np.diff(clock))
    else:
        # Untimestamped, evenly distributed pulldown retains the supplied duration.
        source = "uniform"
        t_true = (np.arange(n) - np.cumsum(is_dup)) / eff_fps

    return {
        "time_source": source,
        "nominal_fps": float(nominal_fps),
        "capture_fps": float(rate),
        "effective_fps": float(eff_fps),
        "n_duplicates": int(np.sum(is_dup)),
        "cadence": cadence,
        "is_dup": is_dup,
        "t_true": t_true,
    }


def exposure_interval(timing, frame):
    """Conservative local spacing for a reviewed event between distinct pictures."""
    times = np.asarray(timing["t_true"])
    valid = np.flatnonzero(~np.asarray(timing["is_dup"], bool))
    j = int(np.searchsorted(valid, frame))
    gaps = [abs(times[i]-times[frame]) for i in valid[max(0, j-1):j+2] if i != frame]
    return max(gaps, default=1./timing["effective_fps"])


def integrate_rk4_drag(
    r0: np.ndarray,
    v0: np.ndarray,
    t_eval: np.ndarray,
    k_d: float = DEFAULT_KD_LEATHER,
    a_swing_x: float = 0.0,
    dt_step: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dr/dt = v, dv/dt = g - k_d*|v|*v + [a_swing_x, 0, 0] via RK4."""
    t_eval = np.asarray(t_eval, dtype=np.float64)
    if len(t_eval) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))

    order = np.argsort(t_eval)
    t_sorted = t_eval[order]
    t_max = float(max(0.0, t_sorted[-1]))
    n_steps = max(1, int(np.ceil(t_max / dt_step)))
    h = t_max / n_steps if t_max > 0 else 0.0

    grid_t = np.linspace(0.0, t_max, n_steps + 1)
    grid_r = np.zeros((n_steps + 1, 3), dtype=np.float64)
    grid_v = np.zeros((n_steps + 1, 3), dtype=np.float64)
    grid_r[0] = r0
    grid_v[0] = v0
    a_ext = np.array([a_swing_x, 0.0, -9.81], dtype=np.float64)

    def acc(v):
        spd = float(np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
        return a_ext - (k_d * spd) * v

    r, v = r0.copy(), v0.copy()
    for i in range(n_steps):
        k1_r, k1_v = v, acc(v)
        v2 = v + 0.5 * h * k1_v
        k2_r, k2_v = v2, acc(v2)
        v3 = v + 0.5 * h * k2_v
        k3_r, k3_v = v3, acc(v3)
        v4 = v + h * k3_v
        k4_r, k4_v = v4, acc(v4)
        r = r + (h / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        v = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        grid_r[i + 1] = r
        grid_v[i + 1] = v

    pos_sorted = np.zeros((len(t_sorted), 3), dtype=np.float64)
    vel_sorted = np.zeros((len(t_sorted), 3), dtype=np.float64)
    for d in range(3):
        pos_sorted[:, d] = np.interp(t_sorted, grid_t, grid_r[:, d])
        vel_sorted[:, d] = np.interp(t_sorted, grid_t, grid_v[:, d])

    pos = np.empty_like(pos_sorted)
    vel = np.empty_like(vel_sorted)
    pos[order] = pos_sorted
    vel[order] = vel_sorted
    return pos, vel


def find_bounce_rk4(
    r0: np.ndarray,
    v0: np.ndarray,
    k_d: float = DEFAULT_KD_LEATHER,
    a_swing_x: float = 0.0,
    t_max: float = 1.2,
    dt_step: float = 0.004,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact continuous bounce root z(t_b) == BALL_RADIUS_M via RK4 + linear interpolation."""
    n_steps = int(np.ceil(t_max / dt_step))
    h = t_max / n_steps
    a_ext = np.array([a_swing_x, 0.0, -9.81], dtype=np.float64)

    def acc(v):
        spd = float(np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
        return a_ext - (k_d * spd) * v

    r, v, t = r0.copy(), v0.copy(), 0.0
    for _ in range(n_steps):
        r_prev, v_prev, t_prev = r.copy(), v.copy(), t
        k1_r, k1_v = v, acc(v)
        v2 = v + 0.5 * h * k1_v
        k2_r, k2_v = v2, acc(v2)
        v3 = v + 0.5 * h * k2_v
        k3_r, k3_v = v3, acc(v3)
        v4 = v + h * k3_v
        k4_r, k4_v = v4, acc(v4)
        r = r + (h / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        v = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t += h
        if r[2] <= BALL_RADIUS_M and r_prev[2] > BALL_RADIUS_M:
            al = (r_prev[2] - BALL_RADIUS_M) / max(1e-9, r_prev[2] - r[2])
            tb = t_prev + al * h
            rb = (1.0 - al) * r_prev + al * r
            rb[2] = BALL_RADIUS_M
            vb = (1.0 - al) * v_prev + al * v
            return float(tb), rb, vb
    return float(t), r, v


def project_per_frame(pos_3d: np.ndarray, frames_idx: np.ndarray, cal: dict) -> np.ndarray:
    """Project each 3D point through its exact per-frame interpolated camera pose (R_i, t_i)."""
    K, dist = cal["K"], cal["dist"]
    rvecs, tvecs = cal["rvecs"], cal["tvecs"]
    n_tot = len(rvecs)
    out = np.zeros((len(pos_3d), 2), dtype=np.float64)
    for i, (p3, fidx) in enumerate(zip(pos_3d, frames_idx)):
        fi = int(np.clip(fidx, 0, n_tot - 1))
        pr, _ = cv2.projectPoints(p3.reshape(1, 1, 3), rvecs[fi], tvecs[fi], K, dist)
        out[i] = pr.ravel()
    return out


def _reject_stump_relative_static(
    cands_by_frame: dict[int, list[dict]],
    cal: dict,
    timing: dict,
    pitch_length_m: float = DEFAULT_PITCH_LENGTH,
    static_rad: float = 10.0,
) -> dict[int, list[dict]]:
    """
    Reject stationary false positives in FAR-STUMP-RELATIVE coordinates (survives panning cameras!)
    and drop exact duplicate frames from optimization.
    """
    K, dist = cal["K"], cal["dist"]
    is_dup = timing["is_dup"]
    far_ref = {}
    rel_pts = []
    for f, ds in cands_by_frame.items():
        if is_dup[f]:
            continue
        pr, _ = cv2.projectPoints(np.array([[0.0, pitch_length_m, 0.0]]), cal["rvecs"][f], cal["tvecs"][f], K, dist)
        fx, fy = pr.ravel()
        far_ref[f] = (fx, fy)
        for d in ds:
            rel_pts.append((f, d["u"] - fx, d["v"] - fy))

    if len(rel_pts) < 8:
        return {f: ds for f, ds in cands_by_frame.items() if not is_dup[f]}

    n_active = max(1, len(far_ref))
    thresh = max(5, int(0.18 * n_active))
    static_centers = []
    for _, rx, ry in rel_pts:
        cnt = sum(1 for _, ox, oy in rel_pts if abs(rx - ox) < static_rad and abs(ry - oy) < static_rad)
        if cnt >= thresh:
            if all(np.hypot(rx - sx, ry - sy) > static_rad for sx, sy in static_centers):
                static_centers.append((rx, ry))

    cleaned = {}
    for f, ds in cands_by_frame.items():
        if is_dup[f]:
            continue
        fx, fy = far_ref[f]
        keep = [
            d for d in ds
            if all(np.hypot((d["u"] - fx) - sx, (d["v"] - fy) - sy) > static_rad for sx, sy in static_centers)
        ]
        if keep:
            cleaned[f] = keep
    return cleaned


def _extract_candidate_chains(
    cands_by_frame: dict[int, list[dict]],
    timing: dict,
    max_gap_sec: float = 0.18,
    min_chain_len: int = 4,
) -> list[list[dict]]:
    """
    Extract disjoint smooth 2D trajectory chains (length >= min_chain_len) with tight
    kinematic gating, returning top candidate chains sorted by length & confidence.
    """
    t_true = timing["t_true"]
    nodes = [d for f in sorted(cands_by_frame.keys()) for d in cands_by_frame[f]]
    if not nodes:
        return []

    used = set()
    chains = []
    for _ in range(6):
        rem = [i for i in range(len(nodes)) if i not in used]
        if len(rem) < min_chain_len:
            break
        M = len(rem)
        dp = np.array([0.4 + nodes[idx]["conf"] for idx in rem], dtype=np.float64)
        parent = np.full(M, -1, dtype=np.int32)

        for j in range(M):
            nj = nodes[rem[j]]
            tj, uj, vj = t_true[nj["frame"]], nj["u"], nj["v"]
            best_s, best_p = dp[j], -1
            for i in range(j - 1, -1, -1):
                ni = nodes[rem[i]]
                dt = tj - t_true[ni["frame"]]
                if dt <= 1e-4:
                    continue
                if dt > max_gap_sec:
                    break
                dist_px = float(np.hypot(uj - ni["u"], vj - ni["v"]))
                if dist_px > (85.0 * (dt / 0.04) + 14.0):
                    continue
                if dist_px < 1.5:
                    continue
                vel_pen = 0.0
                pi = parent[i]
                if pi >= 0:
                    np_i = nodes[rem[pi]]
                    dt_prev = max(1e-3, t_true[ni["frame"]] - t_true[np_i["frame"]])
                    vx_p = (ni["u"] - np_i["u"]) / dt_prev
                    vy_p = (ni["v"] - np_i["v"]) / dt_prev
                    err = float(np.hypot(uj - (ni["u"] + vx_p * dt), vj - (ni["v"] + vy_p * dt)))
                    if err > 55.0 * (dt / 0.04) + 12.0:
                        continue
                    vel_pen = 0.02 * err
                cand_s = dp[i] + 1.0 + 0.8 * nj["conf"] - 1.2 * dt - vel_pen
                if cand_s > best_s:
                    best_s, best_p = cand_s, i
            dp[j], parent[j] = best_s, best_p

        end_j = int(np.argmax(dp))
        ch_local = []
        cur = end_j
        while cur >= 0:
            ch_local.append(rem[cur])
            cur = int(parent[cur])
        ch_local.reverse()
        if len(ch_local) < min_chain_len:
            break
        chains.append([nodes[idx] for idx in ch_local])
        for idx in ch_local:
            used.add(idx)
    return chains


class RK4DragPhysicsDRS:
    def __init__(
        self,
        pitch_length_m: float = DEFAULT_PITCH_LENGTH,
        k_d: float = DEFAULT_KD_LEATHER,
        batter_hand: str = "RHB",
        trim_tail: bool = False,
        contact_frame: int | None = None,
        contact_depth_m: float | None = None,
        contact_depth_sigma_m: float | None = None,
    ):
        self.pitch_length_m = pitch_length_m
        self.k_d = k_d
        self.batter_hand = batter_hand.upper()
        self.trim_tail = trim_tail
        self.contact_frame = contact_frame
        self.measured_depth = None
        if contact_depth_m is not None or contact_depth_sigma_m is not None:
            if (contact_frame is None or contact_depth_m is None or contact_depth_sigma_m is None
                    or not 0 < contact_depth_m < pitch_length_m or not 0 < contact_depth_sigma_m < np.inf):
                raise ValueError("Invalid measured depth, uncertainty or missing contact frame")
            self.measured_depth = dict(target_from_stumps_m=contact_depth_m, depth_sigma_m=contact_depth_sigma_m)

    def _fit_pre_subset(
        self,
        ts: np.ndarray,
        fidxs: np.ndarray,
        uvs: np.ndarray,
        wts: np.ndarray,
        cal: dict,
        release_y_bounds: tuple[float, float],
        fit_swing: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Fit (r0, v0, a_swing_x) via RK4 drag + soft_l1 on a subset of observations."""
        def res_fn(p):
            ax = float(p[6]) if fit_swing else 0.0
            pos, _ = integrate_rk4_drag(p[:3], p[3:6], ts, k_d=self.k_d, a_swing_x=ax)
            pr = project_per_frame(pos, fidxs, cal)
            if fit_swing:
                return np.concatenate([((pr - uvs) * wts[:, None]).ravel(), [ax * 0.45]])
            return ((pr - uvs) * wts[:, None]).ravel()

        if fit_swing:
            x0 = np.array([-0.25, min(2.0, float(np.mean(release_y_bounds))), 1.90, 0.15, 28.0, -2.5, 0.0], dtype=np.float64)
            lb = np.array([-1.8, release_y_bounds[0], 1.15, -5.0, 12.0, -10.0, -3.5], dtype=np.float64)
            ub = np.array([ 1.8, release_y_bounds[1], 2.60,  5.0, 46.0,   5.5,  3.5], dtype=np.float64)
        else:
            x0 = np.array([-0.25, min(2.0, float(np.mean(release_y_bounds))), 1.90, 0.15, 28.0, -2.5], dtype=np.float64)
            lb = np.array([-1.8, release_y_bounds[0], 1.15, -5.0, 12.0, -10.0], dtype=np.float64)
            ub = np.array([ 1.8, release_y_bounds[1], 2.60,  5.0, 46.0,   5.5], dtype=np.float64)
        sol = least_squares(res_fn, np.clip(x0, lb + 1e-3, ub - 1e-3), bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=80)
        return sol.x[:3], sol.x[3:6], (float(sol.x[6]) if fit_swing else 0.0)

    def fit_pre_bounce_ransac(
        self,
        cands_by_frame: dict[int, list[dict]],
        cal: dict,
        timing: dict,
        release_y_bounds: tuple[float, float] = (0.30, 6.50),
    ) -> dict:
        """
        Evaluate candidate chains with minimal-subset RANSAC + RK4 drag physics,
        automatically selecting the true bowler-to-batter delivery arc and solving
        continuous bounce time t_b.
        """
        t_true = timing["t_true"]
        cleaned = _reject_stump_relative_static(cands_by_frame, cal, timing, pitch_length_m=self.pitch_length_m)
        chains = _extract_candidate_chains(cleaned, timing, max_gap_sec=0.18, min_chain_len=4)
        if self.trim_tail:
            chains = [trim_chain_tail(chain, t_true) for chain in chains]
        if not chains:
            raise TrackingUnavailable("No valid smooth 2D ball chains found")

        rng = np.random.default_rng(7)
        best_fit = None
        best_score = -1e9
        for chain in chains:
            vs = np.array([d["v"] for d in chain])
            # Candidate bounce split: global max v (lowest point on screen)
            b_idx = int(np.argmax(vs[2:])) + 2 if len(vs) > 4 else len(vs) - 1
            pre_chain = chain[:max(4, b_idx + 1)]
            apex_idx = int(np.argmin(vs[:max(1, b_idx - 1)]))
            max_trim = max(0, len(pre_chain) - 4)
            cand_starts = sorted(set([0, min(apex_idx, max_trim), min(apex_idx + 1, max_trim)] +
                                     list(range(0, max_trim + 1, max(1, max_trim // 4)))))

            for trim_s in cand_starts:
                dv_drop = pre_chain[-1]["v"] - pre_chain[trim_s]["v"]
                if dv_drop < 28.0:
                    continue
                sub = pre_chain[trim_s:]
                if len(sub) < 4:
                    break
                f0 = sub[0]["frame"]
                t0_abs = float(t_true[f0])
                ts = np.array([t_true[d["frame"]] - t0_abs for d in sub], dtype=np.float64)
                fidxs = np.array([d["frame"] for d in sub], dtype=np.int32)
                uvs = np.array([[d["u"], d["v"]] for d in sub], dtype=np.float64)
                wts = np.array([np.sqrt(max(0.15, d["conf"])) / max(0.8, d["sigma"]) for d in sub], dtype=np.float64)

                # Build hypothesis subsets: full sub + minimal 3/4-point RANSAC trials
                hyp_indices = [np.arange(len(sub))]
                if len(sub) >= 5:
                    # Deterministic anchor triplet/quadruplet + up to 6 random minimal subsets
                    hyp_indices.append(np.unique(np.linspace(0, len(sub) - 1, 4, dtype=int)))
                    for _ in range(min(6, len(sub))):
                        idx_s = np.sort(rng.choice(len(sub), size=min(4, len(sub)), replace=False))
                        hyp_indices.append(idx_s)

                best_inlier_mask = None
                best_inlier_cnt = 0
                best_hyp_rmse = 1e9
                for h_idx in hyp_indices:
                    r0_h, v0_h, ax_h = self._fit_pre_subset(
                        ts[h_idx], fidxs[h_idx], uvs[h_idx], wts[h_idx], cal,
                        release_y_bounds, fit_swing=(len(h_idx) >= 5),
                    )
                    pos_h, _ = integrate_rk4_drag(r0_h, v0_h, ts, k_d=self.k_d, a_swing_x=ax_h)
                    pr_h = project_per_frame(pos_h, fidxs, cal)
                    errs_h = np.linalg.norm(pr_h - uvs, axis=1)
                    mask_h = errs_h < 6.5
                    cnt_h = int(mask_h.sum())
                    rmse_h = float(np.sqrt(np.mean(errs_h[mask_h] ** 2))) if cnt_h > 0 else 1e9
                    if cnt_h > best_inlier_cnt or (cnt_h == best_inlier_cnt and rmse_h < best_hyp_rmse):
                        best_inlier_cnt = cnt_h
                        best_hyp_rmse = rmse_h
                        best_inlier_mask = mask_h

                if best_inlier_mask is None or best_inlier_cnt < 4:
                    continue

                # Final RK4 soft_l1 refinement on the consensus inliers
                in_idx = np.where(best_inlier_mask)[0]
                r0, v0, ax = self._fit_pre_subset(
                    ts[in_idx], fidxs[in_idx], uvs[in_idx], wts[in_idx], cal,
                    release_y_bounds, fit_swing=(len(in_idx) >= 5),
                )
                pos, _ = integrate_rk4_drag(r0, v0, ts[in_idx], k_d=self.k_d, a_swing_x=ax)
                pr = project_per_frame(pos, fidxs[in_idx], cal)
                errs = np.linalg.norm(pr - uvs[in_idx], axis=1)
                tb_rel, rb, v_imp = find_bounce_rk4(r0, v0, k_d=self.k_d, a_swing_x=ax)

                # Physical delivery sanity check: bounces on pitch before stumps
                if not (3.0 <= rb[1] <= self.pitch_length_m + 0.8 and abs(rb[0]) <= 2.5 and v_imp[2] < -2.5):
                    continue
                # POC ground-contact check. The integrator returns its last
                # point even when it runs out of time before the bounce.
                if abs(rb[2] - BALL_RADIUS_M) > 0.02:
                    continue
                supported = errs < 6.0
                if not supported.any():
                    continue
                last = np.flatnonzero(supported)[-1]
                if pos[last, 2] > .95 and tb_rel - ts[in_idx[last]] > .05:
                    continue
                inliers = int(supported.sum())
                if inliers < 4:
                    continue
                rmse = float(np.sqrt(np.mean(errs ** 2)))
                inlier_sub = [sub[i] for i in in_idx[supported]]
                score = inliers * 4.0 - rmse * 1.5 + float(np.mean([d["conf"] for d in inlier_sub])) * 3.0 + 0.04 * min(150.0, dv_drop)
                if score > best_score:
                    best_score = score
                    best_fit = {
                        "f0": int(f0), "t0_abs": t0_abs,
                        "r0": r0, "v0": v0, "a_swing_x": ax,
                        "t_bounce_rel": tb_rel, "t_bounce_abs": t0_abs + tb_rel,
                        "r_bounce": rb, "v_at_bounce": v_imp,
                        "pre_inliers": inlier_sub,
                        "full_chain": chain,
                        "rmse_px": rmse,
                    }

        if best_fit is None:
            raise TrackingUnavailable("No physically valid bowler-to-batter trajectory found")
        return best_fit

    def fit_joint_drs(
        self,
        pre_fit: dict,
        all_cands: dict[int, list[dict]],
        cal: dict,
        timing: dict,
        batter_pad_info: dict | None = None,
        observed_bounce_time: float | None = None,
        recovery_velocity: np.ndarray | None = None,
        contact_constraint: dict | None = None,
    ) -> dict:
        """
        Pass 2 Joint Coupled RK4 Drag + Bounce + Impact Truncation +
        Handedness-Aware LBW geometry + Symmetric PSD Jacobian Covariance Propagation.
        """
        t_true = timing["t_true"]
        is_dup = timing["is_dup"]
        f0 = pre_fit["f0"]
        t0_abs = pre_fit["t0_abs"]
        tb_est = pre_fit["t_bounce_rel"]
        rb_est = pre_fit["r_bounce"]
        v_imp_est = pre_fit["v_at_bounce"]
        if observed_bounce_time is None:
            observed_bounce_time = pre_fit.get("observed_turn")

        if self.contact_frame is not None:
            if not 0 <= self.contact_frame < len(t_true) or is_dup[self.contact_frame]:
                raise TrackingUnavailable("Reviewed contact needs a distinct exposure")
            if t_true[self.contact_frame] <= t0_abs + tb_est:
                raise TrackingUnavailable("Reviewed contact precedes the fitted bounce")
            all_cands = {i: row for i, row in all_cands.items() if i <= self.contact_frame}
            if self.measured_depth:
                if contact_constraint is not None:
                    raise TrackingUnavailable("Conflicting contact depth constraints")
                contact_constraint = dict(self.measured_depth, time_s=float(t_true[self.contact_frame]))

        # 1) Gather all unique-frame pre-bounce inliers within 7 px of pre_fit
        pre_inliers = []
        for fidx in sorted(all_cands.keys()):
            if is_dup[fidx] or fidx < f0:
                continue
            tm = float(t_true[fidx] - t0_abs)
            if tm > tb_est:
                break
            p3, _ = integrate_rk4_drag(pre_fit["r0"], pre_fit["v0"], np.array([tm]), k_d=self.k_d, a_swing_x=pre_fit["a_swing_x"])
            pr = project_per_frame(p3, np.array([fidx]), cal)[0]
            best_c, best_d = None, 7.0
            for c in all_cands[fidx]:
                d = float(np.hypot(c["u"] - pr[0], c["v"] - pr[1]))
                if d < best_d:
                    best_d, best_c = d, c
            if best_c is not None:
                pre_inliers.append(best_c)

        # Drop pre-release run-up detections separated by a >0.16s gap from the main flight
        for idx_g in range(len(pre_inliers) - 4, 0, -1):
            if (t_true[pre_inliers[idx_g]["frame"]] - t_true[pre_inliers[idx_g - 1]["frame"]]) > 0.16:
                pre_inliers = pre_inliers[idx_g:]
                f0 = pre_inliers[0]["frame"]
                t0_abs = float(t_true[f0])
                tb_est = pre_fit["t_bounce_abs"] - t0_abs
                break

        # 2) Harvest unique-frame post-bounce candidates inside feasible post-bounce cone
        v1_prior = np.array([v_imp_est[0] * 0.90, v_imp_est[1] * 0.86, max(1.0, -v_imp_est[2] * 0.56)], dtype=np.float64)
        if recovery_velocity is not None:
            v1_prior = np.asarray(recovery_velocity, dtype=float)
        rows = []
        for fidx in sorted(all_cands.keys()):
            if is_dup[fidx]:
                continue
            dt = float(t_true[fidx] - (t0_abs + tb_est))
            if dt <= 0.005:
                continue
            p3, _ = integrate_rk4_drag(rb_est, v1_prior, np.array([dt]), k_d=self.k_d, a_swing_x=0.0)
            if p3[0, 1] > self.pitch_length_m + 0.4:
                break
            pr = project_per_frame(p3, np.array([fidx]), cal)[0]
            depth = cv2.Rodrigues(cal["rvecs"][fidx])[0][2] @ p3[0] + np.ravel(cal["tvecs"][fidx])[2]
            diameter = max(2., 2 * BALL_RADIUS_M * cal["K"][0, 0] / max(.1, depth))
            near = []
            for c in all_cands[fidx]:
                # A crossing player can produce strong motion inside a hidden
                # bounce. Only independent detector evidence may fill this gap.
                if ("recovered_bracket" in pre_fit and fidx < pre_fit["recovered_bracket"][1]
                        and c["source"] not in DETECTOR_SOURCES):
                    continue
                w, h = c.get("bw", diameter), c.get("bh", diameter)
                streak = recovery_velocity is not None and c.get("axis") is not None and c["source"].startswith("recovery_")
                if not streak and (max(w, h) > 2.8 * min(w, h) or not .32 * diameter <= max(w, h) <= 2.8 * diameter):
                    continue
                # The projected cone widens with flight time and apparent ball size.
                radius = np.clip(diameter * (1.6 + 14.*dt), 12., 65.)
                if "motion" in c["source"]:
                    radius = min(radius, 2. * diameter, 18.)
                if np.hypot(c["u"] - pr[0], c["v"] - pr[1]) < radius:
                    near.append(c)
            if near:
                rows.append((fidx, pr, diameter, p3[0, 1], near))

        # 3) Associate competing detections using the actual exposure intervals.
        from .temporal_tracking import adaptive_track
        post_inliers, impact_frame = adaptive_track(
            rows, t_true, t0_abs + tb_est, self.pitch_length_m - MAX_IMPACT_DISTANCE)
        impact_source = "trajectory_change" if impact_frame is not None else "last_observation"
        if self.contact_frame is not None:
            if impact_frame is not None and impact_frame < self.contact_frame:
                raise TrackingUnavailable("Earlier trajectory change conflicts with reviewed contact")
            impact_frame = self.contact_frame
            impact_source = "reviewed_frame"

        # 4) Joint Coupled RK4 Nonlinear Least Squares
        if len(pre_inliers) < 5 or len(post_inliers) < 3:
            raise TrackingUnavailable(
                f"Insufficient ball track ({len(pre_inliers)} pre, {len(post_inliers)} post, need 5 and 3)")
        if all("motion" in c["source"] for c in post_inliers):
            raise TrackingUnavailable("Motion-only post-bounce track")
        all_inliers = pre_inliers + post_inliers
        ts_all = np.array([t_true[d["frame"]] - t0_abs for d in all_inliers], dtype=np.float64)
        fidxs_all = np.array([d["frame"] for d in all_inliers], dtype=np.int32)
        uvs_all = np.array([[d["u"], d["v"]] for d in all_inliers], dtype=np.float64)
        wts_all = np.array([np.sqrt(max(0.15, d["conf"])) / max(0.8, d["sigma"]) for d in all_inliers], dtype=np.float64)

        def eval_full_curve(p):
            r0, v0, ax, v1 = p[:3], p[3:6], float(p[6]), p[7:10]
            tb, rb, v_imp = find_bounce_rk4(r0, v0, k_d=self.k_d, a_swing_x=ax)
            pre_mask = ts_all <= tb
            post_mask = ~pre_mask
            pos = np.zeros((len(ts_all), 3), dtype=np.float64)
            if np.any(pre_mask):
                pos[pre_mask], _ = integrate_rk4_drag(r0, v0, ts_all[pre_mask], k_d=self.k_d, a_swing_x=ax)
            if np.any(post_mask):
                pos[post_mask], _ = integrate_rk4_drag(rb, v1, ts_all[post_mask] - tb, k_d=self.k_d, a_swing_x=0.0)
            return pos, tb, rb, v_imp

        def res_joint(p):
            pos, tb, rb, v_imp = eval_full_curve(p)
            pr = project_per_frame(pos, fidxs_all, cal)
            data_res = ((pr - uvs_all) * wts_all[:, None]).ravel()
            v1 = p[7:10]
            ez = v1[2] / max(0.5, -v_imp[2])
            fric = v1[1] / max(5.0, v_imp[1])
            dev_rad = np.arctan2(v1[0], v1[1]) - np.arctan2(v_imp[0], v_imp[1])
            reg_scale = 0.8 if len(post_inliers) >= 4 else (1.6 if len(post_inliers) >= 2 else 3.5)
            priors = np.array([
                p[6] * 0.45,
                (ez - 0.56) * 3.5 * reg_scale,
                (fric - 0.86) * 4.5 * reg_scale,
                dev_rad * 3.5 * reg_scale,
            ], dtype=np.float64)
            # A measured turn or a reviewed bounce on the exposure timeline.
            if observed_bounce_time is not None:
                priors = np.append(priors, (t0_abs + tb - observed_bounce_time) * timing["effective_fps"] * 4)
            if contact_constraint is not None:
                dt = max(0.,contact_constraint["time_s"]-t0_abs-tb)
                ball = integrate_rk4_drag(rb,v1,np.array([dt]),k_d=self.k_d)[0][0]
                error = self.pitch_length_m-ball[1]-contact_constraint["target_from_stumps_m"]
                priors = np.append(priors,error/contact_constraint["depth_sigma_m"])
            cue = pre_fit.get("release_cue")
            if cue and f0 == pre_fit["f0"]:
                # The hand may have released anywhere between the exposures.
                release_y = p[1] - .5*cue["interval_s"]*p[4]
                priors = np.append(priors,(release_y-cue["ankle_y_m"])/cue["sigma_m"])
            return np.concatenate([data_res, priors])

        x0 = np.concatenate([pre_fit["r0"], pre_fit["v0"], [pre_fit["a_swing_x"]], v1_prior])
        lb = np.array([-1.8, 0.30, 1.10, -5.0, 12.0, -10.0, -3.5, -6.0,  9.0,  0.4])
        ub = np.array([ 1.8, 8.50, 2.60,  5.0, 44.0,   5.5,  3.5,  6.0, 40.0, 10.0])
        sol = least_squares(res_joint, np.clip(x0, lb + 1e-3, ub - 1e-3), bounds=(lb, ub), loss="soft_l1", f_scale=2.0)

        p_opt = sol.x
        pos_fit, tb, rb, v_imp = eval_full_curve(p_opt)
        pr_fit = project_per_frame(pos_fit, fidxs_all, cal)
        errs = np.linalg.norm(pr_fit - uvs_all, axis=1)
        r0_opt, v0_opt, ax_opt, v1_opt = p_opt[:3], p_opt[3:6], float(p_opt[6]), p_opt[7:10]

        # 5) Impact Point & Forward Projection to Batter's Stumps
        t_stumps_post, r_stumps, v_stumps = self._propagate_to_y(rb, v1_opt, self.pitch_length_m)
        if impact_frame is None:
            # No confirmed contact. Split at the last supported approach sample,
            # never at an assumed stance depth or on a duplicated exposure.
            supported = [int(i) for i, error, t in zip(fidxs_all, errs, ts_all)
                         if tb < t < tb+t_stumps_post and error <= 7. and not is_dup[i]]
            if not supported:
                raise TrackingUnavailable("No supported approach before the wicket plane")
            impact_frame = max(supported)
        t_imp_post = float(t_true[impact_frame] - (t0_abs + tb))
        if not 0 < t_imp_post < t_stumps_post:
            raise TrackingUnavailable("Contact or approach outside the post-bounce flight")
        r_impact = integrate_rk4_drag(rb,v1_opt,np.array([t_imp_post]),k_d=self.k_d)[0][0]

        # 6) Symmetric PSD Jacobian Covariance Propagation
        cov_info = self._compute_stump_covariance(sol, p_opt, len(uvs_all)*2,
                                                 tb+t_imp_post, exposure_interval(timing, impact_frame))

        if not sol.success or t0_abs + tb + t_imp_post > t_true[-1] + .5 / timing["effective_fps"]:
            raise TrackingUnavailable("Unconverged fit or impact beyond the video")

        # Back-propagate speed to popping crease (Y=1.22m) if first tracked frame is downstream of release
        dy_back = max(0.0, float(r0_opt[1] - 1.22))
        v0_mag = float(np.linalg.norm(v0_opt))
        v_rel_mag = v0_mag * float(np.exp(self.k_d * dy_back))
        rel_speed_kmh = v_rel_mag * 3.6
        arr_speed_kmh = float(np.linalg.norm(v_stumps) * 3.6)
        seam_deg = float(np.degrees(np.arctan2(v1_opt[0], v1_opt[1]) - np.arctan2(v_imp[0], v_imp[1])))

        t_pre_d = np.linspace(0.0, tb, 45)
        pts_pre, _ = integrate_rk4_drag(r0_opt, v0_opt, t_pre_d, k_d=self.k_d, a_swing_x=ax_opt)
        t_post_d = np.linspace(0.0, min(t_imp_post, t_stumps_post), 25)
        pts_post, _ = integrate_rk4_drag(rb, v1_opt, t_post_d, k_d=self.k_d, a_swing_x=0.0)
        t_proj_d = np.linspace(min(t_imp_post, t_stumps_post), t_stumps_post, 25)
        pts_proj, _ = integrate_rk4_drag(rb, v1_opt, t_proj_d, k_d=self.k_d, a_swing_x=0.0)

        result = {
            "f0": int(f0),
            "t0_abs": float(t0_abs),
            "t_bounce_rel": float(tb),
            "t_bounce_abs": float(t0_abs + tb),
            "t_impact_rel": float(tb + t_imp_post),
            "impact_frame": int(impact_frame),
            "impact_source": impact_source,
            "post_bounce_tracked": True,
            "decision_basis": "unverified_geometry",
            "t_stumps_rel": float(tb + t_stumps_post),
            "r0": r0_opt.tolist(),
            "v0": v0_opt.tolist(),
            "a_swing_x": ax_opt,
            "r_bounce": rb.tolist(),
            "v_at_bounce": v_imp.tolist(),
            "v1": v1_opt.tolist(),
            "r_impact": r_impact.tolist(),
            "r_stumps": r_stumps.tolist(),
            "release_speed_kmh": rel_speed_kmh,
            "arrival_speed_kmh": arr_speed_kmh,
            "bounce_dist_from_stumps_m": float(self.pitch_length_m - rb[1]),
            "impact_dist_from_stumps_m": float(self.pitch_length_m - r_impact[1]),
            "seam_deviation_deg": seam_deg,
            "cor_z": float(v1_opt[2] / max(0.5, -v_imp[2])),
            "batter_hand": self.batter_hand,
            "uncertainty": cov_info,
            "rmse_px": float(np.sqrt(np.mean(errs ** 2))),
            "max_err_px": float(np.max(errs)),
            "n_pre_inliers": len(pre_inliers),
            "n_post_inliers": len(post_inliers),
            "inliers": [
                {
                    "frame": int(d["frame"]), "t_true": float(t_true[d["frame"]]),
                    "u": float(d["u"]), "v": float(d["v"]),
                    "u_fit": float(pr_fit[i, 0]), "v_fit": float(pr_fit[i, 1]),
                    "err_px": float(errs[i]), "source": d["source"],
                    "sigma": float(d["sigma"]), "conf": float(d["conf"]),
                    **{key: d[key] for key in ("scale", "other_scales", "bracket") if key in d},
                    "phase": "pre" if i < len(pre_inliers) else "post",
                }
                for i, d in enumerate(all_inliers)
            ],
            "curves_3d": {
                "pre_bounce": pts_pre.tolist(),
                "post_to_impact": pts_post.tolist(),
                "projected_to_stumps": pts_proj.tolist(),
            },
        }

        if self.measured_depth:
            residual = result["impact_dist_from_stumps_m"] - self.measured_depth["target_from_stumps_m"]
            if abs(residual) > 3*self.measured_depth["depth_sigma_m"]:
                raise TrackingUnavailable("Reviewed depth conflicts with fitted contact")
            result["measured_depth"] = dict(self.measured_depth, residual_m=residual)
        if "recovered_bracket" in pre_fit:
            result["recovered_bracket"] = list(pre_fit["recovered_bracket"])
        # Retain the same timing and release evidence for an optional contact refit.
        if observed_bounce_time is not None:
            result["observed_bounce_time"] = float(observed_bounce_time)
        if "observed_turn" in pre_fit:
            result["observed_turn"] = float(pre_fit["observed_turn"])
            result["bounce_anchor"] = np.asarray(pre_fit["bounce_anchor"]).tolist()
        if pre_fit.get("release_cue") and f0 == pre_fit["f0"]:
            result["release_cue"] = pre_fit["release_cue"]
        issues = tracking_issues(result, cal)
        if "observed_turn" in pre_fit:
            if (abs(result["t_bounce_abs"]-pre_fit["observed_turn"]) > .75/timing["effective_fps"]
                    or np.linalg.norm(rb-pre_fit["bounce_anchor"]) > .5):
                issues.append("Final bounce disagrees with the observed change in direction")
            from .temporal_tracking import bracketed
            post = [d for d in result["inliers"] if d["phase"] == "post" and d["err_px"] <= 7.
                    and d["t_true"] > result["t_bounce_abs"] and d["frame"] <= impact_frame]
            for obs in post:
                if obs["source"] != "recovery_bracketed_motion":
                    continue
                i = obs["frame"]
                depth = cv2.Rodrigues(cal["rvecs"][i])[0][2] @ rb + cal["tvecs"][i].ravel()[2]
                size = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
                if not bracketed(obs,post,t_true,size):
                    issues.append("Motion lacks detector support on both sides")
        if issues:
            raise TrackingUnavailable(" | ".join(issues))
        geometry = self._evaluate_icc_lbw(rb, r_impact, r_stumps)
        result["verdict"] = dict(geometry, decision="NO CALL")
        return result

    def _propagate_to_y(self, r_start: np.ndarray, v_start: np.ndarray, y_target: float) -> tuple[float, np.ndarray, np.ndarray]:
        t_grid = np.linspace(0.0, 1.0, 251)
        pos, vel = integrate_rk4_drag(r_start, v_start, t_grid, k_d=self.k_d, a_swing_x=0.0)
        idx = int(np.searchsorted(pos[:, 1], y_target))
        if idx <= 0:
            return 0.0, pos[0], vel[0]
        if idx >= len(t_grid):
            return float(t_grid[-1]), pos[-1], vel[-1]
        y0, y1 = pos[idx - 1, 1], pos[idx, 1]
        al = (y_target - y0) / max(1e-9, y1 - y0)
        return (
            float((1.0 - al) * t_grid[idx - 1] + al * t_grid[idx]),
            (1.0 - al) * pos[idx - 1] + al * pos[idx],
            (1.0 - al) * vel[idx - 1] + al * vel[idx],
        )

    def _stumps_xz_from_params(self, p: np.ndarray) -> np.ndarray:
        tb, rb, _ = find_bounce_rk4(p[:3], p[3:6], k_d=self.k_d, a_swing_x=float(p[6]))
        _, r_st, _ = self._propagate_to_y(rb, p[7:10], self.pitch_length_m)
        return np.array([r_st[0], r_st[2]], dtype=np.float64)

    def _compute_stump_covariance(self, sol, p_opt: np.ndarray, data_rows=None,
                                  contact_time=None, interval_s=0.) -> dict:
        J = sol.jac
        data = sol.fun[:data_rows]
        dof = max(1, len(data) - len(p_opt))
        sigma2 = float(np.sum(data ** 2) / dof)
        JTJ = J.T @ J + np.eye(len(p_opt)) * 1e-3
        cov_p = np.linalg.pinv(JTJ) * sigma2

        def coordinates(p):
            tb, rb, _ = find_bounce_rk4(p[:3],p[3:6],k_d=self.k_d,a_swing_x=float(p[6]))
            _, target, _ = self._propagate_to_y(rb,p[7:10],self.pitch_length_m)
            dt = max(0.,contact_time-tb) if contact_time is not None else 0.
            impact = integrate_rk4_drag(rb,p[7:10],np.array([dt]),k_d=self.k_d)[0][0]
            return np.array([target[0],target[2],rb[0],impact[0],rb[1],impact[1],impact[2]])

        base_xz = coordinates(p_opt)[:2]
        J_st = np.zeros((7, len(p_opt)), dtype=np.float64)
        eps = 1e-4
        for j in range(len(p_opt)):
            dp = np.zeros_like(p_opt)
            dp[j] = eps
            J_st[:, j] = (coordinates(p_opt + dp)-coordinates(p_opt - dp))/(2*eps)

        cov = J_st @ cov_p @ J_st.T
        cov_xz = cov[:2,:2]
        cov_xz = 0.5 * (cov_xz + cov_xz.T)
        sx = float(np.clip(np.sqrt(max(1e-6, cov_xz[0, 0])), 0.025, 0.22))
        sz = float(np.clip(np.sqrt(max(1e-6, cov_xz[1, 1])), 0.030, 0.22))
        rho = float(np.clip(cov_xz[0, 1] / max(1e-9, np.sqrt(max(1e-9, cov_xz[0, 0] * cov_xz[1, 1]))), -0.85, 0.85))
        cov_clean = np.array([[sx * sx, rho * sx * sz], [rho * sx * sz, sz * sz]], dtype=np.float64)

        rng = np.random.default_rng(42)
        samples = rng.multivariate_normal(base_xz, cov_clean, size=4000)
        hit_full = (np.abs(samples[:, 0]) <= WICKET_OUTER_HALF_W) & (samples[:, 1] >= 0.0) & (samples[:, 1] <= STUMP_HEIGHT)
        hit_clip = (np.abs(samples[:, 0]) <= WICKET_OUTER_HALF_W + BALL_RADIUS_M) & (samples[:, 1] >= -BALL_RADIUS_M) & (samples[:, 1] <= STUMP_HEIGHT + BALL_RADIUS_M)

        tb, rb, _ = find_bounce_rk4(p_opt[:3], p_opt[3:6], k_d=self.k_d, a_swing_x=float(p_opt[6]))
        dt = max(0., contact_time-tb) if contact_time is not None else 0.
        _, velocity = integrate_rk4_drag(rb, p_opt[7:10], np.array([dt]), k_d=self.k_d)
        half_frame = np.abs(velocity[0])*.5*interval_s
        return {
            "pitch_sigma_x_m": float(np.sqrt(max(0.,cov[2,2]))),
            "pitch_sigma_y_m": float(np.sqrt(max(0.,cov[4,4]))),
            "impact_sigma_x_m": float(np.sqrt(max(0.,cov[3,3]))),
            "impact_sigma_y_m": float(np.sqrt(max(0.,cov[5,5]))),
            "impact_sigma_z_m": float(np.sqrt(max(0.,cov[6,6]))),
            "half_frame_x_m": float(half_frame[0]),
            "half_frame_y_m": float(half_frame[1]),
            "half_frame_z_m": float(half_frame[2]),
            "stumps_sigma_x_m": sx,
            "stumps_sigma_z_m": sz,
            "cov_xz": cov_clean.tolist(),
            "prob_hitting_pct": float(100.0 * np.mean(hit_full)),
            "prob_clipping_pct": float(100.0 * np.mean(hit_clip)),
        }

    def _evaluate_icc_lbw(self, rb: np.ndarray, r_imp: np.ndarray, r_st: np.ndarray) -> dict:
        s = -1.0 if self.batter_hand == "RHB" else 1.0  # Behind-bowler view: -X is OFF side for RHB
        W, H, R = WICKET_OUTER_HALF_W, STUMP_HEIGHT, BALL_RADIUS_M

        def line_call(x_val: float) -> str:
            if abs(x_val) <= W:
                return "IN LINE"
            if abs(x_val) <= W + R:
                return "UMPIRE'S CALL"
            return "OUTSIDE OFF" if (s * x_val) > 0 else "OUTSIDE LEG"

        # Simplified geometry only. Assume a legal ball, pad first and
        # a genuine shot attempt. Pitching outside off is eligible (MCC 36).
        pitching = ("IN LINE" if abs(rb[0]) <= W else
                    "OUTSIDE OFF" if s * rb[0] > 0 else "OUTSIDE LEG")
        impact = line_call(float(r_imp[0]))
        if abs(r_st[0]) <= W and 0.0 <= r_st[2] <= H:
            wickets = "HITTING"
        elif abs(r_st[0]) <= W + R and -R <= r_st[2] <= H + R:
            wickets = "UMPIRE'S CALL"
        else:
            wickets = "MISSING"

        if pitching == "OUTSIDE LEG" or impact in ("OUTSIDE LEG", "OUTSIDE OFF") or wickets == "MISSING":
            decision = "NOT OUT"
        elif pitching in ("IN LINE", "OUTSIDE OFF") and impact == "IN LINE" and wickets == "HITTING":
            decision = "OUT"
        else:
            decision = "UMPIRE'S CALL"

        return {
            "pitching": pitching,
            "impact": impact,
            "wickets": wickets,
            "decision": decision,
        }
