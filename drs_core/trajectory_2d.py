"""Compact, robust 2D image-space trajectory builder for display only.

Consumes ``report["visual"]`` (from ``visual_recovery.record_visual``) and
frame ``timing`` (``t_true``, ``is_dup``, ``effective_fps``). Produces a
JSON-safe piecewise-smooth display trajectory without extrapolation:

- Exact invariance under translation, isotropic scaling, time shift, and FPS
  (all fitting runs in normalized time and robust track-scale coordinates).
- Rejects spurious outliers via deterministic consensus + Huber IRLS.
- Preserves sharp bounce corners by fitting independent pre/post segments
  around the bounce rather than smoothing across it.
- Reports ``status="rebound"`` and a non-None ``bounce_frame`` only when at
  least 3 observed inlier points support each side and the corner passes
  continuity, velocity-change, and single-curve improvement checks.
- Fills only short internal gaps within a tightly fitted segment using real
  exposure timestamps, skipping duplicate frames.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

# Dimensionless / real-time thresholds (no clip IDs or pixel constants).
_MIN_MOTION_DIAG_FRAC = 0.005
_SIGMA_FLOOR = 0.025
_INLIER_MAD_MULT = 4.0
_RANSAC_SCALES = (0.08, 0.14)
_MAX_INLIER_RMSE = 0.25
_MIN_SINGLE_INLIER_FRAC = 0.45

_MIN_SIDE_OBS = 3
_MAX_GAP_SEC = 0.14
_MAX_BOUNCE_GAP_SEC = 0.25
_MAX_INTERP_RMSE = 0.04
_MAX_INTERP_RMSE_CHORD_FRAC = 0.03
_MAX_TRIPLES_EXACT = 120
_MAX_ANCHORS = 8

_MIN_TURN_DEG = 18.0
_SHALLOW_TURN_DEG = 12.0
_SHALLOW_DV_FRAC = 0.40
_MAX_MEET_BASE = 0.22
_MAX_MEET_NOISE_MULT = 4.5
_SPLIT_RMSE_RATIO = 0.55
_SPLIT_RMSE_GAIN = 0.015
_MIN_SPEED = 0.05


@dataclass(frozen=True)
class _Obs:
    frames: np.ndarray  # int64 (N,)
    times: np.ndarray   # float64 (N,)
    xy: np.ndarray      # float64 (N, 2)
    conf: np.ndarray    # float64 (N,)


@dataclass(frozen=True)
class _SegmentFit:
    indices: np.ndarray       # indices into global obs arrays (inliers, sorted)
    tau_center: float         # segment center in global tau
    tau_span: float           # segment duration in global tau (> 0)
    coeffs: np.ndarray        # shape (deg + 1, 2): c0, c1[, c2] in global norm xy
    deg: int                  # 1 (linear) or 2 (quadratic)
    rmse: float               # residual RMSE of inliers in global norm xy
    mad_sigma: float          # robust MAD noise estimate in global norm xy
    all_residuals: np.ndarray # Euclidean residuals for points passed to fitter

    @property
    def count(self) -> int:
        return int(len(self.indices))

    def _s(self, tau: np.ndarray | float) -> np.ndarray | float:
        return (tau - self.tau_center) / self.tau_span

    def eval(self, tau: np.ndarray | float) -> np.ndarray:
        s = self._s(tau)
        if np.ndim(s) == 0:
            sf = float(s)
            out = self.coeffs[0] + self.coeffs[1] * sf
            if self.deg == 2:
                out = out + self.coeffs[2] * (sf * sf)
            return out
        sa = np.asarray(s, dtype=np.float64)[:, None]
        out = self.coeffs[0] + self.coeffs[1] * sa
        if self.deg == 2:
            out = out + self.coeffs[2] * (sa * sa)
        return out

    def vel(self, tau: float) -> np.ndarray:
        s = (float(tau) - self.tau_center) / self.tau_span
        dv_ds = self.coeffs[1].copy()
        if self.deg == 2:
            dv_ds = dv_ds + 2.0 * self.coeffs[2] * s
        return dv_ds / self.tau_span


def _insufficient() -> dict[str, Any]:
    return {"status": "insufficient", "bounce_frame": None, "points": []}


def _parse_timing(timing: Any) -> tuple[np.ndarray, np.ndarray, float] | None:
    if not isinstance(timing, dict):
        return None
    try:
        t_true = np.asarray(timing["t_true"], dtype=np.float64)
        is_dup = np.asarray(timing["is_dup"], dtype=bool)
        fps = float(timing["effective_fps"])
    except (KeyError, TypeError, ValueError):
        return None
    if t_true.ndim != 1 or len(t_true) == 0 or is_dup.shape != t_true.shape:
        return None
    if not (math.isfinite(fps) and fps > 0.0):
        return None
    return t_true, is_dup, fps


def _sanitize_obs(visual: Any, t_true: np.ndarray, is_dup: np.ndarray) -> _Obs | None:
    if not isinstance(visual, dict):
        return None
    raw_points = visual.get("points")
    if not isinstance(raw_points, (list, tuple)) or not raw_points:
        return None

    n_frames = len(t_true)
    by_frame: dict[int, tuple[float, float, float, float]] = {}
    for pt in raw_points:
        if not isinstance(pt, dict):
            continue
        try:
            raw_f = pt["frame"]
            if isinstance(raw_f, bool):
                continue
            frame = int(raw_f)
            u = float(pt["u"])
            v = float(pt["v"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if frame < 0 or frame >= n_frames or bool(is_dup[frame]):
            continue
        tf = float(t_true[frame])
        if not (math.isfinite(tf) and math.isfinite(u) and math.isfinite(v)):
            continue
        raw_conf = pt.get("confidence", 0.5)
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            conf = 0.0
        if not math.isfinite(conf):
            conf = 0.0
        conf = max(0.05, min(1.0, conf)) if conf > 0.0 else 0.05

        prev = by_frame.get(frame)
        if prev is None or conf > prev[3]:
            by_frame[frame] = (tf, u, v, conf)

    if not by_frame:
        return None

    ordered = sorted(by_frame.items(), key=lambda kv: (kv[1][0], kv[0]))
    # Keep strictly increasing timestamps (highest confidence wins ties).
    deduped: list[tuple[int, float, float, float, float]] = []
    for frame, (tf, u, v, conf) in ordered:
        if deduped and tf <= deduped[-1][1]:
            if conf > deduped[-1][4]:
                deduped[-1] = (frame, tf, u, v, conf)
            continue
        deduped.append((frame, tf, u, v, conf))

    if len(deduped) < _MIN_SIDE_OBS:
        return None

    frames = np.array([r[0] for r in deduped], dtype=np.int64)
    times = np.array([r[1] for r in deduped], dtype=np.float64)
    xy = np.array([[r[2], r[3]] for r in deduped], dtype=np.float64)
    conf = np.array([r[4] for r in deduped], dtype=np.float64)
    return _Obs(frames=frames, times=times, xy=xy, conf=conf)


def _design_matrix(s: np.ndarray, deg: int) -> np.ndarray:
    if deg == 1:
        return np.column_stack((np.ones_like(s), s))
    return np.column_stack((np.ones_like(s), s, s * s))


def _solve_weighted_poly(
    s: np.ndarray,
    xy: np.ndarray,
    weights: np.ndarray,
    deg: int,
    ridge: float = 0.0,
) -> np.ndarray | None:
    design = _design_matrix(s, deg)
    sqrt_w = np.sqrt(np.maximum(weights, 1e-8))
    a = design * sqrt_w[:, None]
    b = xy * sqrt_w[:, None]
    ata = a.T @ a
    if deg == 2 and ridge > 0.0:
        ata[2, 2] += ridge * float(np.sum(weights))
    atb = a.T @ b
    try:
        coeffs = np.linalg.solve(ata, atb)
    except np.linalg.LinAlgError:
        coeffs, *_ = np.linalg.lstsq(a, b, rcond=None)
    if not np.all(np.isfinite(coeffs)):
        return None
    return coeffs


def _eval_coeffs(coeffs: np.ndarray, s: np.ndarray, deg: int) -> np.ndarray:
    out = coeffs[0] + coeffs[1] * s[:, None]
    if deg == 2:
        out = out + coeffs[2] * (s[:, None] ** 2)
    return out


def _ridge_for_count(m: int) -> float:
    if m <= 4:
        return 0.02
    if m == 5:
        return 0.004
    return 0.0005


def _robust_mad(residuals: np.ndarray) -> float:
    if len(residuals) == 0:
        return 0.0
    if len(residuals) <= 6:
        # Trim the single largest residual so 1 outlier in a tiny sample
        # cannot blow up the noise estimate.
        r_sorted = np.sort(residuals)
        keep = max(2, len(r_sorted) - 1)
        med = float(np.median(r_sorted[:keep]))
    else:
        med = float(np.median(residuals))
    return 1.4826 * med


def _candidate_triples(m: int) -> list[tuple[int, int, int]]:
    total = m * (m - 1) * (m - 2) // 6
    if total <= _MAX_TRIPLES_EXACT:
        return [(i, j, k) for i in range(m - 2) for j in range(i + 1, m - 1) for k in range(j + 1, m)]
    anchors = sorted({int(round(x)) for x in np.linspace(0, m - 1, _MAX_ANCHORS)})
    na = len(anchors)
    return [
        (anchors[i], anchors[j], anchors[k])
        for i in range(na - 2)
        for j in range(i + 1, na - 1)
        for k in range(j + 1, na)
    ]


def _candidate_pairs(m: int) -> list[tuple[int, int]]:
    if m <= 12:
        return [(i, j) for i in range(m - 1) for j in range(i + 1, m)]
    anchors = sorted({int(round(x)) for x in np.linspace(0, m - 1, _MAX_ANCHORS)})
    na = len(anchors)
    return [(anchors[i], anchors[j]) for i in range(na - 1) for j in range(i + 1, na)]


def _segment_span_norm(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return 0.0
    med = np.median(xy, axis=0)
    r = np.linalg.norm(xy - med, axis=1)
    return max(float(np.max(r)) * 2.0, float(np.linalg.norm(xy[-1] - xy[0])))


def _batched_best_hypothesis(
    s: np.ndarray,
    xy: np.ndarray,
    conf: np.ndarray,
    deg: int,
    max_c2: float,
) -> np.ndarray | None:
    """Deterministic vectorized consensus search over minimal subsets."""
    m = len(s)
    total_conf = float(np.sum(conf))
    best_coeffs: np.ndarray | None = None
    best_score = -1.0

    if deg == 2:
        triples = _candidate_triples(m)
        if not triples:
            return None
        idx = np.asarray(triples, dtype=np.int64)
        sub_s = s[idx]  # (K, 3)
        span_ok = (sub_s[:, 2] - sub_s[:, 0]) >= 0.15
        det = (sub_s[:, 1] - sub_s[:, 0]) * (sub_s[:, 2] - sub_s[:, 0]) * (sub_s[:, 2] - sub_s[:, 1])
        keep = span_ok & (np.abs(det) > 1e-6)
        if not np.any(keep):
            return None
        idx = idx[keep]
        sub_s = sub_s[keep]
        sub_xy = xy[idx]  # (K, 3, 2)
        design = np.stack((np.ones_like(sub_s), sub_s, sub_s * sub_s), axis=-1)
        try:
            coeffs_all = np.linalg.solve(design, sub_xy)  # (K, 3, 2)
        except np.linalg.LinAlgError:
            return None
        finite_ok = np.all(np.isfinite(coeffs_all), axis=(1, 2))
        curv_ok = np.linalg.norm(coeffs_all[:, 2, :], axis=1) <= max_c2
        valid = finite_ok & curv_ok
        if not np.any(valid):
            return None
        coeffs_all = coeffs_all[valid]
        preds = (
            coeffs_all[:, 0:1, :]
            + coeffs_all[:, 1:2, :] * s[None, :, None]
            + coeffs_all[:, 2:3, :] * (s[None, :, None] ** 2)
        )
    else:
        pairs = _candidate_pairs(m)
        if not pairs:
            return None
        idx = np.asarray(pairs, dtype=np.int64)
        sub_s = s[idx]  # (K, 2)
        ds = sub_s[:, 1] - sub_s[:, 0]
        keep = ds >= 0.15
        if not np.any(keep):
            return None
        idx = idx[keep]
        sub_s = sub_s[keep]
        ds = ds[keep]
        sub_xy = xy[idx]  # (K, 2, 2)
        c1 = (sub_xy[:, 1, :] - sub_xy[:, 0, :]) / ds[:, None]
        c0 = sub_xy[:, 0, :] - c1 * sub_s[:, 0:1]
        coeffs_all = np.stack((c0, c1), axis=1)  # (K, 2, 2)
        valid = np.all(np.isfinite(coeffs_all), axis=(1, 2))
        if not np.any(valid):
            return None
        coeffs_all = coeffs_all[valid]
        preds = coeffs_all[:, 0:1, :] + coeffs_all[:, 1:2, :] * s[None, :, None]

    res2 = np.sum((xy[None, :, :] - preds) ** 2, axis=2)  # (K, m)
    for delta in _RANSAC_SCALES:
        ratio2 = res2 / (delta * delta)
        weights = np.where(ratio2 < 1.0, (1.0 - ratio2) ** 2, 0.0)
        scores = weights @ conf
        k_best = int(np.argmax(scores))
        score = float(scores[k_best])
        if score > best_score:
            best_score = score
            best_coeffs = coeffs_all[k_best].copy()
        if best_score >= 0.45 * total_conf:
            break
    return best_coeffs


def _robust_segment_fit(
    global_indices: np.ndarray,
    tau: np.ndarray,
    xy: np.ndarray,
    conf: np.ndarray,
    *,
    force_deg: int | None = None,
) -> _SegmentFit | None:
    """Fit a robust linear or quadratic curve to a segment in global norm units."""
    m = len(global_indices)
    if m < 2:
        return None
    tau_center = 0.5 * float(tau[0] + tau[-1])
    tau_span = float(tau[-1] - tau[0])
    if not (math.isfinite(tau_span) and tau_span > 0.0):
        return None
    s = (tau - tau_center) / tau_span

    if force_deg is not None:
        deg = force_deg
    elif m <= 3:
        deg = 1
    else:
        deg = 2

    # Estimate generous curvature limit relative to segment extent.
    seg_extent = max(float(np.median(np.linalg.norm(xy - np.median(xy, axis=0), axis=1))) * 4.0, 1e-3)
    max_c2 = 16.0 * max(seg_extent, 0.5)

    best_coeffs = _batched_best_hypothesis(s, xy, conf, deg, max_c2)
    if best_coeffs is None:
        ridge = _ridge_for_count(m) if deg == 2 else 0.0
        best_coeffs = _solve_weighted_poly(s, xy, conf, deg, ridge=ridge)
        if best_coeffs is None:
            return None

    # Huber IRLS refinement on the winning hypothesis.
    coeffs = best_coeffs
    res = np.linalg.norm(xy - _eval_coeffs(coeffs, s, deg), axis=1)
    ridge = _ridge_for_count(m) if deg == 2 else 0.0
    for _ in range(3):
        mad = _robust_mad(res)
        k_huber = max(1.345 * mad, _SIGMA_FLOOR)
        huber_w = np.where(res <= k_huber, 1.0, k_huber / np.maximum(res, 1e-12))
        weights = conf * huber_w
        if float(np.sum(weights > 1e-6)) < (deg + 1):
            break
        updated = _solve_weighted_poly(s, xy, weights, deg, ridge=ridge)
        if updated is None:
            break
        coeffs = updated
        res = np.linalg.norm(xy - _eval_coeffs(coeffs, s, deg), axis=1)

    mad = _robust_mad(res)
    thresh = max(_INLIER_MAD_MULT * mad, _SIGMA_FLOOR)
    inlier_mask = res <= thresh
    inlier_local = np.flatnonzero(inlier_mask)

    # Final ordinary confidence-weighted refit on strict inliers.
    if len(inlier_local) >= deg + 1:
        in_s = s[inlier_local]
        in_xy = xy[inlier_local]
        in_w = conf[inlier_local]
        final_ridge = _ridge_for_count(len(inlier_local)) if deg == 2 else 0.0
        refit = _solve_weighted_poly(in_s, in_xy, in_w, deg, ridge=final_ridge)
        if refit is not None:
            coeffs = refit
            res = np.linalg.norm(xy - _eval_coeffs(coeffs, s, deg), axis=1)
            in_res = res[inlier_local]
            mad = _robust_mad(in_res)
            # Re-check strict inliers once after refit (without shrinking below deg+1).
            thresh = max(_INLIER_MAD_MULT * mad, _SIGMA_FLOOR)
            new_mask = res <= thresh
            if int(np.sum(new_mask)) >= deg + 1:
                inlier_mask = new_mask
                inlier_local = np.flatnonzero(inlier_mask)
    elif len(inlier_local) == 0:
        return None

    in_res = res[inlier_local]
    rmse = float(np.sqrt(np.mean(in_res * in_res)))
    return _SegmentFit(
        indices=global_indices[inlier_local],
        tau_center=tau_center,
        tau_span=tau_span,
        coeffs=coeffs,
        deg=deg,
        rmse=rmse,
        mad_sigma=float(mad),
        all_residuals=res,
    )


def _is_forward_consistent(xy_pts: np.ndarray) -> bool:
    if len(xy_pts) < 3:
        return True
    chord = xy_pts[-1] - xy_pts[0]
    norm = float(np.linalg.norm(chord))
    if norm <= 1e-8:
        return False
    direction = chord / norm
    proj = (xy_pts - xy_pts[0]) @ direction
    return bool(np.all(np.diff(proj) >= -0.05 * norm))


def _closest_approach(
    left: _SegmentFit,
    right: _SegmentFit,
    tau_l: float,
    tau_r: float,
) -> tuple[float, float]:
    gap = max(tau_r - tau_l, 0.0)
    pad = 0.5 * gap
    grid = np.linspace(tau_l - pad, tau_r + pad, 33)
    d = np.linalg.norm(left.eval(grid) - right.eval(grid), axis=1)
    best = int(np.argmin(d))
    return float(grid[best]), float(d[best])


def _turn_metrics(left: _SegmentFit, right: _SegmentFit, tau_star: float) -> tuple[float, float, float, float]:
    vl = left.vel(tau_star)
    vr = right.vel(tau_star)
    nl = float(np.linalg.norm(vl))
    nr = float(np.linalg.norm(vr))
    if nl <= _MIN_SPEED or nr <= _MIN_SPEED:
        return 0.0, 0.0, nl, nr
    cos_t = float(np.clip(np.dot(vl, vr) / (nl * nr), -1.0, 1.0))
    angle_deg = math.degrees(math.acos(cos_t))
    dv = float(np.linalg.norm(vr - vl)) / max(nl, nr)
    return angle_deg, dv, nl, nr


@dataclass(frozen=True)
class _SplitCandidate:
    bounce_idx: int
    turn_tau: float
    left: _SegmentFit
    right: _SegmentFit
    combined_inliers: int
    sse: float
    d_meet: float
    hint_match: bool


def _evaluate_split(
    split_idx: int,
    obs: _Obs,
    tau: np.ndarray,
    xy_norm: np.ndarray,
    single_fit: _SegmentFit | None,
    hint_frame: int | None,
) -> _SplitCandidate | None:
    """Validate a candidate rebound splitting observations at ``<= split_idx`` vs ``> split_idx``."""
    all_idx = np.arange(len(tau), dtype=np.int64)
    l_idx = all_idx[: split_idx + 1]
    r_idx = all_idx[split_idx + 1 :]
    if len(l_idx) < _MIN_SIDE_OBS or len(r_idx) < _MIN_SIDE_OBS:
        return None

    left = _robust_segment_fit(l_idx, tau[l_idx], xy_norm[l_idx], obs.conf[l_idx])
    right = _robust_segment_fit(r_idx, tau[r_idx], xy_norm[r_idx], obs.conf[r_idx])
    if left is None or right is None:
        return None
    if left.count < _MIN_SIDE_OBS or right.count < _MIN_SIDE_OBS:
        return None
    if left.rmse > _MAX_INLIER_RMSE or right.rmse > _MAX_INLIER_RMSE:
        return None

    # Assign any points on the start of ``right`` that still lie on the
    # incoming continuation within noise to the incoming side so a shared
    # bounce vertex or early split never inflates post-bounce support to 3.
    # Refit once after advancing so extrapolation drift cannot leave stragglers.
    left_indices = left.indices
    right_indices = right.indices
    for _ in range(3):
        vertex_tol = max(3.5 * max(left.mad_sigma, left.rmse), _SIGMA_FLOOR)
        moved = False
        while len(right_indices) > 0:
            gi = int(right_indices[0])
            pt = xy_norm[gi]
            d_left = float(np.linalg.norm(pt - left.eval(float(tau[gi]))))
            d_right = float(np.linalg.norm(pt - right.eval(float(tau[gi]))))
            if d_left <= _SIGMA_FLOOR or (d_left <= vertex_tol and d_left <= d_right + 1e-6):
                left_indices = np.append(left_indices, gi)
                right_indices = right_indices[1:]
                moved = True
            else:
                break
        if not moved:
            break
        if len(left_indices) < _MIN_SIDE_OBS or len(right_indices) < _MIN_SIDE_OBS:
            return None
        refit_l = _robust_segment_fit(left_indices, tau[left_indices], xy_norm[left_indices], obs.conf[left_indices])
        if refit_l is None or refit_l.count < _MIN_SIDE_OBS:
            return None
        left = refit_l
        left_indices = left.indices
        refit_r = _robust_segment_fit(right_indices, tau[right_indices], xy_norm[right_indices], obs.conf[right_indices])
        if refit_r is None or refit_r.count < _MIN_SIDE_OBS:
            return None
        right = refit_r
        right_indices = right.indices

    if len(left_indices) < _MIN_SIDE_OBS or len(right_indices) < _MIN_SIDE_OBS:
        return None
    if left.rmse > _MAX_INLIER_RMSE or right.rmse > _MAX_INLIER_RMSE:
        return None

    # Guard against 3-point chaotic/back-and-forth clusters passing a zero-DoF fit.
    for seg in (left, right):
        if seg.count == 3:
            pts = xy_norm[seg.indices]
            chord = _segment_span_norm(pts)
            if seg.rmse > 0.12 or (chord > 1e-6 and seg.rmse > 0.08 * chord):
                return None
            if not _is_forward_consistent(pts):
                return None

    last_left_i = int(left.indices[-1])
    first_right_i = int(right.indices[0])
    dt_bounce = float(obs.times[first_right_i] - obs.times[last_left_i])
    if dt_bounce <= 0.0 or dt_bounce > _MAX_BOUNCE_GAP_SEC:
        return None

    tau_l = float(tau[last_left_i])
    tau_r = float(tau[first_right_i])
    tau_star, d_meet = _closest_approach(left, right, tau_l, tau_r)

    combined_noise = math.hypot(max(left.mad_sigma, left.rmse), max(right.mad_sigma, right.rmse))
    max_meet = max(_MAX_MEET_BASE, _MAX_MEET_NOISE_MULT * combined_noise)
    if d_meet > max_meet:
        return None

    angle_deg, dv, _, _ = _turn_metrics(left, right, tau_star)
    is_kink = angle_deg >= _MIN_TURN_DEG or (angle_deg >= _SHALLOW_TURN_DEG and dv >= _SHALLOW_DV_FRAC)
    if not is_kink:
        return None

    # Verify the split actually improves over a single smooth curve on the union.
    union_idx = np.concatenate((left.indices, right.indices))
    union_res_l = np.linalg.norm(xy_norm[left.indices] - left.eval(tau[left.indices]), axis=1)
    union_res_r = np.linalg.norm(xy_norm[right.indices] - right.eval(tau[right.indices]), axis=1)
    sse_split = float(np.sum(union_res_l * union_res_l) + np.sum(union_res_r * union_res_r))
    rmse_split = math.sqrt(sse_split / len(union_idx))

    union_fit = _robust_segment_fit(
        union_idx, tau[union_idx], xy_norm[union_idx], obs.conf[union_idx], force_deg=2
    )
    if union_fit is not None and union_fit.count >= len(union_idx) - 1:
        single_res = np.linalg.norm(xy_norm[union_idx] - union_fit.eval(tau[union_idx]), axis=1)
        rmse_single = float(np.sqrt(np.mean(single_res * single_res)))
        if rmse_split > _SPLIT_RMSE_RATIO * rmse_single or (rmse_single - rmse_split) < _SPLIT_RMSE_GAIN:
            return None
    elif single_fit is not None and single_fit.count >= len(union_idx) - 1:
        single_res = np.linalg.norm(xy_norm[union_idx] - single_fit.eval(tau[union_idx]), axis=1)
        rmse_single = float(np.sqrt(np.mean(single_res * single_res)))
        if rmse_split > _SPLIT_RMSE_RATIO * rmse_single or (rmse_single - rmse_split) < _SPLIT_RMSE_GAIN:
            return None

    hint_match = hint_frame is not None and int(obs.frames[last_left_i]) == hint_frame
    return _SplitCandidate(
        bounce_idx=last_left_i,
        turn_tau=float(np.clip(tau_star, tau_l, tau_r)),
        left=left,
        right=right,
        combined_inliers=left.count + right.count,
        sse=sse_split,
        d_meet=d_meet,
        hint_match=hint_match,
    )


def _find_best_rebound(
    obs: _Obs,
    tau: np.ndarray,
    xy_norm: np.ndarray,
    single_fit: _SegmentFit | None,
    hint_frame: int | None,
) -> _SplitCandidate | None:
    n = len(tau)
    if n < 2 * _MIN_SIDE_OBS:
        return None
    lo = _MIN_SIDE_OBS - 1
    hi = n - _MIN_SIDE_OBS - 1
    # When association has already separated the two legs, only the
    # exposure immediately around their boundary is ambiguous. A bend
    # elsewhere in the approach cannot stand in for a missing rebound.
    boundary: int | None = None
    if hint_frame is not None:
        boundary = int(np.searchsorted(obs.frames, hint_frame))
        if boundary < n and obs.frames[boundary] == hint_frame:
            lo = max(lo, boundary - 1)
            hi = min(hi, boundary + 1)
        else:
            # Hint frame itself was dropped/occluded: search around the gap.
            lo = max(lo, boundary - 2)
            hi = min(hi, boundary)
    if lo > hi:
        return None

    def _hint_ok(cand: _SplitCandidate) -> bool:
        if hint_frame is None or boundary is None:
            return True
        if boundary < n and obs.frames[boundary] == hint_frame:
            return (abs(cand.bounce_idx - boundary) <= 1
                    and np.count_nonzero(cand.right.indices > boundary) >= _MIN_SIDE_OBS)
        return (abs(cand.bounce_idx - (boundary - 1)) <= 1
                and np.count_nonzero(cand.right.indices >= boundary) >= _MIN_SIDE_OBS)

    splits = list(range(lo, hi + 1))
    if len(splits) > 60:
        sampled = {int(round(x)) for x in np.linspace(lo, hi, 45)}
        splits = sorted(sampled)

    best: _SplitCandidate | None = None
    best_split: int | None = None
    best_key: tuple[int, float, float, int] | None = None
    for s in splits:
        cand = _evaluate_split(s, obs, tau, xy_norm, single_fit, hint_frame)
        if cand is None or not _hint_ok(cand):
            continue
        # Maximize inliers, minimize SSE (rounded lightly for tie stability),
        # then minimize corner gap and prefer a matching visual bounce hint.
        key = (
            cand.combined_inliers,
            -round(cand.sse, 9),
            -round(cand.d_meet, 9),
            1 if cand.hint_match else 0,
        )
        if best_key is None or key > best_key:
            best = cand
            best_split = s
            best_key = key

    # Refine locally around the winning split when coarse sampling was used.
    if best is not None and best_split is not None and len(splits) < (hi - lo + 1):
        for s in range(max(lo, best_split - 3), min(hi, best_split + 3) + 1):
            if s in splits:
                continue
            cand = _evaluate_split(s, obs, tau, xy_norm, single_fit, hint_frame)
            if cand is None or not _hint_ok(cand):
                continue
            key = (
                cand.combined_inliers,
                -round(cand.sse, 9),
                -round(cand.d_meet, 9),
                1 if cand.hint_match else 0,
            )
            if best_key is None or key > best_key:
                best = cand
                best_split = s
                best_key = key

    return best


def _emit_segment(
    seg: _SegmentFit,
    obs: _Obs,
    tau: np.ndarray,
    t_true: np.ndarray,
    is_dup: np.ndarray,
    fps: float,
    t0: float,
    duration: float,
    center: np.ndarray,
    scale: float,
    width: float,
    height: float,
) -> list[dict[str, Any]]:
    idx = seg.indices
    seg_chord = _segment_span_norm(seg.eval(tau[idx]))
    can_fill = (
        seg.count >= 4
        and seg.rmse <= _MAX_INTERP_RMSE
        and seg.rmse <= _MAX_INTERP_RMSE_CHORD_FRAC * max(seg_chord, 1e-6)
    )
    seg_dur = float(obs.times[idx[-1]] - obs.times[idx[0]])
    short_single_step = 2.2 / fps

    # Image perspective and camera movement can make an entire leg non-parabolic.
    # Estimate local jitter from the deviations of interior samples from their
    # time-weighted neighbours. Trust a coherent measurement sequence over a
    # global polynomial when the latter moves it by more than that jitter.
    measured = obs.xy[idx]
    fitted = seg.eval(tau[idx]) * scale + center
    if len(idx) >= 3:
        ts = obs.times[idx]
        frac = ((ts[1:-1] - ts[:-2]) / (ts[2:] - ts[:-2]))[:, None]
        local = measured[:-2] + frac * (measured[2:] - measured[:-2])
        jitter = float(np.median(np.linalg.norm(measured[1:-1] - local, axis=1)))
        residual = measured - fitted
        correction = np.linalg.norm(residual, axis=1)
        weight = np.minimum(1., jitter / np.maximum(correction, 1e-12))
        offset = residual * (1. - weight[:, None])
    else:
        offset = np.zeros_like(measured)

    points: list[dict[str, Any]] = []
    for k, gi in enumerate(idx):
        p_xy = fitted[k] + offset[k]
        points.append(
            {
                "frame": int(obs.frames[gi]),
                "u": float(p_xy[0]),
                "v": float(p_xy[1]),
                "interpolated": False,
            }
        )
        if not can_fill or k + 1 >= len(idx):
            continue
        gi_next = int(idx[k + 1])
        f0 = int(obs.frames[gi])
        f1 = int(obs.frames[gi_next])
        if f1 - f0 <= 1:
            continue
        t_a = float(t_true[f0])
        t_b = float(t_true[f1])
        dt_gap = t_b - t_a
        if dt_gap <= 0.0 or dt_gap > _MAX_GAP_SEC:
            continue
        is_tiny_gap = dt_gap <= short_single_step
        max_rel_gap = 0.55 if is_tiny_gap else 0.45
        if dt_gap > max_rel_gap * max(seg_dur, 1e-6):
            continue
        n_left = k + 1
        n_right = len(idx) - k - 1
        if not is_tiny_gap and (n_left < 2 or n_right < 2):
            continue

        raw_a = obs.xy[gi]
        raw_b = obs.xy[gi_next]
        check_bounds = (
            0.0 <= raw_a[0] <= width
            and 0.0 <= raw_a[1] <= height
            and 0.0 <= raw_b[0] <= width
            and 0.0 <= raw_b[1] <= height
        )
        for f in range(f0 + 1, f1):
            if bool(is_dup[f]):
                continue
            tf = float(t_true[f])
            if not (math.isfinite(tf) and t_a < tf < t_b):
                continue
            tau_f = (tf - t0) / duration
            p_f = seg.eval(tau_f) * scale + center
            alpha = (tf - t_a) / dt_gap
            p_f += (1-alpha)*offset[k] + alpha*offset[k+1]
            if check_bounds and not (0.0 <= p_f[0] <= width and 0.0 <= p_f[1] <= height):
                continue
            points.append(
                {
                    "frame": int(f),
                    "u": float(p_f[0]),
                    "v": float(p_f[1]),
                    "interpolated": True,
                }
            )
    return points


def build_trajectory(visual: Any, timing: Any, width: float, height: float) -> dict[str, Any]:
    """Build a robust 2D display trajectory from ``visual`` and real ``timing``.

    Parameters
    ----------
    visual:
        ``report["visual"]`` dict produced by ``visual_recovery.record_visual``.
    timing:
        Dict containing ``t_true`` (exposure timestamps), ``is_dup`` (boolean
        duplicate-frame mask), and ``effective_fps``.
    width, height:
        Frame dimensions in pixels.

    Returns
    -------
    dict
        JSON-safe dict with keys ``status`` (``'rebound'`` | ``'incoming'`` |
        ``'insufficient'``), ``bounce_frame`` (``int`` or ``None``), and
        ``points`` (sorted list of ``{frame, u, v, interpolated}``).
    """
    try:
        w = float(width)
        h = float(height)
    except (TypeError, ValueError):
        return _insufficient()
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        return _insufficient()

    parsed = _parse_timing(timing)
    if parsed is None:
        return _insufficient()
    t_true, is_dup, fps = parsed

    obs = _sanitize_obs(visual, t_true, is_dup)
    if obs is None:
        return _insufficient()

    t0 = float(obs.times[0])
    duration = float(obs.times[-1] - t0)
    if not (math.isfinite(duration) and duration > 0.0):
        return _insufficient()

    # Robust translation- and scale-invariant normalization.
    center = np.median(obs.xy, axis=0)
    centered = obs.xy - center
    radii = np.linalg.norm(centered, axis=1)
    scale = float(np.median(radii))
    diag = math.hypot(w, h)
    if not (math.isfinite(scale) and scale > 0.0) or (4.0 * scale) < _MIN_MOTION_DIAG_FRAC * diag:
        return _insufficient()

    tau = (obs.times - t0) / duration
    xy_norm = centered / scale

    hint_frame: int | None = None
    raw_hint = visual.get("bounce_frame") if isinstance(visual, dict) else None
    if raw_hint is not None and not isinstance(raw_hint, bool):
        try:
            hint_frame = int(raw_hint)
        except (TypeError, ValueError):
            hint_frame = None

    all_idx = np.arange(len(tau), dtype=np.int64)
    single_fit = _robust_segment_fit(all_idx, tau, xy_norm, obs.conf)

    partial = visual.get("status") in ("incoming only", "partial rebound", "tentative rebound")
    rebound = None if partial else _find_best_rebound(obs, tau, xy_norm, single_fit, hint_frame)
    if rebound is not None:
        pts_left = _emit_segment(
            rebound.left, obs, tau, t_true, is_dup, fps, t0, duration, center, scale, w, h
        )
        pts_right = _emit_segment(
            rebound.right, obs, tau, t_true, is_dup, fps, t0, duration, center, scale, w, h
        )
        points = pts_left + pts_right
        points.sort(key=lambda p: p["frame"])
        # The last incoming sample is a split boundary, not the turn time.
        # Snap the closest approach to an actual supporting exposure.
        turn = t0 + duration * rebound.turn_tau
        marker = min((p["frame"] for p in points if not p["interpolated"]),
                     key=lambda f: round(abs(t_true[f] - turn), 7))
        return {
            "status": "rebound",
            "bounce_frame": int(marker),
            "points": points,
        }

    # A rejected turn must not be smoothed into a single path through
    # the ground. Keep only the independently observed approach.
    if hint_frame is not None and np.any(obs.frames > hint_frame):
        incoming = all_idx[obs.frames <= hint_frame]
        if len(incoming) < _MIN_SIDE_OBS:
            return _insufficient()
        single_fit = _robust_segment_fit(incoming, tau[incoming], xy_norm[incoming], obs.conf[incoming])
        all_idx = incoming
    if single_fit is None or single_fit.count < _MIN_SIDE_OBS:
        return _insufficient()
    if single_fit.rmse > _MAX_INLIER_RMSE:
        return _insufficient()
    if len(all_idx) >= 7 and (single_fit.count / len(all_idx)) < _MIN_SINGLE_INLIER_FRAC:
        return _insufficient()

    points = _emit_segment(
        single_fit, obs, tau, t_true, is_dup, fps, t0, duration, center, scale, w, h
    )
    if len(points) < _MIN_SIDE_OBS:
        return _insufficient()
    return {
        "status": "incoming",
        "bounce_frame": None,
        "points": points,
    }
