"""Optional image-motion filters and plausibility checks adapted from poc."""
from __future__ import annotations
import cv2
import numpy as np


def _thumbs(frames):
    return [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (48, 85), interpolation=cv2.INTER_AREA).astype(np.float32)
            for f in frames]


def motion_score(gray, thumbs, f, u, v, r=16, step=2):
    """
    Peak temporal change in a small patch around (u, v), minus the local background change
    (absorbs camera shake / compression noise). min() over previous and next *distinct* frame, so a
    moving ball scores high on both sides while a static object does not.
    Duplicate (pulled-down) frames are skipped when picking neighbours.
    """
    n = len(gray)

    def neighbour(sign):
        k = f + sign * step
        while 0 <= k < n and float(np.abs(thumbs[k] - thumbs[f]).mean()) < 0.25:
            k += sign
        return k if 0 <= k < n else None

    g0 = cv2.GaussianBlur(gray[f], (0, 0), 1.0).astype(np.float32)
    H, W = g0.shape
    ui, vi = int(round(u)), int(round(v))
    scores = []
    for sign in (-1, 1):
        k = neighbour(sign)
        if k is None:
            continue
        d = np.abs(g0 - cv2.GaussianBlur(gray[k], (0, 0), 1.0).astype(np.float32))
        patch = d[max(0, vi - r):min(H, vi + r), max(0, ui - r):min(W, ui + r)]
        R = 3 * r
        bg = float(np.median(d[max(0, vi - R):min(H, vi + R), max(0, ui - R):min(W, ui + R)]))
        if patch.size:
            scores.append(float(np.percentile(patch, 99)) - bg)
    if not scores:
        return 0.0
    return min(scores) if len(scores) == 2 else scores[0]


def filter_static_candidates(frames, cands_by_frame, min_motion=25.0, step=2):
    """Drop candidates with (almost) no temporal change at their location. Returns (filtered, stats)."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    thumbs = _thumbs(frames)
    out, n_in, n_out = {}, 0, 0
    for fidx, ds in cands_by_frame.items():
        keep = []
        for d in ds:
            n_in += 1
            m = motion_score(gray, thumbs, fidx, d["u"], d["v"], step=step)
            d = dict(d)
            d["motion"] = m
            if m >= min_motion:
                keep.append(d)
                n_out += 1
        if keep:
            out[fidx] = keep
    return out, {"n_in": n_in, "n_kept": n_out, "n_dropped": n_in - n_out}


# =============================================================================
# 2. Kinematic tail trimming
# =============================================================================
def trim_chain_tail(chain, t_true, min_seed=5, tol_base=12.0, tol_frac=0.30):
    """
    Keep extending a chain only while each next detection agrees with the linear extrapolation
    of the last few points kept (local image-plane motion). The first detection that disagrees ends
    the chain: whatever follows (pad, boot, bat toe, body) is not the same object.
    """
    if len(chain) <= min_seed:
        return chain
    kept = list(chain[:min_seed])
    for d in chain[min_seed:]:
        pts = kept[-4:]          # local linear model: robust to the release/hand-swing at the chain start
        ts = np.array([t_true[p["frame"]] for p in pts], dtype=np.float64)
        deg = 1
        tt = ts - ts[-1]
        cu = np.polyfit(tt, [p["u"] for p in pts], deg)
        cv_ = np.polyfit(tt, [p["v"] for p in pts], deg)
        dt = float(t_true[d["frame"]] - ts[-1])
        pu, pv = np.polyval(cu, dt), np.polyval(cv_, dt)
        step = float(np.hypot(pu - pts[-1]["u"], pv - pts[-1]["v"]))
        err = float(np.hypot(d["u"] - pu, d["v"] - pv))
        if err > tol_base + tol_frac * step:
            break
        kept.append(d)
    return kept


# =============================================================================
# 3. Delivery validation
# =============================================================================
def validate_delivery(drs, pitch_length_m, min_speed_kmh=40.0, max_speed_kmh=170.0,
                      min_pre_inliers=5, max_rmse_px=8.0):
    """Return a list of failure reasons (empty = plausible)."""
    L = float(pitch_length_m)
    why = []
    spd = float(drs.get("release_speed_kmh", 0.0))
    if not (min_speed_kmh <= spd <= max_speed_kmh):
        why.append(f"release speed {spd:.0f} km/h outside {min_speed_kmh:.0f}-{max_speed_kmh:.0f}")
    rb = np.asarray(drs["r_bounce"], dtype=float)
    if not (2.5 <= rb[1] <= L - 0.3):
        why.append(f"bounce at y={rb[1]:.1f} m is not on the pitch")
    if not abs(rb[0]) <= 2.0:
        why.append(f"bounce {rb[0]:+.1f} m off the stump line")
    if int(drs.get("n_pre_inliers", 0)) < min_pre_inliers:
        why.append(f"only {drs.get('n_pre_inliers')} pre-bounce detections support the arc")
    if not 0 <= float(drs["max_err_px"]) <= 30.0:
        why.append("Invalid or excessive maximum reprojection error")
    if not 0 <= float(drs["rmse_px"]) <= max_rmse_px:
        why.append(f"fit error {drs['rmse_px']:.1f}px too high")
    return why
