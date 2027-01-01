"""Last-resort camera measurements for portable wickets with uneven stumps.

Follow three separate coloured shafts from the measured feet. A leaning tip
constrains the height of the wicket but cannot establish camera roll. A
shorter stump contributes its foot only. All other image data come from the
same two-end detector as the primary camera fit.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .landmarks import _consistent_group, quality_report
from .metrology import TrackingUnavailable


def shaft_tip(frame, base, spacing):
    """Find the end of a straight shaft with two contrasting flanks."""
    x, y = base
    height = int(min(y - 3, 10 * spacing))
    if height < 4 * spacing or x < spacing or x >= frame.shape[1] - spacing:
        return None
    # Search strips rather than following one edge pixel at a time. Brief
    # occlusions or a stripe of paint cannot determine the chosen angle.
    rows = np.arange(height, dtype=np.float32)[:, None]
    slopes = np.linspace(-.15, .15, 61, dtype=np.float32)[None, :]
    u = (x + rows * slopes).astype('f')
    v = np.broadcast_to(y - rows, u.shape).astype('f')

    def sample(offset):
        return cv2.remap(frame, (u + offset * spacing).astype('f'), v,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype('f')

    def distance(a, b):
        return np.linalg.norm(a-b, axis=2)

    left, a, centre, b, right = [sample(d) for d in (-.36, -.09, 0., .09, .36)]
    edges = np.minimum(distance(left, a), distance(b, right))
    contrast = edges - np.maximum(distance(a, centre), distance(centre, b))
    scores = np.clip(contrast[int(spacing):int(6*spacing)], 0, 90).sum(axis=0)
    # Thick uniform shafts saturate the clipped score across a narrow slope
    # plateau; picking the plateau centre follows the shaft midline instead of
    # drifting to the most negative edge that exits early on a leaning stump.
    best = scores.max()
    top = np.flatnonzero(scores >= best - 1e-3)
    j = int(top[len(top) // 2])
    support = contrast[:, j] > 28
    ends = np.flatnonzero(np.convolve(support, np.ones(7), 'same') >= 4)
    if not len(ends):
        return None
    end = ends[-1]
    if end < 4*spacing or end > height-5 or support[int(spacing):end].mean() < .6:
        return None
    return np.array([u[end, j], v[end, j]])


def measure(frame, points, scores):
    bases = points[6::2]
    gaps = np.diff(bases[:, 0])
    spacing = np.mean(gaps)
    if (not np.isfinite(points).all() or not np.isfinite(scores).all() or
            min(scores[6::2]) < .4 or min(gaps) < 6 or max(gaps) > 1.5*min(gaps)
            or np.ptp(bases[:, 1]) > .35*spacing or np.any(bases[:, 1] >= frame.shape[0]-3)):
        return None
    tips = [shaft_tip(frame, base, spacing) for base in bases]
    if any(t is None for t in tips):
        return None
    tips = np.array(tips)
    heights = (bases[:, 1]-tips[:, 1])/spacing
    if min(np.diff(tips[:, 0])) < .32*spacing or min(heights) < 4 or max(heights) > 10:
        return None
    # At least two shafts must independently establish a common height.
    tall = heights >= .96*max(heights)
    if tall.sum() < 2:
        return None
    if tall.all() and np.max(np.linalg.norm(points[7::2]-tips, axis=1)) < .5*spacing:
        return None
    xy, weights = points.copy(), scores.copy()
    xy[7::2] = tips
    weights[7::2] = tall * scores[6::2]
    weights[weights < .4] = 0
    if np.count_nonzero(weights[:6]) < 4 or not any(weights[:6:2]) or not any(weights[1:6:2]):
        return None
    return xy, weights


def solve(met, shape, measurement, focal=None):
    h, w = shape[:2]
    span = max(h, w)
    points, weights = measurement
    try:
        seed = met.solve_camera(points, weights, w, h, fit_k1=False)
    except (RuntimeError, ValueError, cv2.error):
        return None
    used = np.repeat(weights[:, None] > 0, 2, axis=1)
    used[7::2, 0] = False

    def project(params):
        f = focal or np.exp(params[6])
        K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1.]])
        uv, jac = cv2.projectPoints(met.world_pts, params[:3], params[3:6], K, None)
        return uv[:, 0], K, np.c_[jac[:, :6], (jac[:, 6]+jac[:, 7])*f]

    start = np.r_[seed["rvec"], seed["tvec"], np.log(seed["f"])]
    opt = least_squares(lambda p: (project(p)[0]-points)[used], start if focal is None else start[:6],
                        x_scale="jac", loss="soft_l1", f_scale=2, max_nfev=80)
    if not opt.success:
        return None
    uv, K, jac = project(opt.x)
    R = cv2.Rodrigues(opt.x[:3])[0]
    eye = -R.T @ opt.x[3:6]
    f = K[0, 0]
    if not (.35*span < f < 3.2*span and -18 < eye[1] < -.4 and .25 < eye[2] < 7.5
            and abs(eye[0]) < 7.5 and R[0, 0] > .85 and uv[8, 1]-uv[2, 1] > .13*h):
        return None
    errors = np.linalg.norm(np.where(used, uv-points, 0.), axis=1)[weights > 0]
    rms = float(np.sqrt(np.mean(errors**2)))
    if rms > max(2., .0025*span) or max(errors) > max(4., .005*span):
        return None
    # Use the same sensitivity limits as landmark calibration. Remove the
    # unused tip columns from the evidence, even in the locked-focal refit.
    design = jac[used.ravel()]
    if np.linalg.matrix_rank(design) < 7:
        return None
    noise = max(2., rms)
    inverse = np.linalg.pinv(design)*noise
    sigma = float(np.linalg.norm((jac @ inverse).reshape(12, -1), axis=1).max())
    relative = float(np.linalg.norm(inverse[-1]))
    if relative > .15 or sigma > max(7., .009*span):
        return None
    return dict(f=float(f), k1=0., K=K, dist=np.zeros(4), rvec=opt.x[:3], tvec=opt.x[3:6],
                cam_pos=eye, reproj_2d=uv, pts_2d=points, confs=weights, rmse_px=rms,
                max_err_px=float(max(errors)), median_err_px=float(np.median(errors)),
                uncertainty=dict(wicket_sigma_px=sigma, focal_relative_sigma=relative, pixel_noise_px=noise))


def recover(met, frames, fps, report, cache):
    """Require a consensus of independently measured views at both wickets."""
    step = max(2, round(fps/10))
    indices = range(0, len(frames), step)
    fits, readings = {}, {}
    for i in indices:
        observed = cache.get((met.model_path, i))
        if observed is None:
            continue
        reading = measure(frames[i], *observed)
        if reading is None:
            continue
        pose = solve(met, frames[i].shape, reading)
        if pose is not None:
            fits[i], readings[i] = pose, reading
    if len(fits) < 3:
        return None
    if "motion" not in cache:
        from .metrology import _frame_motion
        cache["motion"] = _frame_motion(frames)
    group = _consistent_group(fits, cache["motion"], frames[0].shape, single_shot=True)
    if len(group) < 3 or len(group) <= len(fits)/2:
        return None
    focal = float(np.median([p["f"] for p in group.values()]))
    locked = {}
    for i in group:
        pose = solve(met, frames[i].shape, readings[i], focal)
        if pose:
            locked[i] = dict(pose, frame=i)
    if len(locked) < 3 or max(locked)-min(locked) < .25*fps:
        return None
    try:
        cal = met._assemble(frames, cache["motion"], locked, fps, step, False, indices, locked)
    except TrackingUnavailable:
        return None
    cal["quality"] = quality_report(cal)
    if cal.get("alignment_only"):
        return None
    for pose in locked.values():
        for mark in pose["landmarks"]:
            if mark["id"].startswith("bowler.") and mark["id"].endswith(".top"):
                mark["source"] = "shaft_height_only"
    cal["landmark_mode"] = "stumps"
    for stale in ("landmark_sources", "crease_keyframes", "partial_recovery",
                  "dense_calibration", "partial_failure", "baseline_failure"):
        report.pop(stale, None)
    report.update(stump_corrections=len(locked), measured_frames=sorted(locked),
                  calibration_quality=cal["quality"], motion_breaks=cal["motion_breaks"],
                  sparse_calibration=False, tracked_from=cal["tracked_from"])
    return cal
