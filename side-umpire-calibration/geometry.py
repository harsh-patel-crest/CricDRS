"""Side-camera geometry in CricDRS coordinates. Pixel errors use the input resolution."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from detect import ROOT  # Makes the shared CricDRS package available to this script.
from drs_core.creases import HALF_WIDTH, OFFSET
from drs_core.metrology import STUMP_HEIGHT, DEFAULT_PITCH_LENGTH


def landmarks(length=DEFAULT_PITCH_LENGTH, origin="left"):
    if origin not in ("left", "right") or not np.isfinite(length) or length <= 2*OFFSET:
        raise ValueError("Invalid origin or pitch length")
    points = {}
    # +Y goes from bowler to batter. Looking from +X, +Y runs left to right.
    sign = 1 if origin == "left" else -1
    for end in ("left", "right"):
        y = 0. if end == origin else length
        points[end+".base"] = [0., y, 0.]
        points[end+".top"] = [0., y, STUMP_HEIGHT]
        for line, pos in (("bowling", y), ("popping", OFFSET if y == 0 else y-OFFSET)):
            for side, x in (("front", sign*HALF_WIDTH), ("back", -sign*HALF_WIDTH)):
                points[f"{end}.{line}_{side}"] = [x, pos, 0.]
    return points


def _errors(projected, measured):
    errors = np.linalg.norm(projected-measured, axis=1)
    return dict(rms_px=float(np.sqrt(np.mean(errors**2))), max_px=float(errors.max()))


def _spacing(points, length):
    """Check the four collinear intersections on each return, independent of zoom.

    With abscissas [0, d, L-d, L], the projective cross ratio
    (C-A)(D-B) / ((B-A)(D-C)) equals (L/d - 1)^2.
    """
    ratios = {"expected_length_over_offset": length/OFFSET}
    for row in ("front", "back"):
        keys = [f"{end}.{line}_{row}" for end, line in (
            ("left", "bowling"), ("left", "popping"), ("right", "popping"), ("right", "bowling"))]
        if all(n in points for n in keys):
            a, b, c, d = (points[n][0] for n in keys)
            if a < b < c < d:
                ratios[row+"_length_over_offset"] = float(1+np.sqrt((c-a)*(d-b)/((b-a)*(d-c))))
    return ratios


def _camera(obj, uv, width, height, length, sign, known_k):
    # Parameterize a nearly level side-on camera with free pitch, yaw and roll.
    basis = np.array([[0., sign, 0.], [0., 0., -1.], [-sign, 0., 0.]])

    def unpack(p):
        k = known_k
        if k is None:
            f = width*p[6]
            k = np.array([[f, 0, width/2], [0, f, height/2], [0, 0, 1.]])
        r = cv2.Rodrigues(p[:3])[0] @ basis
        centre = p[3:6]*[sign, 1., 1.]
        return k, r, centre

    def residual(p):
        k, r, c = unpack(p)
        raw = (obj-c) @ r.T @ k.T
        return (raw[:, :2]/np.maximum(.1, raw[:, 2:])-uv).ravel()

    low = [-1.3, -1.3, -.6, 2., -length, .2]
    high = [1.3, 1.3, .6, 150., 2*length, 35.]
    starts = [known_k[0, 0]/width] if known_k is not None else [.65, 1.5]
    if known_k is None:
        low.append(.25)
        high.append(6.)
    solutions = []
    for f in starts:
        d = np.clip(f*width*length/max(1., np.ptp(uv[:, 0])), 3., 145.)
        start = [-np.arctan2(2., d), 0., 0., d, length/2, 2.]
        if known_k is None:
            start.append(f)
        solutions.append(least_squares(residual, start, bounds=(low, high),
                                       x_scale="jac", max_nfev=400))
    fit = min(solutions, key=lambda sol: sol.cost)
    k, r, c = unpack(fit.x)
    proj = uv + fit.fun.reshape(-1, 2)
    stats = _errors(proj, uv)
    stats["physical"] = bool(fit.success and not fit.active_mask.any()
                             and np.all((obj-c) @ r[2] > .2))
    pose = dict(K=k.tolist(), R=r.tolist(), tvec=(-r@c).tolist(),
                rvec=cv2.Rodrigues(r)[0].ravel().tolist(), camera_position_m=c.tolist())
    return stats, pose, proj


def solve(points, size, length=DEFAULT_PITCH_LENGTH, origin="left", intrinsics=None):
    """Return reusable parameters only for fits that pass all applicable checks."""
    w, h = size
    ref = landmarks(length, origin)
    names = list(points)
    obj = np.array([ref[n] for n in names], dtype=float).reshape(-1, 3)
    uv = np.array(list(points.values()), dtype=float)
    if names and (uv.shape != (len(names), 2) or not np.isfinite(uv).all()
                  or np.any(uv < 0) or np.any(uv >= [w, h])):
        raise ValueError("Each landmark must be [x, y] within the original frame")
    k = None
    dist = np.zeros(5)
    if intrinsics is not None:
        if intrinsics["size"] != [w, h]:
            raise ValueError("Lens calibration resolution differs from input")
        k = np.array(intrinsics["K"], float)
        dist = np.array(intrinsics.get("dist", dist), float)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or not np.isfinite(dist).all()
                or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
                or dist.shape not in ((4,), (5,), (8,))):
            raise ValueError("Invalid lens calibration")
        if names:
            uv = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, dist, P=k).reshape(-1, 2)
    limit = max(3., .0025*w)
    result = dict(status="unavailable", size=[w, h], origin=origin, pitch_length_m=length,
                  lens="supplied" if k is not None else "centered_square_pixels_zero_distortion",
                  ground=None, camera=None)
    report = dict(reasons=[], rms_limit_px=limit, max_limit_px=2*limit)
    reasons = report["reasons"]

    def passes(stats):
        return stats["rms_px"] <= limit and stats["max_px"] <= 2*limit

    for end in ("left", "right"):
        if not any(n.startswith(end+".") for n in names):
            reasons.append(f"No {end} end landmarks")
    if reasons:
        return result, report

    pixels = dict(zip(names, uv))
    report["crease_spacing"] = _spacing(pixels, length)
    if (np.ptp(uv[:, 0]) < .25*w or
            any(pixels[e+".bowling_front"][1] <= pixels[e+".bowling_back"][1]
                for e in ("left", "right")
                if e+".bowling_front" in pixels and e+".bowling_back" in pixels)):
        reasons.append("Check end separation and front/back corner labels")
        return result, report

    ground = obj[:, 2] == 0
    ground_fit = None
    if ground.sum() >= 6 and all(sum(n.startswith(e+".") and g for n, g in zip(names, ground)) >= 2
                                 for e in ("left", "right")):
        xy = obj[ground, :2].copy()
        matrix, _ = cv2.findHomography(xy, uv[ground], method=0)
        if matrix is not None and abs(np.linalg.det(matrix)) > 1.e-10:
            projected = cv2.perspectiveTransform(xy[:, None], matrix)[:, 0]
            stats = report["ground_fit"] = _errors(projected, uv[ground])
            depth = xy @ matrix[2, :2] + matrix[2, 2]
            if passes(stats) and np.all(depth > 0):
                ground_fit = dict(world_to_undistorted_px=matrix.tolist(),
                                  undistorted_px_to_world=np.linalg.inv(matrix).tolist(),
                                  K=None if k is None else k.tolist(), dist=dist.tolist())
            else:
                reasons.append("Ground landmarks disagree with the configured pitch dimensions")
        else:
            reasons.append("Degenerate ground layout")

    wickets = all(e+"."+key in names for e in ("left", "right") for key in ("base", "top"))
    if wickets and (k is not None or ground.sum() >= 6):
        stats, pose, projected = _camera(obj, uv, w, h, length, 1 if origin == "left" else -1, k)
        report["camera_fit"] = stats
        report["trial_undistorted_px"] = dict(zip(names, projected.tolist()))
        if passes(stats) and stats["physical"] and not reasons:
            result.update(status="camera_3d", camera=dict(pose, dist=dist.tolist()))
            # Derive the plane from the accepted pose to keep both mappings consistent.
            plane = np.array(pose["K"]) @ np.column_stack((np.array(pose["R"])[:, :2], pose["tvec"]))
            ground_fit = dict(world_to_undistorted_px=plane.tolist(),
                              undistorted_px_to_world=np.linalg.inv(plane).tolist(),
                              K=pose["K"], dist=dist.tolist())
        else:
            reasons.append("Side camera fit failed the reprojection or physical checks")
    elif wickets:
        reasons.append("Stumps alone require independently calibrated camera intrinsics")
    else:
        reasons.append("Both wicket bases and tops are required for a 3D fit")
    if ground_fit is not None:
        result["ground"] = ground_fit
        if result["camera"] is None:
            result["status"] = "ground_only"
    return result, report
