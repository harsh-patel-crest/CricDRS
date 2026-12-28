"""Extend measured camera poses across a continuous fixed-focal-length shot."""
import cv2
import numpy as np


def strong_measurement(pose, span):
    """An isolated solution needs strong evidence at BOTH ends."""
    if pose["rmse_px"] > max(1.5, .0018*span):
        return False
    if "sources" in pose:
        return all(v == "creases" for v in pose["sources"].values()) or len(pose["landmarks_2d"]) >= 9
    conf = pose["confs"].reshape(2, 6)
    return (np.all((conf >= .5).sum(axis=1) >= 5)
            and pose["max_err_px"] <= max(4., .004*span))


def direct_match(reference, current, points, guess):
    """Confirm the cumulative motion directly against the measured frame."""
    if points is None or len(points) < 12:
        return None
    seed = cv2.transform(points, guess)
    opts = dict(flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=2)
    end, ok, error = cv2.calcOpticalFlowPyrLK(reference, current, points, seed.copy(), **opts)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, reference, end, points.copy(), **opts)
    good = ((ok & reverse).ravel() > 0) & (error.ravel() < 20)
    good &= np.linalg.norm((back-points)[:, 0], axis=1) < 1.4
    good &= np.linalg.norm((end-seed)[:, 0], axis=1) < 5.
    p, q = points[good, 0], end[good, 0]
    if len(p) < 12:
        return None
    fit, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.6)
    if fit is None or mask.sum() < max(12, .6*len(p), .12*len(points)):
        return None
    spread = np.ptp(p[mask.ravel() > 0], axis=0)
    if np.any(spread < np.array(reference.shape[::-1]) * [.35, .18]):
        return None
    if abs(np.linalg.norm(fit[:, 0])-1.) > .012:
        return None
    return fit


def pan_pose(pose, transform, world, tolerance):
    """Align image rays by rotation, keeping the optical centre and focal length fixed."""
    K, dist = pose["K"], pose["dist"]
    xy = pose["reproj_2d"].reshape(-1, 2)
    target = cv2.transform(xy[:, None], transform)[:, 0]

    def rays(pixels):
        uv = cv2.undistortPoints(pixels[:, None], K, dist)[:, 0]
        xyz = np.column_stack((uv, np.ones(len(uv))))
        return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)

    u, _, vt = np.linalg.svd(rays(target).T @ rays(xy))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    rv = cv2.Rodrigues(rotation @ cv2.Rodrigues(pose["rvec"])[0])[0].ravel()
    tv = rotation @ pose["tvec"].ravel()
    check = cv2.projectPoints(world, rv, tv, K, dist)[0][:, 0]
    if not np.isfinite(check).all() or np.max(np.linalg.norm(check-target, axis=1)) > tolerance:
        return None
    return rv, tv


def extend_poses(frames, motion, anchors, world, valid, rvecs, tvecs):
    """Work outwards from real measurements only. Never cross a failed link."""
    h, w = frames[0].shape[:2]
    scale = min(1., 640./max(w, h))
    tolerance = max(3., .004*max(h, w))
    sources = {}

    def gray(i):
        small = cv2.resize(frames[i], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # A closer keyframe across a cut cannot track this frame. Compare only
    # anchors in the same continuous, fixed-zoom segment.
    segments = np.cumsum([step is None or abs(np.linalg.norm(step[:, 0])-1.) > .015
                          for step in motion])
    all_ids = np.array(sorted(anchors))
    for anchor in all_ids.tolist():
        ids = all_ids[segments[all_ids] == segments[anchor]]
        for direction in (-1, 1):
            cumulative = np.eye(3)
            reference = None
            for i in range(anchor+direction, len(frames) if direction == 1 else -1, direction):
                if valid[i] or abs(i-anchor) > np.min(abs(ids-i)):
                    break
                step = motion[i if direction == 1 else i+1]
                if (step is None or not np.isfinite(step).all()
                        or abs(np.linalg.norm(step[:, 0])-1.) > .015):
                    break
                if direction == -1:
                    step = cv2.invertAffineTransform(step)
                cumulative[:2] = step @ cumulative
                if abs(np.linalg.norm(cumulative[:2, 0])-1.) > .02:
                    break
                if reference is None:
                    reference = gray(anchor)
                    points = cv2.goodFeaturesToTrack(reference, 450, .006, 7)
                guess = cumulative[:2].copy()
                guess[:, 2] *= scale
                fit = direct_match(reference, gray(i), points, guess)
                if fit is None:
                    break
                fit[:, 2] /= scale
                pose = pan_pose(anchors[anchor], fit, world, tolerance)
                if pose is None:
                    break
                rvecs[i], tvecs[i] = pose
                valid[i] = True
                sources[i] = anchor
    return sources
