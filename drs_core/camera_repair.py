"""Repair phone camera solutions that lose the delivery. Uses the background only, never the ball."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .pose_tracking import direct_match

# Phone recordings: focal length relative to the long side of the frame.
FOCAL_RANGE = .6, 1.5
MAX_MISSES = 8
MAX_ERROR_PX = 5.


def _solve_pose(world, pixels, K):
    R = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
    fits = []
    for y in (-3.5, -6.):
        start = np.r_[cv2.Rodrigues(R)[0].ravel(), -R @ np.array([0, y, 1.4])]
        fits.append(least_squares(
            lambda p: (cv2.projectPoints(world, p[:3], p[3:], K, None)[0][:, 0]-pixels).ravel()/2,
            start, loss="soft_l1", x_scale=np.r_[[.1]*3, [1.]*3], max_nfev=200))
    return min(fits, key=lambda f: f.cost)


def carry_pose(frames, motion, rvec, tvec, anchor, stop, world, K, dist):
    """Follow the background from a measured frame, re-anchoring through slow drift."""
    s = .5

    def gray(i):
        small = cv2.resize(frames[i], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    step = -1 if stop < anchor else 1
    rv, tv = (np.asarray(x, float).reshape(3, 1).copy() for x in (rvec, tvec))
    base = cv2.projectPoints(world, rv, tv, K, dist)[0][:, 0]
    reference = gray(anchor)
    points = cv2.goodFeaturesToTrack(reference, 450, .006, 7)
    total = np.eye(3)
    misses = since = 0
    poses = {}
    for i in range(anchor+step, stop+step, step):
        move = motion[i+1] if step == -1 else motion[i]
        if (move is None or not np.isfinite(move).all()
                or abs(np.linalg.norm(move[:, 0])-1) > .015):
            break
        total[:2] = (cv2.invertAffineTransform(move) if step == -1 else move) @ total
        guess = total[:2].copy()
        guess[:, 2] *= s
        current = gray(i)
        match = (direct_match(reference, current, points, guess)
                 if abs(np.linalg.norm(guess[:, 0])-1) < .011 else None)
        if match is None:
            misses += 1
            if misses > MAX_MISSES:
                break
            use = total[:2].copy()
        else:
            misses = 0
            use = match.copy()
            use[:, 2] /= s
            total[:2] = use
        pixels = cv2.transform(base[:, None], use)[:, 0]
        ok, rv, tv = cv2.solvePnP(world, pixels, K, dist, rv.copy(), tv.copy(), True,
                                  cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            break
        error = np.linalg.norm(cv2.projectPoints(world, rv, tv, K, dist)[0][:, 0]-pixels, axis=1)
        if not np.isfinite(error).all() or error.max() > MAX_ERROR_PX:
            break
        poses[i] = rv.ravel().copy(), tv.ravel().copy(), match is not None
        since += 1
        if match is not None and (since >= 12 or abs(np.linalg.norm(use[:, 0])-1) > .008):
            reference, base, total, since = current, pixels, np.eye(3), 0
            points = cv2.goodFeaturesToTrack(reference, 450, .006, 7)
    # Unconfirmed frames at the far end have no direct evidence.
    while poses and not poses[max(poses) if step == 1 else min(poses)][2]:
        poses.pop(max(poses) if step == 1 else min(poses))
    return poses


def confirm_near_stumps(frames, added, rvecs, tvecs, valid, K, dist, world, detect):
    """Following the background cannot see the phone move sideways. The near stumps can.

    Measure the near wicket on every followed frame, correct the pose, and
    withdraw frames that are not bracketed by such measurements.
    """
    near = world[:, 1] < world[:, 1].mean()
    limit = .12*max(frames[0].shape[:2])
    shifts = {}
    for i in added[::2]:
        points, confs = detect(frames[i])
        expected = cv2.projectPoints(world, rvecs[i], tvecs[i], K, dist)[0][:, 0]
        sure = near & (np.asarray(confs) >= .5)
        if sure.sum() < 4:
            continue
        shift = np.asarray(points, float)[sure]-expected[sure]
        middle = np.median(shift, axis=0)
        # All stumps must move together. Otherwise a pad or bat was detected.
        if np.linalg.norm(shift-middle, axis=1).max() <= 7. and np.linalg.norm(middle) <= limit:
            shifts[i] = middle
    kept = []
    ids = np.array(sorted(shifts))
    if len(ids) >= 3:
        values = np.array([shifts[i] for i in ids])
        smooth = np.array([np.median(values[max(0, j-2):j+3], axis=0) for j in range(len(ids))])
        for i in added:
            if not ids[0]-6 <= i <= ids[-1]+6 or np.min(abs(ids-i)) > 15:
                continue
            target = cv2.projectPoints(world, rvecs[i], tvecs[i], K, dist)[0][:, 0]
            target[near] += [np.interp(i, ids, smooth[:, k]) for k in (0, 1)]
            ok, rv, tv = cv2.solvePnP(world, target, K, dist, np.array(rvecs[i], float).reshape(3, 1),
                                      np.array(tvecs[i], float).reshape(3, 1), True, cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            error = np.linalg.norm(cv2.projectPoints(world, rv, tv, K, dist)[0][:, 0]-target, axis=1)
            if np.isfinite(error).all() and error.max() <= 2*MAX_ERROR_PX:
                rvecs[i], tvecs[i] = rv.ravel(), tv.ravel()
                kept.append(i)
    for i in set(added)-set(kept):
        valid[i] = False
    return kept


def extend_camera(frames, cal, world, detect):
    """Fill unsupported frames before and after the measured ones. Returns the new frames."""
    valid = np.asarray(cal["valid_pose"], bool)
    ids = np.flatnonzero(valid)
    if not len(ids) or valid.all():
        return []
    added = []
    for anchor, stop in ((int(ids[0]), 0), (int(ids[-1]), len(frames)-1)):
        if anchor == stop:
            continue
        poses = carry_pose(frames, cal["frame_motion"], cal["rvecs"][anchor], cal["tvecs"][anchor],
                           anchor, stop, world, cal["K"], cal["dist"])
        for i, (rv, tv, _) in poses.items():
            if not cal["valid_pose"][i]:
                cal["rvecs"][i] = rv.reshape(np.shape(cal["rvecs"][i]))
                cal["tvecs"][i] = tv.reshape(np.shape(cal["tvecs"][i]))
                cal["valid_pose"][i] = True
                added.append(i)
    return confirm_near_stumps(frames, sorted(added), cal["rvecs"], cal["tvecs"], cal["valid_pose"],
                               cal["K"], cal["dist"], world, detect)


def implausible_focal(cal):
    long_side = max(cal["W"], cal["H"])
    ratio = float(cal["K"][0, 0])/long_side
    return cal["H"] > cal["W"] and not FOCAL_RANGE[0] <= ratio <= FOCAL_RANGE[1]


def bound_focal(frames, cal, world, detect):
    """Re-solve a phone camera whose zoom and distance traded off against each other."""
    if not implausible_focal(cal):
        return None
    marks = {}
    for i, key in cal["keyframes"].items():
        xyz = np.asarray(key.get("landmarks_3d", world), float).reshape(-1, 3)
        uv = np.asarray(key.get("landmarks_2d", key.get("pts_2d")), float).reshape(-1, 2)
        if len(xyz) != len(uv):
            continue
        confs = key.get("confs")
        if confs is not None and len(confs) == len(uv):
            sure = np.asarray(confs) >= .25
            xyz, uv = xyz[sure], uv[sure]
        near = xyz[:, 1] < cal["pitch_length_m"]/2
        if near.sum() >= 3 and (~near).sum() >= 3:
            marks[int(i)] = xyz, uv
    if not marks:
        return None
    W, H = cal["W"], cal["H"]
    long_side = max(W, H)

    def matrix(f):
        return np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1.]])

    def cost(f):
        return (sum(_solve_pose(*m, matrix(f)).cost for m in marks.values())
                + len(marks)*(np.log(f/long_side)/.1)**2)

    old = float(cal["K"][0, 0])
    focal = float(min(np.arange(.75, 1.21, .05)*long_side, key=cost))
    K, dist = matrix(focal), np.zeros(5)
    solved = {}
    for i, (xyz, uv) in marks.items():
        fit = _solve_pose(xyz, uv, K)
        error = np.linalg.norm(cv2.projectPoints(xyz, fit.x[:3], fit.x[3:], K, None)[0][:, 0]-uv, axis=1)
        solved[i] = float(np.sqrt(np.mean(error**2))), fit.x
    ranked = sorted(solved, key=lambda i: solved[i][0])
    anchor = ranked[0]
    rmse, pose = solved[anchor]
    eye = -cv2.Rodrigues(pose[:3])[0].T @ pose[3:]
    if rmse > 6. or not (-9 < eye[1] < -.4 and .25 < eye[2] < 4 and abs(eye[0]) < 3):
        return None
    n = len(frames)
    rvecs = np.repeat(pose[None, :3], n, axis=0)
    tvecs = np.repeat(pose[None, 3:], n, axis=0)
    valid = np.zeros(n, bool)
    source = {}
    # Best measurement first. Others only fill frames it could not reach.
    for start in ranked:
        error, pose = solved[start]
        if valid[start] or error > 1.5*rmse:
            continue
        rvecs[start], tvecs[start], valid[start] = pose[:3], pose[3:], True
        for stop in (0, n-1):
            if stop == start:
                continue
            for i, (rv, tv, _) in carry_pose(frames, cal["frame_motion"], pose[:3], pose[3:], start, stop,
                                             world, K, dist).items():
                if not valid[i]:
                    rvecs[i], tvecs[i], valid[i], source[i] = rv, tv, True, start
    followed = confirm_near_stumps(frames, sorted(source), rvecs, tvecs, valid, K, dist, world, detect)
    source = {i: source[i] for i in followed}
    cal.update(K=K, dist=dist, f_locked=focal, median_cam_pos=eye, median_rmse_px=rmse,
               rvecs=rvecs.reshape(np.shape(cal["rvecs"])), tvecs=tvecs.reshape(np.shape(cal["tvecs"])),
               valid_pose=valid, tracked_from=source)
    ids = np.flatnonzero(valid)
    cal["valid_frame_span"] = [int(ids[0]), int(ids[-1])]
    # The focal length is assumed, not measured. Keep automatic calls withheld.
    if cal.get("quality"):
        cal["quality"] = dict(cal["quality"], max_focal_relative_sigma=max(
            .2, float(cal["quality"].get("max_focal_relative_sigma") or 0.)))
    return dict(original_px=old, bounded_px=focal, anchor_frame=anchor, rmse_px=rmse,
                camera_m=eye.tolist(), supported_frames=int(valid.sum()))
