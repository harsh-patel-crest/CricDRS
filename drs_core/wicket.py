"""Check for visible stump displacement around a measured ball arrival."""
import cv2
import numpy as np

from .metrology import (BALL_RADIUS_M, STUMP_HEIGHT, WICKET_OUTER_HALF_W,
                        icc_stump_world_points)
from .physics_drs import DETECTOR_SOURCES


def _front_view(image, cal, i):
    """Rectify the wicket plane to 110 pixels high, 15 pixels between rods."""
    corners = icc_stump_world_points(cal["pitch_length_m"])[[0,1,4,5]]
    uv = cv2.projectPoints(corners, cal["rvecs"][i], cal["tvecs"][i],
                           cal["K"], cal["dist"])[0].reshape(-1,2)
    h,w = image.shape[:2]
    if (not np.isfinite(uv).all() or np.linalg.norm(uv[0]-uv[2]) < 12
            or np.any(uv < 1) or np.any(uv >= [w-1,h-1])):
        return None
    dst = np.float32([[50,120],[50,10],[80,120],[80,10]])
    mat = cv2.getPerspectiveTransform(uv.astype(np.float32),dst)
    return cv2.warpPerspective(image,mat,(130,130)).astype(float)


def _lines(x):
    # A rod pivots at its base. Compare its centre with *both* edges to
    # reject a single silhouette boundary. Keep colours in camera space.
    base, tilt = np.meshgrid(np.arange(x-4,x+5), np.arange(-24,25))
    z = np.arange(12,106,2)
    col = np.rint(base.reshape(-1,1)+tilt.reshape(-1,1)*z/110).astype(int)
    return base.ravel(), tilt.ravel(), 120-z, col


def _measure(image, grid, colour=None):
    base, tilt, row, col = grid
    centre = image[row,col]
    left, right = centre-image[row,col-6], centre-image[row,col+6]
    if colour is None:
        contrast = np.sqrt(np.maximum(0.,(left*right).sum(axis=2)))
    else:
        contrast = np.minimum(left @ colour, right @ colour)
    support = contrast > 28.
    # Require the same stripe in the lower and upper halves.
    score = np.clip(contrast,0.,90.).mean(axis=1)
    score[(support[:,:23].sum(axis=1)<10) | (support[:,23:].sum(axis=1)<8)] = 0.
    if score.max() < 27.:
        return None
    # A high-contrast stripe can saturate several adjacent fits equally.
    # Use the centre of that plateau instead of the first (steepest) angle.
    top = np.flatnonzero(score >= score.max()-.25)
    delta = (base[top]-np.median(base[top]))**2 + (tilt[top]-np.median(tilt[top]))**2
    j = int(top[np.argmin(delta)])
    direction = np.median((left[j]+right[j])[support[j]],axis=0)
    if np.linalg.norm(direction) < 25.:
        return None
    return int(base[j]), int(tilt[j]), direction/np.linalg.norm(direction)


def wicket_motion(track, frames, cal, timing):
    """A candidate requires detector support, a plausible crossing and a visible change."""
    if "r_stumps" not in track or "t_stumps_rel" not in track or not len(frames):
        return None
    x,_,z = track["r_stumps"]
    if abs(x) > WICKET_OUTER_HALF_W+BALL_RADIUS_M or not BALL_RADIUS_M <= z <= STUMP_HEIGHT+BALL_RADIUS_M:
        return None
    arrival = track["t0_abs"]+track["t_stumps_rel"]
    t, fps = timing["t_true"], timing["effective_fps"]
    near = [p["frame"] for p in track["inliers"] if p["source"] in DETECTOR_SOURCES
            and p["phase"]=="post" and p["err_px"] <= 7. and p["frame"] <= track["impact_frame"]
            and not timing["is_dup"][p["frame"]] and 0 <= arrival-t[p["frame"]] <= .10]
    if len(set(near)) < 2 or arrival-t[max(near)] > min(.07,1.6/fps):
        return None
    indices = [int(i) for i in np.flatnonzero((t >= arrival-.19) & (t <= arrival+.13))
               if not timing["is_dup"][i]]
    if (len(indices) < 4 or not all(cal["valid_pose"][indices[0]:indices[-1]+1])
            or any(indices[0]<i<=indices[-1] for i in cal.get("motion_breaks",()))):
        return None
    views = {i:_front_view(frames[i],cal,i) for i in indices}
    before = [i for i in indices if t[i] < arrival-.6/fps and views[i] is not None]
    after = [i for i in indices if t[i] >= arrival-.6/fps and views[i] is not None]
    changes = []
    for rod, centre in enumerate((50,65,80)):
        grid = _lines(centre)
        prior = [m for i in before if (m := _measure(views[i],grid)) is not None]
        if len(prior) < 2 or any(abs(m[1]) > 5 for m in prior[-3:]):
            continue
        base, upright = np.median([m[:2] for m in prior[-3:]],axis=0)
        colour = np.mean([m[2] for m in prior[-3:]],axis=0)
        if np.linalg.norm(colour) < .8:
            continue
        moved = []
        for i in after:
            m = _measure(views[i],grid,colour)
            if m and abs(m[0]-base) <= 3 and abs(m[1]-upright) >= 7:
                moved.append((i,float(m[1]-upright)))
        if (len(moved) >= 2 and t[moved[0][0]]-arrival <= 1.6/fps
                and moved[0][1]*moved[1][1] > 0 and t[moved[1][0]]-t[moved[0][0]] <= .08):
            changes.append(dict(rod=rod,frames=[i for i,_ in moved],
                                tilt_deg=[round(float(np.degrees(np.arctan(d/110))),2) for _,d in moved]))
    if not changes:
        return None
    if len(changes)==3 and np.ptp([c["tilt_deg"][0] for c in changes]) < 2.:
        # A common rotation of the whole wicket is consistent with camera roll.
        return None
    return dict(frame=min(c["frames"][0] for c in changes),time_s=float(arrival),
                changes=changes,detector_frames=near,verified=False)
