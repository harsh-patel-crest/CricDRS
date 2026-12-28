"""Provisional crease evidence for short tracks. Never upgrade a trajectory or award a Wide."""
import cv2
import numpy as np

from .creases import OFFSET
from .delivery_evidence import Passage
from .metrology import BALL_RADIUS_M


def _blobs(frames, i, bounds, diameter):
    x0,y0,x1,y1 = bounds
    patch = [frames[j][y0:y1,x0:x1].min(axis=2).astype(np.float32)
             for j in (i, i-4, i-3, i+3, i+4)]
    current = patch[0]
    local = current - cv2.GaussianBlur(current, (0,0), max(2., .65*diameter))
    moving = current - np.median(patch[1:], axis=0)
    mask = (np.minimum(local, moving) > 12).astype(np.uint8)
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    return [np.array([x+x0,y+y0]) for (x,y), (_,_,w,h,area) in zip(centres[1:],stats[1:])
            if .15*diameter**2 <= area <= 1.6*diameter**2 and max(w,h) < 2*diameter
            and min(w,h) >= .4*max(w,h)]


def _registration(frames, anchor, ids, centre, scale):
    """Check camera motion on background features away from the two players."""
    grey = cv2.cvtColor(frames[anchor], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(grey)
    x,y = centre
    for w,h,value in ((4.2, 3., 255), (1.7, 1.8, 0)):
        cv2.rectangle(mask, (int(x-w*scale),int(y-h*scale)),
                      (int(x+w*scale),int(y+h*scale)), value, -1)
    pts = cv2.goodFeaturesToTrack(grey, 220, .01, 7, mask=mask)
    if pts is None or len(pts) < 20:
        return {}
    transforms = {}
    for i in ids:
        image = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        q,st,err = cv2.calcOpticalFlowPyrLK(grey, image, pts, None)
        ok = (st[:,0] > 0) & (err[:,0] < 15)
        if ok.sum() < 20:
            continue
        mat, support = cv2.estimateAffinePartial2D(pts[ok], q[ok], ransacReprojThreshold=2)
        if (mat is not None and support.sum() >= max(16,.55*ok.sum())
                and np.linalg.norm(mat[:,:2]-np.eye(2)) < .06):
            transforms[i] = mat
    return transforms


def recover_crossing(est, frames, cal, timing):
    """Require a detector seed and distinct moving ball observations across a time bracket."""
    if (not est or "v_at_bounce" not in est or est.get("outgoing_count",0) < 1
            or est.get("incoming_count",0) < 5 or est.get("predicted_frames") != 0
            or cal.get("alignment_only") or timing["effective_fps"] < 40):
        return None
    n = est["incoming_count"]
    anchor = est["points"][n-1]["frame"]
    seed = est["points"][n]
    if seed["source"] not in ("winA","winB","pass2_yolo","recovery_yolo"):
        return None
    times, dup = timing["t_true"], timing["is_dup"]
    start, rate = est["t_bounce_abs"], est.get("time_scale",1.)
    rb, v = np.array(est["r_bounce"]), np.array(est["v_at_bounce"])
    y = cal["pitch_length_m"] - OFFSET
    if not (v[1] > 0 and v[2] < 0 and 0 < y-rb[1] and rate > 0):
        return None
    duration = (y-rb[1]) / (v[1]*rate)
    if not .08 < duration < .35:
        return None
    # Envelope of post-bounce speed retention, not a measured crossing time.
    early, nominal, late = [start + duration/r for r in (.98,.86,.72)]
    indices = [i for i,t in enumerate(times) if early-.045 <= t <= late+.045
               and 4 <= i < len(frames)-4 and not dup[i] and cal["valid_pose"][i]]
    if (len(indices) < 5 or not anchor < seed["frame"] < indices[0]
            or not cal["valid_pose"][anchor] or dup[seed["frame"]]
            or any(anchor < j <= indices[-1] for j in cal.get("motion_breaks",()))):
        return None

    rv,tv = cal["rvecs"][anchor], cal["tvecs"][anchor]
    def project(pt):
        return cv2.projectPoints(np.asarray(pt,float),rv,tv,cal["K"],cal["dist"])[0].ravel()
    centre = project([0,y,.55])
    scale = np.linalg.norm(project([1,y,.55])-centre)
    if not 35 < scale < 500:
        return None
    transforms = _registration(frames, anchor, [seed["frame"], *indices], centre, scale)
    if seed["frame"] not in transforms:
        return None
    def predicted(i, lift):
        dt = (times[i]-start)*rate
        pos = rb + v * [1,.86,-lift] * dt - [0,0,4.905*dt**2]
        return transforms[i] @ np.r_[project(pos),1.]
    seed_xy = np.array([seed["u"],seed["v"]])
    candidates = {}
    for i in indices:
        if i not in transforms:
            continue
        u,w = predicted(i,.5)
        x0,y0 = max(0,int(u-.5*scale)),max(0,int(w-1.1*scale))
        x1,y1 = min(cal["W"],int(u+.5*scale)),min(cal["H"],int(w+.7*scale))
        if x1-x0 >= 12 and y1-y0 >= 12:
            candidates[i] = _blobs(frames,i,(x0,y0,x1,y1),2*BALL_RADIUS_M*scale)
    paths = []
    for lift in np.arange(.25,.96,.05):
        bias = seed_xy - predicted(seed["frame"],lift)
        if np.linalg.norm(bias) > .18*scale:
            continue
        for drift in np.arange(-1.5,1.51,.25):
            hits = {}
            for i, blobs in candidates.items():
                expected = predicted(i,lift) + bias + [drift*scale*(times[i]-times[seed["frame"]]),0]
                best = min(blobs, key=lambda p: np.linalg.norm(p-expected), default=None)
                if best is not None and np.linalg.norm(best-expected) <= .075*scale:
                    hits[i] = best
            ids = sorted(hits)
            if (len(ids) < max(5, .55*len(indices)) or times[ids[0]] > early or times[ids[-1]] < late
                    or np.diff(times[ids]).max() > .055 or hits[ids[0]][1]-hits[ids[-1]][1] < .12*scale):
                continue
            paths.append(hits)
    if not paths:
        return None
    hits = max(paths,key=len)
    i = min(hits,key=lambda j: abs(times[j]-nominal))
    if abs(times[i]-nominal) > .025:
        return None
    if any(len(path) >= len(hits)-1 and i in path and np.linalg.norm(path[i]-hits[i]) > .12*scale
           for path in paths):
        return None
    rot = cv2.Rodrigues(rv)[0]
    eye = -rot.T @ tv.reshape(3)
    def at_crease(j):
        pixel = cv2.invertAffineTransform(transforms[j]) @ np.r_[hits[j],1.]
        u,v = cv2.undistortPoints(pixel.reshape(1,2),cal["K"],cal["dist"]).ravel()
        ray = rot.T @ [u,v,1.]
        return eye + ray*((y-eye[1])/ray[1])
    xyz = at_crease(i)
    spread = np.ptp([at_crease(j) for j in hits],axis=0)
    if not np.isfinite(xyz).all() or not BALL_RADIUS_M < xyz[2] < 3 or spread[0] > .25:
        return None
    point = Passage(i,float(times[i]),tuple(map(float,xyz)),max(.12,float(spread[0])),
                    (min(hits),max(hits)),max(.20,float(spread[2])))
    info = dict(anchor=anchor, transform=transforms[i].tolist(), frames=sorted(hits),
                observations=[dict(frame=j, pixel=hits[j].tolist()) for j in sorted(hits)],
                time_range_s=[float(early),float(late)], pixel=hits[i].tolist())
    return point, info
