"""Wide-only observations. Projected pixels never count as detector evidence."""
import cv2
import numpy as np

from .contact import anatomy, distance, position
from .metrology import BALL_RADIUS_M, STUMP_HEIGHT, WICKET_OUTER_HALF_W
from .physics_drs import DETECTOR_SOURCES, RK4DragPhysicsDRS, project_per_frame


def detections(flight, candidates, cal, timing):
    rows = {}
    def add(p):
        i = int(p["frame"])
        if (p.get("source") not in DETECTOR_SOURCES or p.get("err_px",0) > 7
                or "u" not in p or "v" not in p or not 0 <= i < len(timing["t_true"])
                or timing["is_dup"][i] or not cal["valid_pose"][i]):
            return
        if 0 <= p["u"] < cal["W"] and 0 <= p["v"] < cal["H"]:
            rows.setdefault(i, []).append((float(p["u"]),float(p["v"])))
    for choices in (candidates or {}).values():
        for p in choices:
            if p.get("conf",0) >= .15:
                add(p)
    for p in flight.get("inliers", flight.get("points", ())):
        add(p)
    return rows


def separation(source, rows, frames, cal, timing, pose):
    """Find a close ball/wrist pair followed by two increasingly separate detections."""
    if not rows or pose is None or "f0" not in source:
        return None
    first = source["f0"]
    times = timing["t_true"]
    ids = sorted(i for i in rows if -.12 <= times[i]-times[first] <= .09)
    if len(ids) < 3:
        return None
    # Restrict to a continuous shot and a small window around the first ball.
    ids = sorted(sorted(ids, key=lambda i: abs(times[i]-times[first]))[:10])
    if any(ids[0] < cut <= ids[-1] for cut in cal.get("motion_breaks", ())):
        return None
    measurements = {}
    for i in ids:
        result = pose.predict(frames[i], imgsz=640, conf=.3, verbose=False)[0]
        if result.keypoints is None:
            continue
        rotation = cv2.Rodrigues(cal["rvecs"][i])[0]
        eye = -rotation.T @ np.asarray(cal["tvecs"][i]).reshape(3)
        choices = []
        for kp in result.keypoints.data.cpu().numpy():
            if kp.shape != (17,3) or min(kp[5:7,2]) < .55 or not np.isfinite(kp).all():
                continue
            shoulder = kp[5:7,1].mean()
            feet = []
            for foot in kp[15:]:
                if foot[2] < .6:
                    continue
                uv = cv2.undistortPoints(foot[:2].astype(float).reshape(1,1,2),
                                         cal["K"],cal["dist"]).ravel()
                ray = rotation.T @ np.r_[uv,1.]
                if ray[2] >= -.025:
                    continue
                xyz = eye + ray*((.10-eye[2])/ray[2])
                if -.8 < xyz[1] < 3.3 and abs(xyz[0]) < 1.8:
                    feet.append(xyz)
            if not feet:
                continue
            height = float(max(kp[15:,1])-shoulder)
            if height < .08*cal["H"]:
                continue
            for arm in (9,10):
                hand = kp[arm]
                if hand[2] < .6 or hand[1] >= shoulder:
                    continue
                gap, pixel = min((np.linalg.norm(hand[:2]-p)/height,p) for p in rows[i])
                choices.append((arm, feet, gap, np.asarray(pixel), height,
                                (shoulder-hand[1])/height))
        if len(choices) == 1:
            measurements[i] = choices[0]
    brackets = []
    for i,j,k in zip(ids,ids[1:],ids[2:]):
        if not all(f in measurements for f in (i,j,k)) or not i <= first+1:
            continue
        a,b,c = (measurements[f] for f in (i,j,k))
        if (not a[0] == b[0] == c[0] or max(times[j]-times[i],times[k]-times[j]) > .05
                or min(times[j]-times[i],times[k]-times[j]) <= 0 or a[5] < .18
                or min(np.linalg.norm(u-v) for u in a[1] for v in c[1]) > .32):
            continue
        d1,d2 = b[3]-a[3],c[3]-b[3]
        if (a[2] <= .14 and a[2]+.07 < b[2] < c[2]-.04 and c[2] >= .25
                and max(np.linalg.norm(d1),np.linalg.norm(d2)) < .6*a[4]
                and d1@d2 > .4*np.linalg.norm(d1)*np.linalg.norm(d2)):
            brackets.append((i,j))
    return brackets[0] if len(brackets) == 1 else None


def wicket_passage(track, ev, rows, cal, timing):
    """Require multiple real observations continuing across the wicket plane."""
    if (not track or not rows or not ev.wicket or ev.wicket.intersects or not ev.passage
            or ev.deflection or ev.contact != "unresolved" or ev.wicket.motion_frame is not None
            or "v1" not in track):
        return None
    t = ev.wicket.arrival_s
    times = timing["t_true"]
    x,_,z = ev.wicket.target_m
    p = ev.passage
    if (not p.time_s < t or z < BALL_RADIUS_M or
            (abs(x) <= WICKET_OUTER_HALF_W+BALL_RADIUS_M+p.margin_x_m and
             (p.margin_z_m is None or z <= STUMP_HEIGHT+BALL_RADIUS_M+p.margin_z_m))):
        return None
    ids = sorted(i for i in rows if max(p.time_s-.02,t-.07) <= times[i] <= t+.09)
    if (len(ids)<3 or any(min(p.frame,ids[0]) < j <= ids[-1] for j in cal.get("motion_breaks",()))
            or not all(cal["valid_pose"][p.frame:ids[-1]+1])):
        return None
    pos = position(track, times[ids], RK4DragPhysicsDRS(pitch_length_m=cal["pitch_length_m"]))
    pixels = project_per_frame(pos,ids,cal)
    hits = []
    for i,xyz,uv in zip(ids,pos,pixels):
        if xyz[2] < BALL_RADIUS_M:
            continue
        error, pt = min((np.linalg.norm(uv-p),p) for p in rows[i])
        if error <= 5:
            hits.append((i,pt))
    for (i,a),(j,b),(k,c) in zip(hits,hits[1:],hits[2:]):
        if (times[i] <= t < times[j] < times[k] and times[j]-times[i] <= .05
                and times[k]-times[j] <= .05 and np.linalg.norm(np.subtract(c,a)) >= 4
                and np.subtract(b,a) @ np.subtract(c,b) > 0):
            return dict(frames=[i,j,k], time_s=float(t), pixels=[a,b,c])
    return None


def contact_cue(image, kp, pixel):
    """Image overlap is a review flag. It cannot prove contact or its absence."""
    if min(kp[5,2],kp[6,2],kp[15,2],kp[16,2]) < .5:
        return None
    height = float((kp[15:,1].mean()-kp[5:7,1].mean())*1.25)
    if height < 40:
        return None
    point = np.asarray(pixel,float)
    pose = dict(keypoints=kp[:,:2], keypoint_conf=kp[:,2], batter_box=[0,0,0,height])
    info = anatomy(image, pose, point, height*.043)
    cues = [name for name in ("bat","pad") if info.get(name+"_near")]
    for a,b,radius,kind in ((9,9,.075,"glove"),(10,10,.075,"glove"),(0,0,.105,"head"),
                            (5,7,.06,"arm"),(6,8,.06,"arm"),(7,9,.055,"arm"),(8,10,.055,"arm"),
                            (11,13,.075,"leg"),(12,14,.075,"leg"),(5,11,.09,"torso"),(6,12,.09,"torso")):
        if min(kp[a,2],kp[b,2]) >= .55 and distance(point,kp[a,:2],kp[b,:2]) <= radius*height:
            cues.append(kind)
    if min(kp[[5,6,11,12],2]) >= .55:
        body = cv2.convexHull(kp[[5,6,11,12],:2].astype(np.float32))
        if cv2.pointPolygonTest(body,tuple(point),False) >= 0:
            cues.append("torso")
    return sorted(set(cues))
