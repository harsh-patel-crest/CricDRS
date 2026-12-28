"""Wide-only image tracking. A provisional crossing can never confirm a decision."""
import cv2
import numpy as np

from .creases import OFFSET
from .delivery_evidence import Passage
from .metrology import BALL_RADIUS_M
from .physics_drs import DETECTOR_SOURCES
from .wide_recovery import _registration


def _candidates(frames, transforms, centre, scale, *, peaks=False):
    """Isolate moving, compact highlights after removing background motion."""
    radius = min(480, int(np.ceil(2.6 * scale)))
    origin = np.rint(centre - radius)
    patches = {}
    for i, mat in transforms.items():
        local = mat.copy()
        local[:, 2] += mat[:, :2] @ origin
        patch = cv2.warpAffine(frames[i], local, (2*radius, 2*radius),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        patches[i] = patch.min(axis=2)
    result = {}
    ids = sorted(patches)
    diameter = 2 * BALL_RADIUS_M * scale
    for k in range(3, len(ids)-3):
        i = ids[k]
        image = patches[i].astype(np.float32)
        # Background on both sides suppresses static creases and white pads.
        contrast = image - cv2.GaussianBlur(image, (0, 0), max(2., .7*diameter))
        change = image - .5*patches[ids[k-3]] - .5*patches[ids[k+3]]
        strength = np.minimum(contrast, change)
        if peaks:
            # A light ball can merge into a pad or boot in a threshold mask.
            # Look for a small moving maximum inside the connected region.
            smooth = cv2.GaussianBlur(image, (0,0), max(.7, diameter*.2))
            size = 2*int(np.ceil(diameter*.5))+1
            maxima = cv2.dilate(smooth, np.ones((size,size),np.uint8))
            moving = (smooth == maxima) & (strength > 10) & (smooth > 145)
            result[i] = list(np.argwhere(moving)[:,::-1] + origin)
            continue
        mask = (strength > 9).astype(np.uint8)
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        result[i] = [xy+origin for xy, (x,y,w,h,area) in zip(centres[1:], stats[1:])
                     if .16*diameter**2 <= area <= 2.6*diameter**2
                     and max(w,h) <= 2.4*diameter and min(w,h) >= .38*max(w,h)
                     and strength[y:y+h,x:x+w].max() >= 16]
    return result


def _arc_error(path, times):
    elapsed = times[list(path)]-times[min(path)]
    design = np.column_stack((np.ones_like(elapsed), elapsed, elapsed**2))
    points = np.array(list(path.values()))
    coeff = np.linalg.lstsq(design, points, rcond=None)[0]
    return np.linalg.norm(design @ coeff - points, axis=1), coeff


def _follow(seed, candidates, times, scale, *, check_curve=False):
    """Follow several competing paths. Missing exposures never become hits."""
    paths = [(0., seed)]
    for i, blobs in sorted(candidates.items()):
        if i <= max(seed):
            continue
        next_paths = []
        for score, path in paths:
            last = max(path)
            dt = times[i]-times[last]
            if not 0 < dt <= .13:
                continue
            next_paths.append((score, path))
            if not blobs:
                continue
            recent = list(path)[-5:]
            elapsed = np.array([times[j]-times[last] for j in recent])
            points = np.array([path[j] for j in recent])
            # Estimate local velocity over real time, including gaps and duplicates.
            slope = elapsed @ (points - path[last]) / (elapsed @ elapsed)
            expected = path[last] + slope*dt
            # During a short occlusion the apparent vertical speed decreases
            # with distance. Search near the curved continuation, then require
            # an observed run on the far side of the gap.
            if dt > .05 and slope[1] < 0:
                expected[1] += min(-.6*slope[1]*dt, 10*scale*dt**2)
            tol = max(2., scale*(.038 + .66*dt + 5*dt**2))
            errors = np.linalg.norm(np.asarray(blobs)-expected, axis=1)
            for k in np.flatnonzero(errors < tol):
                next_paths.append((score+1.-.65*(errors[k]/tol)**2, {**path, i:blobs[k]}))
        if not next_paths:
            break
        def rank(row):
            value, arc = row
            if check_curve and len(arc) >= 6:
                errors, _ = _arc_error(arc, times)
                value -= np.sum((errors / (.055*scale))**2)
            return -value
        paths = sorted(next_paths, key=rank)[:12]
    return paths


def _screen(path, ids, early, nominal, late, times, scale):
    js = list(path)
    for k in np.flatnonzero(np.diff(times[js]) > .08):
        tail = js[k+1:k+5]
        if len(tail) < 4 or np.diff(times[tail]).max() > .05:
            return None
    # Reject transfers onto a moving glove or unrelated edge after a gap.
    errors, coeff = _arc_error(path, times)
    if (errors.max() > .085*scale
            or coeff[1,1] >= 0 or not -2*scale < coeff[2,1] < 22*scale):
        return None
    hits = [j for j in path if early-.055 <= times[j] <= late+.055]
    expected = [j for j in ids if early-.055 <= times[j] <= late+.055]
    if (len(hits) < max(5, .55*len(expected)) or times[hits[0]] > early
            or times[hits[-1]] < late or np.diff(times[hits]).max() > .065):
        return None
    i = min(hits, key=lambda j: abs(times[j]-nominal))
    if abs(times[i]-nominal) > .03:
        return None
    return i, hits


def _registered_view(frames, cal, anchor, ids, depth):
    if (not ids or not cal["valid_pose"][anchor] or any(ids[0] < b <= ids[-1]
            for b in cal.get("motion_breaks", ()))):
        return None
    rv, tv = cal["rvecs"][anchor], cal["tvecs"][anchor]
    centre, right = cv2.projectPoints(np.array([[0.,depth,.55],[1.,depth,.55]]),
                                     rv,tv,cal["K"],cal["dist"])[0][:,0]
    scale = np.linalg.norm(right-centre)
    if not 35 < scale < 500:
        return None
    transforms = _registration(frames, anchor, ids, centre, scale)
    return transforms, centre, scale


def _image_departure(real, frames, cal, timing, depth):
    """Find an observed reversal when only a descending detector track survived."""
    times = timing["t_true"]
    tail = sorted(real)[-6:]
    last = tail[-1]
    ids = [i for i,t in enumerate(times) if times[tail[0]] <= t <= times[last]+.42
           and not timing["is_dup"][i] and cal["valid_pose"][i]]
    view = _registered_view(frames, cal, last, ids, depth)
    if not view:
        return None
    transforms, centre, scale = view
    if not all(i in transforms for i in tail) or np.diff(times[tail]).max() > .08:
        return None
    seed = {i:cv2.invertAffineTransform(transforms[i]) @ np.r_[real[i],1.] for i in tail}
    if seed[last][1]-seed[tail[0]][1] < .2*scale:
        return None
    blobs = _candidates(frames, transforms, centre, scale)
    _, down = _follow(seed, blobs, times, scale)[0]
    turn = max(down)
    recent = list(down)[-4:]
    if (turn == last or np.diff(times[recent]).max() > .05
            or np.any(np.diff([down[j][1] for j in recent]) <= 0)):
        return None
    velocity = (down[turn]-down[recent[0]])/(times[turn]-times[recent[0]])
    blobs = _candidates(frames, transforms, centre, scale, peaks=True)
    departures = []
    # Require three new, rising observations close to the observed bottom.
    for lift in (.4, .65, .9, 1.15):
        rise = {}
        for i, choices in blobs.items():
            dt = times[i]-times[turn]
            if not 0 < dt <= .10 or not choices:
                continue
            expected = down[turn]+velocity*[.7, -lift]*dt
            hit = min(choices, key=lambda p: np.linalg.norm(p-expected))
            if np.linalg.norm(hit-expected) < .075*scale:
                rise[i] = hit
        if (len(rise) >= 3 and np.all(np.diff([v[1] for v in rise.values()]) < 0)
                and down[turn][1]-rise[max(rise)][1] > .15*scale):
            departures.append(rise)
    if not departures:
        return None
    best = max(departures, key=lambda r: (len(r),-min(r)))
    if any(len(r) == len(best) and (not r.keys() & best.keys() or
           any(np.linalg.norm(r[j]-best[j]) > .12*scale for j in r.keys() & best.keys()))
           for r in departures):
        return None
    return turn, {j:transforms[j] @ np.r_[xy,1.] for j,xy in {**down,**best}.items()}


def _observed_window(path, times, anchor, turn, cal, distance):
    """Estimate forward speed from the rising arc under gravity.

    In the fixed camera, z = eye_z + slope_z * (y - eye_y).
    Fit the initial height, vertical velocity and forward velocity jointly.
    Require stable answers on overlapping prefixes before using this timing.
    """
    rot = cv2.Rodrigues(cal["rvecs"][anchor])[0]
    eye = -rot.T @ cal["tvecs"][anchor].reshape(3)
    depth = cal["pitch_length_m"] - OFFSET - distance
    ids = [anchor] + [i for i in path if times[i]-times[anchor] <= .42]
    dt = times[ids] - times[anchor]
    if len(ids) < 14 or dt[-1] < .30 or np.diff(dt).max() > .065:
        return None
    pixels = np.array([turn] + [path[j] for j in ids[1:]])
    uv = cv2.undistortPoints(pixels.reshape(-1,1,2), cal["K"], cal["dist"])[:,0]
    rays = np.column_stack((uv, np.ones(len(ids)))) @ rot
    if np.any(rays[:,1] <= .1):
        return None
    slope = rays[:,2]/rays[:,1]
    design = np.column_stack((np.ones_like(dt), dt, -slope*dt))
    target = eye[2] + slope*(depth-eye[1]) + 4.905*dt**2
    speeds = []
    for n in (len(ids)-4, len(ids)-2, len(ids)):
        coef = np.linalg.lstsq(design[:n], target[:n], rcond=None)[0]
        z, lift, speed = coef
        if (abs(z-BALL_RADIUS_M) > .035 or not 1 < lift < 10 or not 11 < speed < 42
                or np.std(design[:n] @ coef-target[:n]) > .03):
            return None
        speeds.append(speed)
    if max(speeds) > 1.25*min(speeds):
        return None
    duration = distance / np.median(speeds)
    return times[anchor] + duration*np.array([.82,1.,1.20])


def recover_image_track(flight, frames, cal, timing, diagnostics):
    """Seed from real observations and track through the crease on a fixed camera."""
    if (not flight or cal.get("alignment_only") or timing["effective_fps"] < 40
            or not frames or (cal.get("quality") or {}).get("grade") not in ("measured","recovered")):
        return None
    times, dup = timing["t_true"], timing["is_dup"]
    points = flight.get("inliers", flight.get("points", ()))
    real = {p["frame"]:np.array([p["u"],p["v"]],float) for p in points
            if p.get("source") in DETECTOR_SOURCES and "u" in p and "v" in p
            and p.get("err_px", 0) <= 7 and not dup[p["frame"]]}
    if len(real) < 6 or not np.isfinite(list(real.values())).all():
        return None
    depth = cal["pitch_length_m"] - OFFSET
    if "t_bounce_abs" in flight and "v_at_bounce" in flight:
        start = flight["t_bounce_abs"]
        anchor = min(real, key=lambda j: abs(times[j]-start))
        v = flight["v_at_bounce"]
        if v[1] <= 0 or v[2] >= 0 or flight.get("time_scale",1.) <= 0:
            return None
        duration = (depth-flight["r_bounce"][1])/(v[1]*flight.get("time_scale",1.))
        if not .06 < duration < .55:
            return None
        early, nominal, late = (start+duration/r for r in (.98,.86,.72))
    else:
        if "inliers" in flight:
            return None
        departure = _image_departure(real, frames, cal, timing, depth)
        if not departure:
            diagnostics["reason"] = "No supported image turn"
            return None
        anchor, real = departure
        start = times[anchor]
        diagnostics["image_turn_frame"] = anchor
        # Without a speed estimate use a broad post-bounce speed envelope.
        # A single guessed crossing instant cannot establish passage.
        rot = cv2.Rodrigues(cal["rvecs"][anchor])[0]
        eye = -rot.T @ cal["tvecs"][anchor].reshape(3)
        uv = cv2.undistortPoints(real[anchor].reshape(1,2),cal["K"],cal["dist"]).ravel()
        ray = rot.T @ np.r_[uv,1.]
        if ray[2] >= -.01:
            return None
        distance = depth - (eye[1] + ray[1]*(BALL_RADIUS_M-eye[2])/ray[2])
        if not 1. < distance < 9.:
            return None
        early, nominal, late = (start+distance/speed for speed in (42.,22.,11.))
    incoming = [i for i in sorted(real) if times[i] <= start]
    outgoing = [i for i in sorted(real) if times[i] > start]
    if (len(incoming) < 5 or len(outgoing) < 2 or not cal["valid_pose"][anchor]
            or any(min(real) < cut <= anchor for cut in cal.get("motion_breaks", ()))
            or times[outgoing[0]]-start > .08 or start-times[incoming[-1]] > .09):
        return None
    # For a fitted track with uncertain camera geometry, keep only the observed
    # crossing time. Re-measure lateral position directly from the video.
    if "inliers" in flight:
        curve = np.asarray(flight["curves_3d"]["post_to_impact"])
        end = flight["t0_abs"] + flight["t_impact_rel"]
        if curve[0,1] <= depth <= curve[-1,1]:
            nominal = float(np.interp(depth,curve[:,1],np.linspace(start,end,len(curve))))
            early, late = nominal-.023, nominal+.023
    ids = [i for i,t in enumerate(times) if start-.12 <= t <= late+.13
           and not dup[i] and cal["valid_pose"][i]]
    view = _registered_view(frames, cal, anchor, ids, depth)
    if not view or times[ids[-1]] < late:
        return None
    rv, tv = cal["rvecs"][anchor], cal["tvecs"][anchor]
    transforms, centre, scale = view
    image_turn = "image_turn_frame" in diagnostics
    seed_ids = outgoing[:2] if image_turn else outgoing[:4]
    if any(i not in transforms for i in seed_ids) or times[seed_ids[-1]] >= early:
        return None
    seed = {i:cv2.invertAffineTransform(transforms[i]) @ np.r_[real[i],1.] for i in seed_ids}
    if (seed[seed_ids[0]][1]-seed[seed_ids[-1]][1] < .05*scale
            or np.diff(times[seed_ids]).max() > .08):
        return None
    blobs = _candidates(frames, transforms, centre, scale, peaks=image_turn)
    paths = _follow(seed, blobs, times, scale)
    score, path = paths[0]
    if image_turn:
        window = _observed_window(path, times, anchor, real[anchor], cal, distance)
        if window is None:
            diagnostics["reason"] = "No stable crossing time from observed rise"
            return None
        early, nominal, late = window
        diagnostics["timing"] = "observed_rise"
    elif not _screen(path, ids, early, nominal, late, times, scale):
        # Try local peaks when the ball blends with a larger bright region.
        peaks = _candidates(frames, transforms, centre, scale, peaks=True)
        paths = _follow(seed, peaks, times, scale, check_curve=True)
        score, path = paths[0]
        diagnostics["retry"] = "local_peaks"
    path = {j:xy for j,xy in path.items() if times[j] <= late+.065}
    diagnostics.update(anchor=anchor, seed_frames=seed_ids, frames=list(path),
                       time_range_s=[float(early),float(late)])
    supported = _screen(path, ids, early, nominal, late, times, scale)
    if not supported or len(path)-len(seed) < 5:
        diagnostics["reason"] = "Insufficient moving ball observations across crease window"
        return None
    i, hits = supported
    if any(s >= score-1 and i in alt and np.linalg.norm(alt[i]-path[i]) > .10*scale
           for s,alt in paths[1:]):
        diagnostics["reason"] = "Competing image tracks"
        return None
    rotation = cv2.Rodrigues(rv)[0]
    eye = -rotation.T @ tv.reshape(3)
    def at_crease(j):
        u,v = cv2.undistortPoints(path[j].reshape(1,2),cal["K"],cal["dist"]).ravel()
        ray = rotation.T @ [u,v,1.]
        return eye + ray*((depth-eye[1])/ray[1])
    xyz = at_crease(i)
    interval = np.array([at_crease(j) for j in hits if early-.02 <= times[j] <= late+.02])
    spread = np.max(abs(interval-xyz),axis=0)
    if (not np.isfinite(interval).all() or not BALL_RADIUS_M < xyz[2] < 3
            or spread[0] > .30 or np.linalg.norm(path[i]-path[seed_ids[0]]) < .28*scale):
        diagnostics["reason"] = "Inconsistent crease geometry"
        return None
    # Screening tolerances only. Candidate status always requires manual verification.
    point = Passage(i,float(times[i]),tuple(map(float,xyz)),max(.12,float(spread[0])+.05),
                    (hits[0],hits[-1]),max(.20,float(spread[2])+.08))
    def pixel(j):
        return (transforms[j] @ np.r_[path[j],1.]).tolist()
    info = dict(method="registered_image", anchor=anchor, transform=transforms[i].tolist(),
                time_range_s=diagnostics["time_range_s"], frames=list(path), pixel=pixel(i),
                observations=[dict(frame=j,pixel=pixel(j)) for j in path])
    return point, info
