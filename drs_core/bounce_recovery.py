"""Rejoin fragmented detector tracks at a bounce. No invented observations."""
import cv2
import numpy as np

from .ball_recovery import motion_blobs, temporal_difference
from .elevated import anchored_fit, plane_map, stabilize, turns
from .metrology import BALL_RADIUS_M
from .physics_drs import (DETECTOR_SOURCES, MAX_OBSERVATION_GAP, _extract_candidate_chains,
                          _reject_stump_relative_static)


def between(frames, cal, timing, a, b, size):
    """Measure up to two missed exposures between real detections on one arc."""
    lo, hi = a["frame"], b["frame"]
    times = timing["t_true"]
    delta = times[hi]-times[lo]
    if (not 0 < delta <= .14 or size < 4 or timing["is_dup"][lo] or timing["is_dup"][hi]
            or any(p["source"] not in DETECTOR_SOURCES for p in (a,b))):
        return []
    ids = [i for i in range(lo+1,hi) if not timing["is_dup"][i]]
    if not 1 <= len(ids) <= 2 or not all(cal["valid_pose"][lo:hi+1]):
        return []
    if any(lo < i <= hi for i in cal.get("motion_breaks",())):
        return []
    result = []
    for i in ids:
        if not times[lo] < times[i] < times[hi]:
            continue
        center = np.array([a[k]+(b[k]-a[k])*(times[i]-times[lo])/delta for k in ("u","v")])
        x,y = np.rint(center).astype(int)
        r = round(2.6*size)
        if x < r or y < r or x+r >= cal["W"] or y+r >= cal["H"]:
            continue
        rect = (x-r,y-r,x+r,y+r)
        diff = temporal_difference(frames,cal,timing,i,rect,signed=True)
        patch = frames[i][y-r:y+r,x-r:x+r]
        hits = [p for p in motion_blobs(patch,diff,rect,size,i)
                if .35*size < p["bw"] < 1.6*size and p["bh"] < 2*size
                and np.linalg.norm(center-[p["u"],p["v"]]) < .5*size]
        if len(hits) == 1:
            result.append(dict(hits[0],source="incoming_motion",bracket=[lo,hi]))
    return result


def recover_turn(frames, cal, timing, first, solver, report):
    """Retry only a rejected elevated fit, using detector evidence on both sides."""
    length = solver.pitch_length_m
    times = timing["t_true"]
    valid = {i:[p for p in rows if p["source"] in DETECTOR_SOURCES]
             for i,rows in first.items() if cal["valid_pose"][i] and not timing["is_dup"][i]}
    if len(valid) < 8:
        return None
    ref = min(valid)
    depth = cv2.Rodrigues(cal["rvecs"][ref])[0][2,1]*length+cal["tvecs"][ref].ravel()[2]
    diameter = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
    radius = float(np.clip(diameter*10./timing["effective_fps"], 2., 7.))
    clean = _reject_stump_relative_static(valid,cal,timing,length,static_rad=radius)
    proposals = []
    patches = {}
    for chain in _extract_candidate_chains(clean,timing,max_gap_sec=.14,min_chain_len=8):
        xy,_ = stabilize(chain,cal)
        if xy is None:
            continue
        ids = [p["frame"] for p in chain]
        for end in range(4,len(chain)-3):
            i = ids[end]
            # Image scale near the bounce, independent of the detector box size.
            depth = cv2.Rodrigues(cal["rvecs"][i])[0][2,1]*length*.7+cal["tvecs"][i].ravel()[2]
            size = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
            for j in range(end+1,min(end+4,len(chain)-2)):
                dt = np.diff(times[ids[j:j+3]])
                if (times[ids[j]]-times[i] > .14 or np.min(dt) <= 0 or max(dt) > MAX_OBSERVATION_GAP
                        or not all(cal["valid_pose"][ids[end-4]:ids[j+2]+1])):
                    continue
                d1,d2 = np.diff(xy[j:j+3],axis=0)
                if (d1[1] >= 0 or d2[1] >= 0 or np.linalg.norm(d2-d1*dt[1]/dt[0]) > .85*size):
                    continue
                # A weak false match on a crossing foot can interrupt the reversal.
                if any(p["conf"] >= .25 for p in chain[end+1:j]):
                    continue
                for start in range(max(0,end-11),end-3):
                    lo,hi = ids[start],ids[j+2]
                    if (not all(cal["valid_pose"][lo:hi+1])
                            or any(lo < f <= hi for f in cal.get("motion_breaks",()))):
                        continue
                    if np.any(np.diff(xy[start:end+1,1]) < -size):
                        continue
                    pre = [chain[start]]
                    for b in chain[start+1:end+1]:
                        a = pre[-1]
                        key = (id(a), id(b), round(size,1))
                        if key not in patches:
                            patches[key] = between(frames,cal,timing,a,b,size)
                        pre.extend(patches[key])
                        pre.append(b)
                    arc = pre + chain[j:]
                    for _,hit,rb,err in turns(arc,cal,timing,length,bracket=len(pre)):
                        score = err + .2*np.linalg.norm(d2-d1*dt[1]/dt[0]) - .55*(end-start)
                        proposals.append((score,pre,arc,hit,rb))
    for _,points,arc,hit,rb in sorted(proposals,key=lambda p:p[0])[:8]:
        fit = anchored_fit(points,hit,rb,cal,timing,solver)
        if fit is None:
            continue
        anchors = [p for p in fit["pre_inliers"] if p["source"] in DETECTOR_SOURCES]
        if len(anchors) < 5:
            continue
        left,right = points[-1]["frame"],arc[len(points)]["frame"]
        if not times[left] <= fit["t_bounce_abs"] <= times[right]:
            continue
        measured = [p for p in fit["pre_inliers"] if p["source"] == "incoming_motion"]
        report["bounce_recovery"] = dict(bracket_frames=[left,right],incoming_detector_frames=[
            p["frame"] for p in anchors], motion_frames=[p["frame"] for p in measured],
            outgoing_detector_frames=[p["frame"] for p in arc[len(points):len(points)+3]])
        for p in measured:
            first.setdefault(p["frame"],[]).append(p)
        return dict(fit,full_chain=arc,recovered_bracket=(left,right))
    return None


def _arc_patch(frames, cal, timing, i, center, diameter):
    """Return a compact change, never the predicted centre of the crop."""
    x,y = np.rint(center).astype(int)
    r = round(2.5*diameter)
    if x < r or y < r or x+r >= cal["W"] or y+r >= cal["H"]:
        return None
    rect = (x-r,y-r,x+r,y+r)
    diff = temporal_difference(frames,cal,timing,i,rect,signed=True)
    patch = frames[i][y-r:y+r,x-r:x+r]
    hits = [p for p in motion_blobs(patch,diff,rect,diameter,i)
            if .42*diameter <= p["bw"] <= 1.5*diameter and p["bh"] <= 1.8*diameter
            and np.linalg.norm(center-[p["u"],p["v"]]) <= .65*diameter]
    if len(hits) == 1:
        return dict(hits[0],source="arc_motion")


def image_arc(frames, cal, timing, first, length):
    """Review-only path across a longer detector dropout. No 3D or impact inference."""
    times = timing["t_true"]
    valid = {i:[p for p in rows if p["source"] in DETECTOR_SOURCES and p["conf"] >= .12]
             for i,rows in first.items() if cal["valid_pose"][i] and not timing["is_dup"][i]}
    clean = _reject_stump_relative_static(valid,cal,timing,length,static_rad=5.)
    chains = _extract_candidate_chains(clean,timing,max_gap_sec=.10,min_chain_len=4)
    best = None
    for tail in chains:
        for k in range(2,len(tail)-1):
            turn = tail[k]["frame"]
            depth = (plane_map(cal,turn) @ [0.,.75*length,1.])[2]
            size = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
            last = tail[k-2:k+2]
            xy,_ = stabilize(last,cal)
            if size < 4 or xy is None:
                continue
            steps = np.diff(xy,axis=0)
            if (min(steps[:2,1]) < .6*size or steps[2,1] > -.5*size
                    or max(abs(steps[:,0])) > 1.4*size):
                continue
            for head in chains:
                a,b = head[-1]["frame"],last[0]["frame"]
                if not .10 < times[b]-times[a] <= .42:
                    continue
                ids = [i for i in range(a+1,b) if not timing["is_dup"][i]]
                if not 2 <= len(ids) <= 12:
                    continue
                lead = head[-10:]
                end = last[-1]["frame"]
                start = lead[0]["frame"]
                if (not all(cal["valid_pose"][start:end+1])
                        or any(start < i <= end for i in cal.get("motion_breaks",()))):
                    continue
                anchors = lead+last[:3]
                pixels,ref = stabilize(anchors,cal)
                ts = times[[p["frame"] for p in anchors]]-times[turn]
                if pixels is None or np.ptp(pixels[:,1]) < 4*size:
                    continue
                # The parabola only guides a search in stabilized image space.
                poly = np.polyfit(ts,pixels,2)
                residual = np.vander(ts,3) @ poly - pixels
                if poly[0,1] <= 0 or np.max(np.linalg.norm(residual,axis=1)) > .45*size:
                    continue
                hits = []
                for i in ids:
                    t = times[i]-times[turn]
                    expected = np.array([t*t,t,1.]) @ poly
                    q = plane_map(cal,i) @ np.linalg.solve(ref,np.r_[expected,1.])
                    if q[2] <= 0:
                        continue
                    hit = _arc_patch(frames,cal,timing,i,q[:2]/q[2],size)
                    if hit:
                        hits.append(hit)
                if len(hits) < .7*len(ids):
                    continue
                track = lead+hits+last
                if np.max(np.diff(times[[p["frame"] for p in track]])) > MAX_OBSERVATION_GAP+1e-6:
                    continue
                # Follow a short rising segment until a measurement is ambiguous.
                for i in range(end+1,len(frames)):
                    if (not cal["valid_pose"][i] or i in cal.get("motion_breaks",())
                            or times[i]-times[turn] > .16):
                        break
                    if timing["is_dup"][i]:
                        continue
                    p,q = track[-2:]
                    dt = times[q["frame"]]-times[p["frame"]]
                    frac = (times[i]-times[q["frame"]])/dt
                    target = np.array([q[c]+frac*(q[c]-p[c]) for c in ("u","v")])
                    if q["frame"] == end:
                        # The first interval can include contact with the ground.
                        # Search up to the incoming vertical speed, then use the
                        # velocity measured entirely on the departing segment.
                        down = steps[1,1]/(times[turn]-times[last[1]["frame"]])
                        reach = down*(times[i]-times[end])
                        options = []
                        for y in np.linspace(target[1], q["v"]-reach, 4):
                            option = _arc_patch(frames,cal,timing,i,np.array([target[0],y]),size)
                            if option and all(np.hypot(option["u"]-v["u"],option["v"]-v["v"]) > .3*size
                                              for v in options):
                                options.append(option)
                        hit = options[0] if len(options) == 1 else None
                    else:
                        hit = _arc_patch(frames,cal,timing,i,target,size)
                    if not hit or hit["v"] >= q["v"]:
                        break
                    track.append(hit)
                if len(track) >= len(lead)+len(hits)+5 and (best is None or len(track)>len(best["points"])):
                    points = [dict(frame=int(p["frame"]), u=float(p["u"]), v=float(p["v"]),
                                   source=p["source"]) for p in track]
                    best = dict(points=points, image_turn_frame=int(turn), predicted_frames=0,
                                decision_basis="estimated_only", detector_gap=[int(a),int(b)])
    return best
