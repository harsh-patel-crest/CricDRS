"""Independent visual contact cues. A cue never certifies bat/pad order."""
from itertools import product

import cv2
import numpy as np

from .elevated import plane_map
from .physics_drs import DETECTOR_SOURCES, integrate_rk4_drag, project_per_frame
from .metrology import BALL_RADIUS_M


def distance(pixel, a, b):
    ab = b-a
    return float(np.linalg.norm(pixel-a-ab*np.clip((pixel-a)@ab/max(1., ab@ab),0.,1.)))


def anatomy(image, pose, point, diameter, residual=0.):
    """Measure shin capsules and look for parallel blade edges anchored to wrists."""
    if pose is None or pose.get("keypoints") is None:
        return {}
    kp = np.asarray(pose["keypoints"])
    conf = pose.get("keypoint_conf")
    if len(kp) < 17 or conf is None or len(conf) < 17:
        return {}
    box = pose["batter_box"]
    height = box[3]-box[1]
    result = {}
    legs = []
    for knee, foot in ((13,15),(14,16)):
        if min(conf[knee],conf[foot]) >= .5:
            a, b = kp[knee], kp[foot]
            if .09*height < np.linalg.norm(b-a) < .55*height:
                legs.append((distance(point,a,b),a,b,knee))
    if legs:
        gap,a,b,knee = min(legs,key=lambda item:item[0])
        reach = float(.051*height+.5*diameter+residual)
        result.update(shin_distance_px=gap, pad_near=bool(gap <= reach),pad_reach_px=reach,shin_id=knee,
                      shin=[a.tolist(),b.tolist()],
                      shins=[[p.tolist(),q.tolist()] for _,p,q,_ in legs])
    hands = [kp[j] for j in (9,10) if conf[j] >= .5]
    if not hands or height < 60:
        return result
    wrist = np.mean(hands,axis=0)
    x,y = np.maximum(0,wrist-.64*height).astype(int)
    r,s = np.ceil(wrist+.64*height).astype(int)
    crop = image[y:s,x:r]
    if crop.size == 0:
        return result
    edges = cv2.Canny(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),45,115)
    lines = cv2.HoughLinesP(edges,1,np.pi/180,max(10,round(.07*height)),
                             minLineLength=.135*height,maxLineGap=.035*height)
    if lines is None:
        return result
    candidates = []
    for row in lines[:80]:
        a,b = row.reshape(2,2).astype(float)+[x,y]
        if np.linalg.norm(a-wrist) > np.linalg.norm(b-wrist):
            a,b = b,a
        v = (b-a)/max(1.,np.linalg.norm(b-a))
        normal = np.array([-v[1],v[0]])
        if (abs(normal@(wrist-a)) < .07*height and -.04*height < v@(a-wrist) < .28*height
                and .19*height < v@(b-wrist) < .64*height):
            candidates.append((a,b,v,normal))
    best = None
    for i,(a,b,v,n) in enumerate(candidates):
        for c,d,w,_ in candidates[i+1:]:
            separation = n@(c-a)
            if v@w < .992 or not .028*height <= abs(separation) <= .095*height:
                continue
            lo,hi = max(0.,(c-a)@v),min((b-a)@v,(d-a)@v)
            if hi-lo < .1*height:
                continue
            u,z = a+lo*v+.5*separation*n, a+hi*v+.5*separation*n
            gap = distance(point,u,z)
            if best is None or gap < best:
                best = gap
                result.update(blade_distance_px=gap, blade_width_px=float(abs(separation)),
                              bat_reach_px=float(.5*abs(separation)+diameter+residual),
                              blade=[u.tolist(),z.tolist()],
                              # Allow half a ball of edge localization error.
                              bat_near=bool(gap <= .5*abs(separation)+diameter+residual))
    return result


def position(track, seconds, solver):
    dt = (np.atleast_1d(seconds)-track["t_bounce_abs"])*track.get("time_scale",1.)
    return integrate_rk4_drag(np.array(track["r_bounce"]),np.array(track["v1"]),
                              np.maximum(0.,dt),solver.k_d)[0]


def deflection(track, first, cal, timing, solver, end):
    """Fit a continuous kink against an uninterrupted RK4 projection in a fixed view.

    After contact only the short image-plane direction is observable. Use three
    independent exposures and penalize fitting a new velocity and time.
    """
    t = timing["t_true"]
    fps = timing["effective_fps"]
    ref = plane_map(cal,end)
    rows = []
    for i in range(end+1,len(t)):
        if (not cal["valid_pose"][i] or i in cal.get("motion_breaks",())
                or t[i]-t[end] > min(.23,6.1/fps)):
            break
        if timing["is_dup"][i]:
            continue
        choices = []
        for p in first.get(i,[]):
            if p["source"] not in DETECTOR_SOURCES or p["conf"] < .04:
                continue
            uv = ref @ np.linalg.solve(plane_map(cal,i),[p["u"],p["v"],1.])
            if uv[2] > 0:
                choices.append(uv[:2]/uv[2])
        if choices:
            rows.append((i,choices[:5]))
        if len(rows) == 5:
            break
    # The first frame may contain only clutter during occlusion. Never
    # bridge a gap in the departing segment using a synthetic measurement.
    for offset in (0,1):
        run = rows[offset:offset+4]
        if len(run) >= 3 and t[run[0][0]]-t[end] <= .10:
            match = _change(track, cal, solver, end, run, t, fps)
            if match:
                return match
    # A bat edge or pad can hide one interior exposure. Only accept a
    # unique four-detection solution across that gap, never a filled pixel.
    if len(rows) == 5 and t[rows[0][0]]-t[end] <= .10:
        alternatives = []
        for skip in (1,2,3):
            run = rows[:skip]+rows[skip+1:]
            match = _change(track, cal, solver, end, run, t, fps)
            if match and match["residual_px"] <= 2. and match["score_gain"] >= 14:
                alternatives.append(dict(match, excluded_frame=rows[skip][0]))
        if len(alternatives) == 1:
            return alternatives[0]
    return None


def _change(track, cal, solver, end, rows, t, fps, stance=None):
    ids = [i for i,_ in rows]
    ts = t[ids]
    if np.max(np.diff(ts)) > .10:
        return None
    lo = max(t[end]-.35/fps,track["t_bounce_abs"]+.005)
    hi = min(ts[0]-.003,t[end]+1.6/fps)
    if lo >= hi:
        return None
    grid = np.linspace(lo,hi,41)
    xyz = position(track,grid,solver)
    anchor = project_per_frame(xyz,np.full(len(grid),end),cal)
    expected = project_per_frame(position(track,ts,solver),np.full(len(ts),end),cal)
    before = project_per_frame(position(track,[t[end]],solver),np.array([end]),cal)[0]
    incoming = (expected[0]-before)/(ts[0]-t[end])
    delta = ts[None,:]-grid[:,None]
    best = None
    for seq in product(*(q for _,q in rows)):
        observed = np.array(seq)
        relative = observed[None,:,:]-anchor[:,None,:]
        velocity = np.sum(relative*delta[:,:,None],axis=1)/np.sum(delta**2,axis=1)[:,None]
        residual = relative-velocity[:,None,:]*delta[:,:,None]
        rms = np.sqrt(np.mean(np.sum(residual**2,axis=2),axis=1))
        if stance is None:
            k = int(rms.argmin())
        else:
            # One uncertain depth observation alongside the actual departing pixels.
            offset = solver.pitch_length_m-xyz[:,1]-stance["target_from_stumps_m"]
            cost = len(ids)*(rms/max(1.5,rms.min()))**2 + (offset/stance["depth_sigma_m"])**2
            k = int(cost.argmin())
        speed = np.linalg.norm(velocity[k])
        if not solver.pitch_length_m-4 <= xyz[k,1] < solver.pitch_length_m:
            continue
        depth = (cv2.Rodrigues(cal["rvecs"][end])[0]@xyz[k]+cal["tvecs"][end].reshape(3))[2]
        diameter = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
        baseline = np.linalg.norm(observed-expected,axis=1)
        gain = len(ids)*2*np.log(np.mean(baseline**2)/max(1.,rms[k]**2)+1e-9)-3*np.log(2*len(ids))
        if (rms[k] > max(3.,.48*diameter) or gain < 10 or speed < 5*diameter
                or speed > 220*diameter or np.linalg.norm(velocity[k]-incoming) < 18*diameter
                or np.max(np.linalg.norm(residual[k],axis=1)) > max(5.,.8*diameter)):
            continue
        if best is None or rms[k] < best["residual_px"]:
            best = dict(time_s=float(grid[k]), position_m=xyz[k].tolist(), frames=ids,
                        stabilized_pixels=observed.tolist(),
                        residual_px=float(rms[k]), score_gain=float(gain),
                        speed_ratio_2d=float(speed/max(1.,np.linalg.norm(incoming))))
    return best


def _recover_departure(track, first, frames, cal, timing, solver, end, perception):
    """Look for missed detections near the batter. Never add these to the approach."""
    from .flight_recovery import _search, continuous
    from .ball_recovery import merge_hits

    t = timing["t_true"]
    fps = timing["effective_fps"]
    anchor = position(track, [t[end]+.7/fps], solver)[0]
    if not solver.pitch_length_m-4.5 <= anchor[1] <= solver.pitch_length_m+.5:
        return None
    candidates = dict(first)
    recovered = set()
    for i in range(end+1, len(frames)):
        if t[i]-t[end] > min(.23,6.1/fps) or not continuous(cal,end,i):
            break
        if timing["is_dup"][i]:
            continue
        depth = cv2.Rodrigues(cal["rvecs"][i])[0][2]@anchor + cal["tvecs"][i].reshape(3)[2]
        diameter = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
        pixel = project_per_frame(anchor[None,:],np.array([i]),cal)[0]
        hits = _search(frames, cal, timing, perception, i, pixel, diameter, {})
        hits = [p for p in hits if p["source"] in DETECTOR_SOURCES and p["conf"] >= .04]
        if hits:
            candidates[i] = merge_hits(list(first.get(i,[]))+hits, diameter)
            recovered.add(i)
    if recovered:
        match = deflection(track,candidates,cal,timing,solver,end)
        if match:
            match["crop_search_frames"] = sorted(recovered.intersection(match["frames"]))
            return match
    return None


def classify_contact(contact, wicket=None):
    """Separate the likely object from external review and from geometric predictions."""
    joint = contact.get("interception",{})
    current = contact["status"]
    if wicket:
        contact["wicket_motion"] = wicket
    if (joint.get("status") == "conflict" or contact.get("stance",{}).get("status") == "conflict"):
        kind = "unresolved"
    elif joint.get("status") in ("refined","supported"):
        kind = joint.get("order","unresolved")
        if kind not in (current,"ambiguous") and current != "ambiguous":
            kind = "ambiguous"
    else:
        kind = current
    sweep = contact.get("sweep",{})
    if joint.get("status") not in ("refined","supported","conflict"):
        if ((kind=="pad_candidate" and sweep.get("bat")) or
                (kind=="bat_candidate" and sweep.get("pad"))):
            kind = "ambiguous"
        elif kind == "deflection" and sweep:
            hits = [key for key in ("bat","pad") if sweep.get(key)]
            if hits:
                kind = hits[0]+"_candidate" if len(hits)==1 else "ambiguous"
    if wicket:
        if current == "unresolved":
            kind = "wicket_candidate"
        elif current == "deflection":
            kind = "ambiguous"
        elif abs(wicket["frame"]-contact["nearest_frame"]) <= 1:
            kind = "ambiguous"
    contact["classification"] = kind
    if kind == "wicket_candidate":
        contact["status"] = kind
    return contact


def swept_gear(window, when, times):
    """Check a blade or shin crossing the deflection pixel between two exposures."""
    left = [r for r in window if times[r["frame"]] <= when]
    right = [r for r in window if times[r["frame"]] > when]
    if not left or not right:
        return {}
    a,b = left[-1],right[0]
    t0,t1 = times[a["frame"]],times[b["frame"]]
    if not 0 < t1-t0 <= .08:
        return {}
    fraction = (when-t0)/(t1-t0)
    result = {}
    for name,axis,reach in (("bat","blade","bat_reach_px"),("pad","shin","pad_reach_px")):
        if any(axis not in r or reach not in r for r in (a,b)):
            continue
        if name == "pad" and a.get("shin_id") != b.get("shin_id"):
            continue
        # Work relative to the projected turn so camera translation cancels.
        p,q = [np.asarray(r[axis])-r["projected_pixel"] for r in (a,b)]
        v,w = p[1]-p[0],q[1]-q[0]
        if (v@w < .6*np.linalg.norm(v)*np.linalg.norm(w)
                or np.max(np.linalg.norm(p-q,axis=1)) > 1.5*max(np.linalg.norm(v),np.linalg.norm(w))):
            continue
        segment = p + fraction*(q-p)
        radius = (1-fraction)*a[reach]+fraction*b[reach]
        result[name] = bool(distance(np.zeros(2),*segment) <= radius)
    return result


def assess_contact(track, first, frames, cal, timing, solver, detector=None, perception=None):
    unknown = dict(status="unresolved", first_contact="unknown", verified=False)
    if "v1" not in track or cal.get("alignment_only"):
        return unknown
    t = timing["t_true"]
    if "last_observation_frame" in track:
        end = track["last_observation_frame"]
    else:
        ids = [p["frame"] for p in track["inliers"] if p["phase"]=="post" and p["err_px"]<=7.
               and (track["impact_source"]=="predicted" or p["frame"]<=track["impact_frame"])]
        if not ids:
            return unknown
        end = max(ids)
    if not cal["valid_pose"][end] or timing["is_dup"][end]:
        return unknown
    kink = deflection(track,first,cal,timing,solver,end)
    if kink is None and perception is not None and cal.get("frame_motion") is not None:
        kink = _recover_departure(track,first,frames,cal,timing,solver,end,perception)
    return _contact_window(track, frames, cal, timing, solver, detector, end, kink)


def _contact_window(track, frames, cal, timing, solver, detector, end, kink):
    unknown = dict(status="unresolved",first_contact="unknown",verified=False)
    t = timing["t_true"]
    when = kink["time_s"] if kink else t[end]
    window = []
    for i in range(len(t)):
        a,b = sorted((end,i))
        if (abs(t[i]-when) > 1.55/timing["effective_fps"] or timing["is_dup"][i]
                or not all(cal["valid_pose"][a:b+1])
                or any(a<j<=b for j in cal.get("motion_breaks",()))):
            continue
        point = position(track,[when],solver)[0]
        pixel = project_per_frame(point[None,:],np.array([i]),cal)[0]
        depth = (cv2.Rodrigues(cal["rvecs"][i])[0]@point+cal["tvecs"][i].reshape(3))[2]
        diameter = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
        pose = detector(frames,cal,i) if detector else None
        # A contact bracket inherits the localization error of the departing fit.
        cues = anatomy(frames[i],pose,pixel,diameter,kink["residual_px"] if kink else 0.)
        window.append(dict(frame=i, projected_pixel=pixel.tolist(), **cues))
    if not window:
        return unknown
    nearest = min(window,key=lambda row:abs(t[row["frame"]]-when))
    result = dict(unknown, window=window, anchor_frame=int(end), nearest_frame=nearest["frame"])
    if kink:
        result["sweep"] = swept_gear(window,when,t)
        pad,bat = (any(r.get(key) and abs(t[r["frame"]]-when) <= .8/timing["effective_fps"]
                       for r in window) for key in ("pad_near","bat_near"))
        cue = "ambiguous" if pad and bat else "pad_candidate" if pad else "bat_candidate" if bat else "deflection"
        # The ball is airborne. Its pixel cannot be mapped to the ground as a foot.
        # Retain the continuous 3D intersection and the distinct exposure separately.
        kink["distance_to_stumps_m"] = float(solver.pitch_length_m - kink["position_m"][1])
        kink["offset_from_anchor_s"] = float(when-t[end])
        result.update(status=cue, deflection=kink, pad_candidate=bool(pad), bat_candidate=bool(bat))
    return result

def check_stance(flight, original, contact, frames, cal, timing, solver, detector):
    """Use the earliest supported 3D intersection as a soft depth observation."""
    from .stance import stance_depth
    from .interception import intercept, refit_full
    from .refinement import refine_short

    foot = stance_depth(contact,frames,cal,timing)
    kink = contact["deflection"]
    before = kink["distance_to_stumps_m"]
    if foot:
        contact["stance"] = foot
        foot["unconstrained_depth_m"] = before
        if abs(before-foot["target_from_stumps_m"]) > 2.5*foot["depth_sigma_m"]:
            foot["status"] = "conflict"
            if not contact.get("bat_candidate") and not any(len(r.get("shins",[]))>1 for r in contact["window"]):
                return contact
    joint = intercept(flight,contact,frames,cal,timing,solver,foot)
    contact["interception"] = joint
    if not joint["objects"]:
        return contact
    if "entry_s" not in joint:
        joint["status"] = "unresolved" if any("possible_s" in o for o in joint["objects"]) else "conflict"
        return contact
    target = joint["target_from_stumps_m"]
    stance = dict(time_s=kink["time_s"],target_from_stumps_m=target,
                  depth_sigma_m=joint["depth_sigma_m"],unconstrained_depth_m=before,
                  status="measured",source=joint["earliest_kind"])
    if foot:
        stance.update({key:foot[key] for key in ("foot_from_stumps_m","foot_beyond_crease_m","samples")})
    contact["stance"] = stance
    if (abs(before-target) > 2.5*stance["depth_sigma_m"]
            or abs(joint["entry_s"]-kink["time_s"]) > .55/timing["effective_fps"]):
        joint["status"] = stance["status"] = "conflict"
        return contact
    joint["status"] = "supported"
    candidate = flight
    projection = flight.get("projection_review")
    if original is not None and projection:
        stance["unconstrained_wicket_m"] = projection["path"][-1]
        refined = refine_short(original,cal,timing,solver,stance)
        if refined is not original and refined.get("projection_review"):
            candidate = refined
    elif original is None and "inliers" in flight:
        stance["unconstrained_wicket_m"] = flight["r_stumps"]
        stance["unconstrained_uncertainty"] = flight["uncertainty"]
        candidate = refit_full(flight,cal,timing,solver,stance) or flight
    rows = [(i,[uv]) for i,uv in zip(kink["frames"],kink["stabilized_pixels"])]
    end = contact["anchor_frame"]
    updated = _change(candidate,cal,solver,end,rows,timing["t_true"],timing["effective_fps"],stance)
    if updated is None:
        return contact
    after = solver.pitch_length_m-updated["position_m"][1]
    if (abs(after-target) >= abs(before-target) or updated["residual_px"] > kink["residual_px"]+.75
            or abs(updated["time_s"]-kink["time_s"]) > .45/timing["effective_fps"]):
        return contact
    if "crop_search_frames" in kink:
        updated["crop_search_frames"] = kink["crop_search_frames"]
    revised = _contact_window(candidate,frames,cal,timing,solver,detector,end,updated)
    if (revised.get("nearest_frame") != contact["nearest_frame"]
            or revised["status"] != contact["status"]):
        return contact
    # Recheck moving gear on the revised arc before committing either change.
    check = intercept(candidate,revised,frames,cal,timing,solver,
                      stance_depth(revised,frames,cal,timing))
    if (check.get("earliest_kind") != joint["earliest_kind"]
            or check["order"] != joint["order"]
            or abs(check["entry_s"]-updated["time_s"]) > .55/timing["effective_fps"]):
        return contact
    check["status"] = "refined"
    revised["interception"] = check
    if candidate is not flight and original is not None:
        # Even when the new best fit moves, retain the previous sensitivity probes.
        candidate["sensitivity"]["unconstrained_pixel_targets_m"] = flight["sensitivity"].get(
            "pixel_test_targets_m",[])
        if flight["sensitivity"].get("pixel_test_incomplete"):
            candidate["sensitivity"]["pixel_test_incomplete"] = True
    if candidate is not flight:
        flight.update(candidate)
    stance.update(status="refined",refined_depth_m=float(after),refit_wicket=candidate is not flight)
    revised["stance"] = stance
    return revised
