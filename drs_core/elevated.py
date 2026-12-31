"""Calibrated broadcast-camera fitting for deliveries with a visible bounce."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .metrology import BALL_RADIUS_M, TrackingUnavailable
from .gating import trim_chain_tail
from .physics_drs import (DETECTOR_SOURCES, MAX_OBSERVATION_GAP, find_bounce_rk4,
                          integrate_rk4_drag, project_per_frame, _extract_candidate_chains,
                          _reject_stump_relative_static)


def camera_profile(cal, requested="auto"):
    """Classify by calibrated geometry instead of filename, aspect ratio or fps."""
    ids = np.flatnonzero(cal["valid_pose"])
    if not len(ids):
        raise TrackingUnavailable("No camera pose for trajectory fitting")
    eyes = [-cv2.Rodrigues(cal["rvecs"][i])[0].T @ np.asarray(cal["tvecs"][i]).reshape(3)
            for i in ids]
    _,y,height = np.median(eyes,axis=0)
    if requested != "auto":
        return requested
    return "elevated" if y < -18 and height > 4 else "close"


def plane_map(cal, i):
    """Map pitch XY at the height of the centre of a grounded ball to pixels."""
    R = cv2.Rodrigues(cal["rvecs"][i])[0]
    t = np.asarray(cal["tvecs"][i]).reshape(3)
    return cal["K"] @ np.column_stack((R[:,:2], t+BALL_RADIUS_M*R[:,2]))


def stabilize(chain, cal):
    # The plane map compensates camera motion between frames. Only at bounce
    # is a ray-plane intersection interpreted as the ball's world position.
    ref = plane_map(cal,chain[0]["frame"])
    xy = []
    for p in chain:
        ray = np.array([p["u"],p["v"],1.])
        q = ref @ np.linalg.solve(plane_map(cal,p["frame"]),ray)
        if abs(q[2]) < 1e-8:
            return None, None
        xy.append(q[:2]/q[2])
    return np.array(xy),ref


def turns(chain,cal,timing,length, *, bracket=None, outgoing=2, rejections=None):
    """Locate a sub-frame change in velocity with a shared position at the join."""
    if outgoing not in (2, 4):
        raise ValueError("Expected two or four outgoing observations")
    xy,ref = stabilize(chain,cal)
    if xy is None:
        if rejections is not None:
            rejections.append(dict(stage="turns", split=None, reason="stabilize_failed"))
        return
    times = timing["t_true"][[p["frame"] for p in chain]]
    for split in range(5,len(chain)-outgoing+1):
        if bracket is not None and split != bracket:
            continue
        lo = max(0,split-8)
        hi = split+outgoing
        ts = times[lo:hi]
        edge = split-lo
        gaps = np.diff(ts)
        if bracket is not None:
            # Only the interval straddling a hidden bounce may be longer.
            # Require a continuous three-detection departure in the caller.
            limit = min(.14, 3.1/timing["effective_fps"])
            if gaps[edge-1] > limit+1e-6:
                if rejections is not None:
                    rejections.append(dict(stage="turns", split=int(split), reason="bracket_gap",
                                           gap_s=round(float(gaps[edge-1]), 4), limit_s=round(float(limit), 4)))
                continue
            gaps = np.delete(gaps,edge-1)
        max_gap = float(np.max(gaps))
        pre_span = float(ts[edge-1]-ts[0])
        if max_gap > MAX_OBSERVATION_GAP+1e-6 or pre_span < .09:
            if rejections is not None:
                reasons = []
                if max_gap > MAX_OBSERVATION_GAP+1e-6:
                    reasons.append("max_gap")
                if pre_span < .09:
                    reasons.append("short_pre_window")
                rejections.append(dict(stage="turns", split=int(split), reason=",".join(reasons),
                                       max_gap_s=round(max_gap, 4), pre_span_s=round(pre_span, 4)))
            continue
        pos = xy[lo:hi]
        # Fit the last part of the incoming arc and the first outgoing
        # segment. A quadratic absorbs gravity even for a nearly flat image arc.
        best = None
        for hit in np.linspace(ts[edge-1],ts[edge],17):
            t = ts-hit
            A = np.column_stack([np.ones(len(t)),t,np.minimum(t,0.)**2,np.maximum(t,0.)])
            if outgoing >= 4:
                A = np.column_stack([A,np.maximum(t,0.)**2])
            beta = np.linalg.lstsq(A,pos,rcond=None)[0]
            rms = float(np.sqrt(np.mean(np.sum((pos-A@beta)**2,axis=1))))
            if best is None or rms < best[0]:
                best = rms,hit,beta
        error,hit,coeff = best
        if bracket is not None and max(hit-ts[edge-1],ts[edge]-hit) > MAX_OBSERVATION_GAP+1e-6:
            if rejections is not None:
                rejections.append(dict(stage="turns", split=int(split), reason="bracket_hit_gap",
                                       pre_hit_gap_s=round(float(hit-ts[edge-1]), 4),
                                       post_hit_gap_s=round(float(ts[edge]-hit), 4)))
            continue
        pixel,velocity,_,change = coeff[:4]
        q = np.linalg.solve(ref,np.r_[pixel,1.])
        if q[2] <= 0:
            if rejections is not None:
                rejections.append(dict(stage="turns", split=int(split), reason="behind_camera"))
            continue
        rb = np.r_[q[:2]/q[2],BALL_RADIUS_M]
        if abs(rb[0]) > 2 or not 3 <= rb[1] < length-.3:
            if rejections is not None:
                rejections.append(dict(stage="turns", split=int(split), reason="bounce_out_of_bounds",
                                       rb=[round(float(rb[0]), 3), round(float(rb[1]), 3)]))
            continue
        diameter = 2*BALL_RADIUS_M*cal["K"][0,0]*q[2]
        # Reject a lateral deflection, a smooth apex, or an isolated jump.
        reasons = []
        if error > min(5.,max(2.,.35*diameter)):
            reasons.append("rms_error")
        if change[1] > -50*diameter:
            reasons.append("dv_change")
        if abs(change[0]) > .48*abs(change[1]):
            reasons.append("lateral_ratio")
        if velocity[1]+change[1] > -20*diameter:
            reasons.append("outgoing_vy")
        if reasons:
            if rejections is not None:
                rejections.append(dict(stage="turns", split=int(split), reason=",".join(reasons),
                                       error=round(float(error), 3), diameter=round(float(diameter), 2),
                                       change_u=round(float(change[0]), 1), change_v=round(float(change[1]), 1),
                                       out_vy=round(float(velocity[1]+change[1]), 1)))
            continue
        yield split,float(hit),rb,error


def anchored_fit(points,hit,rb,cal,timing,solver):
    """Fit the incoming ball in world space with a soft ground-contact constraint."""
    ids = np.array([p["frame"] for p in points])
    t0 = float(timing["t_true"][ids[0]])
    ts = timing["t_true"][ids]-t0
    dt = hit-t0
    if not .12 <= dt <= 1.1 or np.max(np.diff(ts)) > MAX_OBSERVATION_GAP+1e-6:
        return None
    uv = np.array([[p["u"],p["v"]] for p in points])
    weights = np.array([np.sqrt(max(.15,p["conf"]))/max(1.,p["sigma"]) for p in points])
    # Intersect the first ray with an approximate release plane for initialisation.
    R = cv2.Rodrigues(cal["rvecs"][ids[0]])[0]
    C = -R.T @ np.asarray(cal["tvecs"][ids[0]]).reshape(3)
    ray = R.T @ np.linalg.solve(cal["K"],np.r_[uv[0],1.])
    if ray[1] <= 0:
        return None
    r = C+ray*((2.-C[1])/ray[1])
    v = (rb-r)/dt + [0.,0.,4.905*dt]
    v *= 1.+solver.k_d*np.linalg.norm(rb-r)*.5
    lb = np.array([-1.8,.30,1.15,-5.,12.,-10.,-3.5])
    ub = np.array([1.8,6.5,2.60,5.,44.,5.5,3.5])

    def residual(p):
        xyz = integrate_rk4_drag(p[:3],p[3:6],np.r_[ts,dt],k_d=solver.k_d,a_swing_x=p[6])[0]
        delta = project_per_frame(xyz[:-1],ids,cal)-uv
        return np.r_[(delta*weights[:,None]).ravel(),(xyz[-1]-rb)/[.045,.18,.03],p[6]*.45,
                     (p[1]-2.)/1.75,(p[2]-1.95)/.45]

    sol = least_squares(residual,np.clip(np.r_[r,v,0.],lb,ub),bounds=(lb,ub),
                        loss="soft_l1",f_scale=2.,max_nfev=70,x_scale="jac")
    if not sol.success:
        return None
    r,v,ax = sol.x[:3],sol.x[3:6],float(sol.x[6])
    tb,bounce,vb = find_bounce_rk4(r,v,k_d=solver.k_d,a_swing_x=ax)
    if (abs(tb-dt) > .6/timing["effective_fps"] or abs(bounce[2]-BALL_RADIUS_M) > .02
            or vb[2] >= -2.5 or np.linalg.norm(bounce-rb) > .45
            or not 3 <= bounce[1] < solver.pitch_length_m-.3):
        return None
    errs = np.linalg.norm(sol.fun[:2*len(points)].reshape(-1,2),axis=1)/weights
    keep = (errs <= 6.) & (ts <= tb)
    if keep.sum() < max(5,.8*len(points)) or not keep[0] or tb-ts[keep][-1] > .10:
        return None
    rmse = float(np.sqrt(np.mean(errs[keep]**2)))
    return dict(f0=int(ids[0]),t0_abs=t0,r0=r,v0=v,a_swing_x=ax,t_bounce_rel=tb,
                t_bounce_abs=t0+tb,r_bounce=bounce,v_at_bounce=vb,rmse_px=rmse,
                pre_inliers=[p for p,ok in zip(points,keep) if ok],observed_turn=hit,
                bounce_anchor=rb)


def fit_elevated(first,cal,timing,solver):
    """Rank candidate bounces by raw pre-flight support and a local change of direction."""
    valid = {i:[p for p in ds if p["source"] in DETECTOR_SOURCES]
             for i,ds in first.items() if cal["valid_pose"][i] and not timing["is_dup"][i]}
    # From a high camera the ball may travel just a few pixels per frame
    # near the apex. Scale the stationary-clutter radius to the ball image.
    i = int(np.flatnonzero(cal["valid_pose"])[0])
    depth = (plane_map(cal,i) @ [0.,solver.pitch_length_m,1.])[2]
    diameter = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
    radius = float(np.clip(diameter*15./timing["effective_fps"],2.,7.))
    clean = _reject_stump_relative_static(valid,cal,timing,solver.pitch_length_m,static_rad=radius)
    chains = _extract_candidate_chains(clean,timing,max_gap_sec=.14,min_chain_len=7)
    times = timing["t_true"]
    if solver.trim_tail:
        chains = [trim_chain_tail(chain,times) for chain in chains]
    hypotheses = []
    for chain in chains:
        # A longer departure also estimates outgoing curvature. Retain the
        # two-point seed for occluded deliveries and early interceptions.
        seeds = [turn for count in (2,4) for turn in
                 turns(chain,cal,timing,solver.pitch_length_m,outgoing=count)]
        for split,hit,rb,error in seeds:
            # A false early split often fits just two outgoing observations.
            # Check the next point independently when the track continues.
            if split+2 < len(chain):
                a,b,c = chain[split:split+3]
                ta,tb,tc = [times[p["frame"]] for p in (a,b,c)]
                if tc-tb < MAX_OBSERVATION_GAP and tb > ta:
                    delta = [c[k]-b[k]-(b[k]-a[k])*(tc-tb)/(tb-ta) for k in ("u","v")]
                    error += min(10.,.15*np.linalg.norm(delta))
            # Remove leading run-up clutter and large time gaps. The previous
            # detector peak may have been a hand or shoe, not a free ball.
            start = 0
            for j in range(1,split-3):
                a,b = chain[j-1:j+1]
                if (times[b["frame"]]-times[a["frame"]] > MAX_OBSERVATION_GAP+1e-6
                        or (a["conf"] < .2 and b["conf"] >= .4)):
                    start = j
            if split-start >= 5:
                hypotheses.append((error-.4*min(12,split-start),chain,start,split,hit,rb))
    ranked = []
    for penalty,chain,start,split,hit,rb in sorted(hypotheses,key=lambda h:h[0])[:5]:
        if any(abs(hit-p["observed_turn"])*timing["effective_fps"] < .04
               and np.linalg.norm(rb-p["bounce_anchor"]) < .04
               and p["full_chain"][0] is chain[start] for _,p in ranked):
            continue
        for j in range(start,min(start+4,split-4)):
            fit = anchored_fit(chain[j:split],hit,rb,cal,timing,solver)
            if fit is None:
                continue
            quality = len(fit["pre_inliers"])-fit["rmse_px"]-penalty
            ranked.append((quality,dict(fit,full_chain=chain[j:])))
            break
    if not ranked:
        raise TrackingUnavailable("No supported elevated-view bounce and incoming trajectory")
    ranked.sort(key=lambda entry: -entry[0])
    best = ranked[0][1]
    best["alternatives"] = [p for _,p in ranked[1:3]]
    return best


def measure_gaps(frames,cal,timing,pre,candidates):
    """Locate a compact moving silhouette between flanking detector positions.

    The interpolated centre only selects a crop. The point sent to the solver
    is measured from a connected component in that exposure.
    """
    from .ball_recovery import temporal_difference
    pts = [p for p in pre["full_chain"] if timing["t_true"][p["frame"]] > pre["t_bounce_abs"]]
    found = []
    for a,b in zip(pts,pts[1:]):
        i = a["frame"]+1
        if b["frame"] != i+1 or timing["is_dup"][i] or not cal["valid_pose"][i]:
            continue
        t0,t,t1 = timing["t_true"][i-1:i+2]
        if not t0 < t < t1 or t1-t0 > MAX_OBSERVATION_GAP or t1-pre["t_bounce_abs"] > .38:
            continue
        xy = np.array([a[k]+(b[k]-a[k])*(t-t0)/(t1-t0) for k in ("u","v")])
        depth = cv2.Rodrigues(cal["rvecs"][i])[0][2] @ pre["r_bounce"] + cal["tvecs"][i].ravel()[2]
        size = 2*BALL_RADIUS_M*cal["K"][0,0]/max(.1,depth)
        if size < 4 or any(np.linalg.norm(xy-[p["u"],p["v"]]) < .6*size for p in candidates.get(i,[])):
            continue
        x,y = np.rint(xy).astype(int)
        r = round(2.5*size)
        if x-r < 0 or y-r < 0 or x+r >= cal["W"] or y+r >= cal["H"]:
            continue
        change = temporal_difference(frames,cal,timing,i,(x-r,y-r,x+r,y+r),signed=True)
        if change is None:
            continue
        mask = np.uint8(change > max(24.,3.*np.median(change)))
        contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        hits = []
        for c in contours:
            if not .15*size**2 <= cv2.contourArea(c) <= 1.6*size**2:
                continue
            short,long = sorted(cv2.minAreaRect(c)[1])
            if short < .35*size or long > 1.8*size or long > 2.*short:
                continue
            m = cv2.moments(c)
            u,v = float(x-r+m["m10"]/m["m00"]),float(y-r+m["m01"]/m["m00"])
            if np.linalg.norm(xy-[u,v]) < .45*size:
                hits.append(dict(frame=i,u=u,v=v,bw=short,bh=long,conf=.065,
                                 sigma=max(2.5,.3*size),source="recovery_bracketed_motion"))
        if len(hits)==1:
            candidates.setdefault(i,[]).extend(hits)
            found.append(i)
    return found

def release_cue(frames, cal, timing, pre, model):
    """Estimate the near-end release zone from a raised wrist and a stable ankle.

    This is a broad depth prior only. A pose never supplies a ball observation.
    Require two exposures with the same bowling arm and a planted foot.
    """
    end = pre["f0"]
    valid = np.flatnonzero(cal["valid_pose"][:end] & ~timing["is_dup"][:end])
    if not len(valid):
        return None
    before = int(valid[-1])
    dt = float(timing["t_true"][end]-timing["t_true"][before])
    if not 0 < dt <= .05:
        return None
    p = pre["pre_inliers"][0]
    origin = np.array([p["u"],p["v"]])
    far = cv2.projectPoints(np.array([[0.,cal["pitch_length_m"],0.]]),
                            cal["rvecs"][end],cal["tvecs"][end],cal["K"],cal["dist"])[0].ravel()
    y0 = max(0,round(min(far[1],origin[1])-.10*cal["H"]))
    rows = []
    for i in (before,end):
        result = model.predict(frames[i][y0:],imgsz=640,conf=.25,verbose=False)[0]
        if result.keypoints is None:
            return None
        choices = []
        R = cv2.Rodrigues(cal["rvecs"][i])[0]
        eye = -R.T @ cal["tvecs"][i].reshape(3)
        for person in result.keypoints.data.cpu().numpy():
            if len(person)<17 or person.shape[1]<3:
                continue
            person = person.astype(float)
            person[:,1] += y0
            if min(person[5,2],person[6,2]) < .55:
                continue
            shoulders = person[5:7,:2].mean(axis=0)
            for ankle in (15,16):
                foot = person[ankle,:2]
                height = foot[1]-shoulders[1]
                if person[ankle,2] < .65 or height < .06*cal["H"]:
                    continue
                ray = R.T @ np.linalg.solve(cal["K"],np.r_[foot,1.])
                if ray[2] >= -.03:
                    continue
                # Approximate ankle height. The uncertainty below accommodates
                # shoe height, reach relative to the planted foot, and timing.
                xyz = eye+ray*((.10-eye[2])/ray[2])
                if not (-.5 < xyz[1] < 3. and abs(xyz[0]-pre["r0"][0]) < .9):
                    continue
                for arm in (9,10):
                    hand = person[arm,:2]
                    if (person[arm,2] > .60 and hand[1] < shoulders[1]-.18*height
                            and np.linalg.norm(hand-origin) < (.42 if i==before else .9)*height):
                        choices.append((ankle,arm,xyz,hand,height))
        rows.append(choices)
    matches = []
    for a in rows[0]:
        for b in rows[1]:
            if a[:2] != b[:2] or b[3][1]-a[3][1] < .10*a[4]:
                continue
            travel = np.linalg.norm(a[2]-b[2])
            if travel < .30:
                matches.append((travel,float((a[2][1]+b[2][1])/2)))
    if not matches:
        return None
    anchor = min(matches)[1]
    return dict(ankle_y_m=anchor,frame=before,interval_s=dt,
                sigma_m=float(np.hypot(1.,dt*18.)))

