"""Estimate possible first contact from crease-referenced, moving gear.

A ground point fixes depth only at the sole or toe. The vertical plane above
it is a nominal model. Its depth uncertainty includes unobservable forward
lean. These are soft constraints, never verification of bat or pad order.
"""
import cv2
import numpy as np

from .creases import OFFSET
from .metrology import BALL_RADIUS_M
from .stance import _geometry, _chalk, stance_depth


def _toe(image, cal, row):
    """Trace a near-vertical wooden blade to a supported lower edge near the chalk."""
    if not row.get("blade_width_px"):
        return None
    a,b = np.asarray(row["blade"],float)
    dx,dy = b-a
    if dy <= 0 or abs(dx) > .4*dy:
        return None
    length,line,scale,ray = _geometry(cal,row["frame"])
    if scale < 65 or not .025*scale <= row["blade_width_px"] <= .14*scale:
        return None
    shift = _chalk(image,line,scale,b[0])
    if shift is None:
        return None
    j = np.argmin(abs(line[:,0]-b[0]))
    if j in (0,len(line)-1):
        return None
    centre = line[j,1]+shift
    # Search for the end of the blade, never snap it to the painted line.
    ys = np.arange(round(centre-.32*scale),round(centre+.25*scale))
    xs = b[0]+(ys-b[1])*dx/dy
    width = max(2,round(.32*row["blade_width_px"]))
    xx = xs[:,None]+np.arange(-width,width+1)
    if (xx.min()<0 or xx.max()>=image.shape[1]-1 or ys[0]<0 or ys[-1]>=image.shape[0]-1):
        return None
    strip = cv2.remap(image,xx.astype("f"),np.broadcast_to(ys[:,None],xx.shape).astype("f"),
                      cv2.INTER_LINEAR).astype(float)
    blue,green,red = np.median(strip,axis=1).T
    wood = (red>145) & (red-green>18) & (green-blue>15)
    light = strip.mean(axis=2)
    k = max(2,round(.023*scale))
    # Require a coherent edge across the blade and darker ground beneath.
    contrast = light[:-2*k]-light[2*k:]
    score = np.percentile(contrast,25,axis=1)
    candidates = []
    for m in np.flatnonzero(score > 33)+k:
        if (m < 8*k or m+3*k >= len(ys) or ys[m] < b[1]-.02*scale
                or not .23*scale < ys[m]-a[1] < .86*scale
                or wood[m-8*k:m-k].mean()<.85
                or light[m-4*k:m-k].mean()-light[m+k:m+3*k].mean()<28):
            continue
        candidates.append(m)
    if not candidates or np.ptp(candidates)>2*k:
        return None
    m = int(round(np.median(candidates)))
    x,y = float(xs[m]),float(ys[m])
    ground = ray([[x,y-shift],[x,y-shift+1.]])
    if ground is None:
        return None
    depth = float(length-ground[0,1])
    resolution = float(abs(ground[1,1]-ground[0,1]))
    if not .04 <= depth <= 3.8 or not .001 < resolution < .11:
        return None
    return dict(frame=row["frame"],toe_px=[x,y],distance_m=depth,
                toe_x_m=float(ground[0,0]),metres_per_pixel=resolution,
                crease_offset_px=shift,upper_px=a.tolist())


def _gear(kind, samples, depth, sigma, cal, timing):
    """Lift observed image tilt into a plane through the stable ground depth."""
    segments = []
    for sample in samples:
        i = sample["frame"]
        length,_,_,ray = _geometry(cal,i)
        if kind == "bat":
            base,upper = sample["toe_px"],sample["upper_px"]
        else:
            base = sample["sole_px"]
            upper = [sample["pad_x_px"],sample["pad_y_px"]]
        pixels = np.array([base,upper])-[0,sample["crease_offset_px"]]
        segment = ray(pixels,1,length-depth)
        if segment is None or not .06 < segment[1,2] < .95:
            return None
        segment[0,2] = 0.
        if kind == "pad":
            # Follow the observed inclination only as far as a plausible pad top.
            slope = (segment[1,0]-segment[0,0])/segment[1,2]
            if abs(slope) > 1.0:
                return None
            segment[1] = segment[0]+np.array([slope,0,1])*min(.70,segment[1,2]+.14)
        segments.append(dict(frame=i,time_s=float(timing["t_true"][i]),axis_m=segment.tolist()))
    return dict(kind=kind,ground_from_stumps_m=depth,ground_beyond_crease_m=depth-OFFSET,
                depth_sigma_m=sigma,segments=segments)


def _objects(contact,frames,cal,timing,stance,diagnostics=None):
    if cal.get("alignment_only"):
        return []
    objects = []
    anchor = contact["nearest_frame"]
    rows = contact["window"]
    toes = []
    other = [[],[]]
    for row in rows:
        i = row["frame"]
        a,b = sorted((i,anchor))
        if (timing["is_dup"][i] or not all(cal["valid_pose"][a:b+1])
                or any(a<j<=b for j in cal.get("motion_breaks",()))):
            continue
        toe = _toe(frames[i],cal,row)
        if toe:
            toes.append(toe)
        for side,shin in enumerate(row.get("shins",[])):
            if shin == row["shin"] and stance:
                continue
            # Independent search around the other leg, even off the ball line.
            knee,ankle = np.array(shin)
            probe = .65*knee+.35*ankle
            if len(row["shins"])==2:
                other[side].append(dict(row,shin=shin,projected_pixel=probe.tolist()))
    pads = [stance] if stance else []
    # Associate the same pose side across exposures. Never count one sole twice.
    for leg in other:
        if not leg:
            continue
        foot = stance_depth(dict(contact,window=leg,pad_candidate=True),frames,cal,timing)
        if foot and all(abs(np.median([p["sole_x_m"] for p in foot["samples"]])-
                            np.median([p["sole_x_m"] for p in prev["samples"]]))>.09 for prev in pads):
            pads.append(foot)
    for foot in sorted(pads,key=lambda f:-f["foot_from_stumps_m"]):
        pad = _gear("pad",foot["samples"],foot["foot_from_stumps_m"],foot["depth_sigma_m"],cal,timing)
        if pad:
            pad["samples"] = foot["samples"]
            objects.append(pad)
    if len(objects)==2 and objects[0]["ground_from_stumps_m"]-objects[1]["ground_from_stumps_m"] > .2:
        objects[0]["foot"],objects[1]["foot"] = "front","back"
    if diagnostics is not None and toes:
        diagnostics["toe_ground_hypotheses"] = toes
        diagnostics["toe_status"] = "insufficient_exposures"
    if (len({timing["t_true"][r["frame"]] for r in toes})>=2
            and any(r["frame"]==anchor for r in toes)):
        depths = [r["distance_m"] for r in toes]
        resolution = np.median([r["metres_per_pixel"] for r in toes])
        if diagnostics is not None:
            diagnostics["toe_status"] = "unstable"
        if np.ptp(depths) <= max(.18,4*resolution) and np.ptp([r["toe_x_m"] for r in toes])<.14:
            sigma = float(np.hypot(max(.22,3*resolution),np.std(depths)))
            blade = _gear("bat",toes,float(np.median(depths)),sigma,cal,timing)
            if blade:
                if diagnostics is not None:
                    diagnostics["toe_status"] = "stable"
                blade["samples"] = toes
                objects.append(blade)
    return objects


def _sweep(gear, times, ball, fps, length):
    """Intersect the moving ball centre with a ball-expanded gear capsule.

    X/Z describe the silhouette. Y is the direction along the pitch.
    A second, expanded sweep brackets uncertain depth, lean and pixel error.
    """
    segments = gear["segments"]
    ts = np.array([s["time_s"] for s in segments])
    axes = np.array([s["axis_m"] for s in segments])
    samples = np.stack([np.interp(times,ts,p) for p in axes.reshape(len(ts),6).T],axis=1)
    a,b = samples[:,:3],samples[:,3:]
    v = b-a
    u = np.clip(np.sum((ball-a)*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1e-8),0.,1.)
    delta = ball-a-u[:,None]*v
    radial = np.hypot(delta[:,0],delta[:,2])
    depth = abs(delta[:,1])
    half_width,thickness = (.054,.025) if gear["kind"]=="bat" else (.085,.05)
    width = BALL_RADIUS_M+half_width
    reach = BALL_RADIUS_M+thickness
    valid = ((times>=ts[0]-.5/fps) & (times<=ts[-1]+.5/fps)
             & (ball[:,1]<length) & (ball[:,2]>=BALL_RADIUS_M))
    possible = valid & ((radial/(width+.035))**2 +
                        (np.maximum(0.,depth-gear["depth_sigma_m"])/reach)**2 <= 1.)
    hit = valid & ((radial/width)**2 + (depth/reach)**2 <= 1.)
    result = {}
    if possible.any():
        lo,hi = np.flatnonzero(possible)[[0,-1]]
        result["possible_s"] = [float(times[lo]),float(times[hi])]
    if hit.any():
        k = np.flatnonzero(hit)[0]
        # A sweep already inside at the boundary cannot locate first contact.
        if k and valid[k-1]:
            result.update(entry_s=float(times[k]),entry_m=ball[k].tolist(),
                          target_from_stumps_m=float(length-ball[k,1]))
    return result


def _rank(objects):
    hits = [o for o in objects if "entry_s" in o]
    if not hits:
        return None,"unresolved"
    first = min(hits,key=lambda o:o["entry_s"])
    for other in objects:
        if (other["kind"]!=first["kind"] and "possible_s" in other
                and other["possible_s"][0]<=first["possible_s"][1]):
            return first,"ambiguous"
    return first,first["kind"]+"_candidate"


def intercept(flight,contact,frames,cal,timing,solver,stance):
    from .contact import position

    diagnostics = {}
    objects = _objects(contact,frames,cal,timing,stance,diagnostics)
    if not objects:
        return dict(objects=[],order="unresolved",status="no_ground_reference",**diagnostics)
    kink = contact["deflection"]
    fps = timing["effective_fps"]
    when = kink["time_s"]
    start = max(flight["t_bounce_abs"]+.005,when-1./fps)
    times = np.linspace(start,when+1./fps,241)
    ball = position(flight,times,solver)
    for gear in objects:
        gear.update(_sweep(gear,times,ball,fps,solver.pitch_length_m))
    first,order = _rank(objects)
    missing = [kind for kind in ("bat","pad") if contact.get(kind+"_candidate")
               and not any(o["kind"]==kind for o in objects)]
    if missing:
        order = "unresolved"
    result = dict(objects=objects,order=order,unanchored_candidates=missing,
                  reference_time_s=when,**diagnostics)
    if first:
        result.update(earliest_kind=first["kind"],entry_s=first["entry_s"])
        plausible = [o for o in objects if "entry_s" in o
                     and o["possible_s"][0]<=first["possible_s"][1]]
        # Never average two separate surfaces into a fictional contact.
        # Widen the earliest prior to cover the other possible surface.
        target = first["target_from_stumps_m"]
        sigma = max(o["depth_sigma_m"]+abs(o["target_from_stumps_m"]-target) for o in plausible)
        result.update(target_from_stumps_m=target,depth_sigma_m=sigma)
    return result


def refit_full(track,cal,timing,solver,constraint):
    """Reuse the original weighted observations and priors. Reject a change of support."""
    from .metrology import TrackingUnavailable

    if track.get("impact_source")=="reviewed_frame" or solver.contact_frame is not None:
        return None
    points = track["inliers"]
    if any(p["t_true"]>constraint["time_s"] or "sigma" not in p or "conf" not in p for p in points):
        return None
    observed = {p["frame"]:[p] for p in points}
    seed = dict(track)
    for name in ("r0","v0","r_bounce","v_at_bounce"):
        seed[name] = np.array(track[name])
    try:
        candidate = solver.fit_joint_drs(seed,observed,cal,timing,
            observed_bounce_time=track.get("observed_bounce_time"),
            recovery_velocity=np.array(track["v1"]),contact_constraint=constraint)
    except TrackingUnavailable:
        return None
    def support(rows):
        return [(p["frame"],p["phase"],p["err_px"]<=7.) for p in rows]
    if (candidate["impact_frame"]!=track["impact_frame"]
            or support(candidate["inliers"])!=support(points)
            or candidate["rmse_px"]>track["rmse_px"]+.25
            or np.linalg.norm(np.subtract(candidate["r_bounce"],track["r_bounce"]))>.12):
        return None
    candidate["impact_source"] = track["impact_source"]
    return candidate
