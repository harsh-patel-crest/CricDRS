"""Near-end popping crease and bounded ground measurements for the umpire view."""
import cv2 as cv
import numpy as np

from .creases import OFFSET
from .landmarks import quality_report
from .metrology import StumpMetrology, TrackingUnavailable
from .stance import camera_rays


HEEL_HEIGHT_M = .16


def rear_reference(frames, model, pitch_length, fps=30.):
    """Screen for the bowler's wicket before running the shared two-end solve."""
    if not model.is_file():
        return None
    meter = StumpMetrology(str(model), pitch_length)
    cache = {}
    for i in np.linspace(0, len(frames)-1, 5, dtype=int).tolist():
        points, scores = meter.detect_keypoints(frames[i])
        cache[meter.model_path, i] = points, scores
        if (scores[6:] > .35).sum() >= 3 and (scores[:6] > .25).sum() >= 2:
            break
    else:
        return None
    try:
        cal = meter.calibrate_video(frames, fit_k1=False, fps=fps, _cache=cache)
    except TrackingUnavailable:
        return None
    return camera_track(cal, fps)


def camera_track(cal, fps):
    """Project the back edge in each supported picture, including camera motion."""
    report = quality_report(cal)
    w, h = cal["W"], cal["H"]
    fits = {}
    for i, pose in cal["keyframes"].items():
        u = pose.get("uncertainty")
        if u and u["focal_relative_sigma"] <= .15:
            err = max(pose["rmse_px"], u["wicket_sigma_px"])
            if err <= max(3., .004*max(w, h)):
                fits[i] = float(err)
    by_frame = {}
    segment = np.zeros(len(cal["valid_pose"]),dtype=int)
    segment[cal.get("motion_breaks",[])] = 1
    segment = np.cumsum(segment)
    for i in np.flatnonzero(cal["valid_pose"]).tolist():
        project, _ = camera_rays(cal, i)
        pts = project([[x, OFFSET, z] for z in (0., HEEL_HEIGHT_M)
                       for x in (-1., 0., 1.)] + [[0., 0., 0.]])
        if not np.isfinite(pts).all():
            continue
        dx, dy = pts[2]-pts[0]
        gap = float(pts[-1, 1]-pts[1, 1])
        if (dx < .15*w or abs(dy) > .24*dx or not .32*h < pts[1, 1] < h
                or gap < 12 or np.min(pts[:3, 1]-pts[3:6, 1]) <= 0):
            continue
        # Do not transfer confidence over a camera break or a long occlusion.
        nearby = sorted((abs(i-j), e) for j,e in fits.items()
                        if segment[i] == segment[j] and abs(i-j) <= max(10, round(.4*fps))
                        and np.all(cal["valid_pose"][min(i,j):max(i,j)+1]))
        error = max((e for _,e in nearby[:2]), default=None)
        reliable = (report["grade"] != "alignment_only" and len(nearby) >= 2
                    and error <= .075*gap)
        by_frame[i] = dict(origin=pts[1].tolist(), slope=float(dy/dx), scale=float(dx/2),
                           wicket=pts[-1].tolist(), lift=float(np.max(pts[:3,1]-pts[3:6,1])),
                           reliable=bool(reliable), error_px=error, gap_px=gap,
                           segment=int(segment[i]))
    if not by_frame:
        return None
    summary = dict(grade=report["grade"], coverage=report["coverage"],
                   pitch_length_m=float(cal["pitch_length_m"]), crease_offset_m=OFFSET,
                   reliable_frames=sum(v["reliable"] for v in by_frame.values()))
    return dict(cal=cal, by_frame=by_frame, summary=summary)


def reference_at(rear, index):
    return rear["by_frame"].get(index) if "by_frame" in rear else rear


def virtual_line(ref):
    x,y = ref["origin"]
    return dict(base=x, centre=y, slope=ref["slope"], width=0., source="projected")


def edge_at(line, x):
    return line["centre"] + line["slope"]*(x-line["base"]) + line["width"]/2


def resolve_line(ref, stripe, x):
    """Compare the back edge, not the middle of the painted band."""
    if not ref.get("reliable"):
        return None
    line = virtual_line(ref)
    if stripe is None:
        return line
    delta = edge_at(stripe, x)-edge_at(line, x)
    tolerance = max(3., 2.5*ref["error_px"], .06*ref["gap_px"])
    if abs(delta) > tolerance or abs(stripe["slope"]-line["slope"]) > .05:
        return None
    return dict(stripe, source="paint_confirmed", residual_px=float(delta))


def _paint_profile(frame, ref):
    """Find a narrow white ridge spanning both sides of the wicket.

    Measure a contiguous half-height band per column. Summing bright pixels
    across a wide search strip can include unrelated chalk, grass and shoes.
    """
    gap = ref["gap_px"]
    if gap < 36:
        return None
    x,y = ref["origin"]
    scale = ref["scale"]
    cols = np.arange(max(0,int(x-1.45*scale)),min(frame.shape[1],int(x+1.45*scale)),2)
    radius = round(.19*gap)
    step = max(4,round(.075*gap))
    centre = np.rint(y+(cols-x)*ref["slope"]).astype(int)
    extent = radius+step
    if len(cols)<40 or centre.min()<extent or centre.max()+extent>=len(frame):
        return None
    patch = frame[centre+np.arange(-extent,extent+1)[:,None],cols]
    white = patch.min(axis=2).astype(np.float32)
    signal = white[step:-step]-np.maximum(white[:-2*step],white[2*step:])
    j = np.arange(len(cols))
    peak = signal.argmax(axis=0)
    strength = signal[peak,j]
    mid = peak+step
    high = white[mid,j]
    threshold = high-.5*strength
    offsets = np.arange(1,step+1)[:,None]
    up = (white[mid-offsets,j]<threshold).argmax(axis=0)
    down = (white[mid+offsets,j]<threshold).argmax(axis=0)
    width = up+down+1
    valid = ((strength>=32) & (high>=135) & (width>=2) & (width<=.08*gap)
             & (np.ptp(patch[mid,j],axis=1)<82))
    if valid.sum()<max(30,.38*len(cols)):
        return None
    u = cols[valid]-x
    v = (centre+peak-radius+.5*(down-up))[valid]
    vx,vy,cx,cy = cv.fitLine(np.float32(np.column_stack((u,v))),
                             cv.DIST_HUBER,0,.01,.01).ravel()
    if abs(vx)<.95:
        return None
    m = float(vy/vx)
    c = float(cy-m*cx)
    support = abs(v-c-m*u)<=max(1.5,.017*gap)
    if (abs(m-ref["slope"])>.04 or support.sum()<.35*len(cols)
            or min((u[support]<-.30*scale).sum(),(u[support]>.30*scale).sum())<.1*len(cols)):
        return None
    # A mat seam or second marking can be as bright as the crease. Do not
    # use a majority vote between two plausible parallel ridges.
    rows = centre+np.arange(-radius,radius+1)[:,None]
    other = (signal>=np.maximum(32,.8*strength)) & (white[step:-step]>=135)
    other &= abs(rows-c-m*(cols-x))>max(4.,.08*gap)
    if other.any(axis=0).sum()>.30*len(cols):
        return None
    return dict(centre=c,base=x,slope=m,width=float(np.median(width[valid][support])))


def corroborated_paint(frames, indices, rear, pair, foot_x, fps):
    """Correct a modest projection bias only with three consistent views."""
    pos = indices.index(pair[0])
    if pos+1>=len(indices) or indices[pos+1]!=pair[1]:
        return {}
    anchor = reference_at(rear,pair[0])
    if not anchor or not anchor.get("reliable"):
        return {}
    offset = (foot_x-anchor["origin"][0])/anchor["scale"]
    samples = {}
    for i in indices[max(0,pos-1):pos+3]:
        ref = reference_at(rear,i)
        if (not ref or not ref["reliable"] or ref["segment"]!=anchor["segment"]
                or abs(i-pair[0])>max(2,.1*fps)):
            continue
        stripe = _paint_profile(frames[i],ref)
        if not stripe:
            continue
        x = ref["origin"][0]+offset*ref["scale"]
        delta = float(edge_at(stripe,x)-edge_at(virtual_line(ref),x))
        if abs(delta)>.12*ref["gap_px"]:
            return {}
        samples[i] = dict(stripe,residual_px=delta)
    if len(samples)<3 or any(i not in samples for i in pair):
        return {}
    if (np.ptp([v["residual_px"] for v in samples.values()])>max(3.,.035*anchor["gap_px"])
            or np.ptp([v["slope"] for v in samples.values()])>.019):
        return {}
    def agrees(i,line):
        ref = reference_at(rear,i)
        return resolve_line(ref,line,ref["origin"][0]+offset*ref["scale"])
    source = "paint_confirmed" if all(agrees(i,line) for i,line in samples.items()) else "paint_tracked"
    return {i:dict(line,source=source,support_frames=len(samples)) for i,line in samples.items()}


def ground_margin(cal, index, ref, obs):
    """Signed cm behind the crease. A high heel is closer than its ground ray.

    Bracket the same observed point from ground to raised, allowing for
    localisation error and an incompletely segmented rear edge. Include both
    the surveyed offset and any corroborated painted edge in the bounds.
    """
    if not ref["reliable"] or not cal["valid_pose"][index]:
        return None
    _, intersect = camera_rays(cal, index)
    x,y = obs["shoe_point"]
    edge = edge_at(obs["line"], x)
    spread = obs["margin_px"]-obs["range_px"][0] + 2*ref["error_px"]
    # The pixel-only allowance includes lift. Model that separately in 3D.
    hidden = obs["mask_allowance_px"]
    ground = intersect([[x,edge], [x,y], [x,y-spread], [x,y+spread+hidden]])
    high = intersect([[x,y+spread+hidden]], value=HEEL_HEIGHT_M)
    if ground is None or high is None:
        return None
    depths = np.r_[ground[:,1], high[:,1]]
    if (not np.isfinite(depths).all() or np.max(abs(depths-OFFSET)) > 2.
            or not depths[2] > depths[1] > depths[3] > depths[4]):
        return None
    lo = 100*(min(OFFSET, depths[0])-depths[2])
    hi = 100*(max(OFFSET, depths[0])-depths[4])
    return dict(ground_point_m=ground[1,:2].tolist(), max_heel_height_m=HEEL_HEIGHT_M,
                margin_range_cm=[float(lo),float(hi)])
