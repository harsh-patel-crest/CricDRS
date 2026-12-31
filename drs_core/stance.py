"""A local crease and planted shoe give a noisy depth constraint, never bat order."""
import cv2
import numpy as np

from .creases import OFFSET
from .metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH


def _chalk(frame, line, scale, centre):
    """Measure a narrow light ridge on visible segments away from the player."""
    h,w = frame.shape[:2]
    x,y = line.T
    radius = max(3, min(9, round(.026*scale)))
    gap = max(3, round(.019*scale))
    valid = ((x > 1) & (x < w-2) & (y > radius+gap+1) & (y < h-radius-gap-2)
             & (abs(x-centre) > .22*scale))
    x,y = x[valid],y[valid]
    if len(x) < 24:
        return None
    steps = np.arange(-radius-gap,radius+gap+1)
    xx = np.broadcast_to(x,(len(steps),len(x))).astype(np.float32)
    yy = (y[None,:]+steps[:,None]).astype(np.float32)
    light = cv2.remap(frame,xx,yy,cv2.INTER_LINEAR).min(axis=2).astype(float)
    ridge = light[gap:-gap]-np.maximum(light[:-2*gap],light[2*gap:])
    weights = np.clip(ridge-7.,0.,35.)
    peak = int(weights.sum(axis=1).argmax())
    support = weights[peak] > 4
    if (peak in (0,2*radius) or support.sum() < max(12,.14*len(x))
            or np.ptp(x[support]) < .30*scale):
        return None
    around = weights[peak-1:peak+2,support].sum(axis=1)
    return float(peak-radius+(around[2]-around[0])/around.sum())


def camera_rays(cal, i):
    """Return projection and ray/plane intersection for a valid camera pose."""
    k = np.asarray(cal["K"],float)
    rv,tv = (np.array(cal[key][i],float).reshape(3) for key in ("rvecs","tvecs"))
    dist = np.asarray(cal["dist"],float)
    rot = cv2.Rodrigues(rv)[0]
    eye = -rot.T@tv
    def project(xyz):
        return cv2.projectPoints(np.asarray(xyz,float),rv,tv,k,dist)[0][:,0]
    def intersect(pixels, axis=2, value=0.):
        uv = cv2.undistortPoints(np.asarray(pixels,float).reshape(-1,1,2),k,dist)[:,0]
        rays = np.column_stack((uv,np.ones(len(uv))))@rot
        if np.any(abs(rays[:,axis]) < 1e-5):
            return None
        ratio = (value-eye[axis])/rays[:,axis,None]
        return eye+rays*ratio if np.all(ratio>0.) else None

    return project, intersect


def _geometry(cal, i):
    """Local popping crease and pixel rays intersecting the pitch or a vertical plane."""
    length = cal.get("pitch_length_m",DEFAULT_PITCH_LENGTH)
    project, intersect = camera_rays(cal, i)
    crease_y = length-OFFSET
    line = project([[x,crease_y,0] for x in np.linspace(-1.2,1.2,301)])
    scale = np.linalg.norm(line[-1]-line[0])/2.4
    return length,line,scale,intersect


def _shoe(frame, cal, row):
    """Use the lower boundary of light gear contiguous with the contact-side shin."""
    i = row["frame"]
    h,w = frame.shape[:2]
    u,v = row["projected_pixel"]
    length,line,scale,ground = _geometry(cal,i)
    if scale < 65 or not 0 <= u < w or not 0 <= v < h:
        return None
    knee,ankle = np.asarray(row["shin"])
    if (abs(knee[0]-u) > .29*scale or abs(ankle[0]-u) > .40*scale
            or ankle[1] <= knee[1] or not knee[1]-.16*scale <= v <= ankle[1]+.09*scale):
        return None
    offset = _chalk(frame,line,scale,u)
    if offset is None:
        return None
    j = int(np.argmin(abs(line[:,0]-u)))
    if j==0 or j==len(line)-1:
        return None
    centre = line[j,1]+offset
    x0,x1 = max(0,round(u-.23*scale)),min(w,round(u+.23*scale))
    y0,y1 = max(0,round(centre-.65*scale)),min(h,round(centre+.35*scale))
    if x1-x0 < .24*scale or y1-y0 < .65*scale:
        return None
    crop = frame[y0:y1,x0:x1].astype(float)
    # Require a coherent pad above the sole. Reject isolated paint, a blade,
    # isolated ankles and components extending past the bottom of the search.
    mask = (crop.min(axis=2)>85) & (np.ptp(crop,axis=2)<62)
    r = max(1,round(.01*scale))
    clean = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,
                             np.ones((2*r+1,2*r+1),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(clean)
    options = []
    for n in range(1,count):
        _,top,width,height,area = stats[n]
        if area < .012*scale**2 or height < .24*scale or top+height >= y1-y0:
            continue
        ys,xs = np.where(labels==n)
        at_ball = (abs(ys+y0-v) < .045*scale)
        if at_ball.sum()<.002*scale**2 or np.min(abs(xs[at_ball]+x0-u)) > .066*scale:
            continue
        pad_x = float(np.median(xs[at_ball])+x0)
        if abs(pad_x-u) > .14*scale:
            continue
        bottom = np.full(x1-x0,-1)
        np.maximum.at(bottom,xs,ys)
        # The white upper often ends several pixels above the dark outsole.
        # Follow it to the start of the contact shadow, requiring lighter
        # pitch again below the shadow. Never use the bottom of the shadow.
        reach = max(4,round(.065*scale))
        inside = ((bottom >= max(3*r,bottom.max()-.058*scale)) & (bottom+reach+3*r < y1-y0)
                  & (abs(np.arange(len(bottom))+x0-u)<.16*scale)
                  & (np.bincount(xs,minlength=len(bottom))>.075*scale))
        columns = np.flatnonzero(inside)
        if len(columns)<4:
            continue
        base = bottom[columns]
        grey = crop.mean(axis=2)
        profile = grey[base[:,None]+np.arange(reach+1),columns[:,None]]
        trough = profile.argmin(axis=1)
        dark = profile.min(axis=1)
        floor = grey[base+trough+3*r,columns]
        upper = grey[base[:,None]-np.arange(1,3*r+1),columns[:,None]].max(axis=1)
        keep = (upper-dark > 48) & (floor-dark > 24) & (dark < 86)
        # Last transition into the dark band avoids isolated shoe markings.
        above = (profile>(dark+.3*(floor-dark))[:,None]) & (np.arange(reach+1)<trough[:,None])
        edge = base + np.max(np.where(above,np.arange(reach+1),-1),axis=1) + .5
        columns,edge = columns[keep],edge[keep]
        if len(columns)<max(4,.03*scale):
            continue
        sole = abs(edge-np.median(edge)) <= max(2,.012*scale)
        if sole.sum() < max(4,len(edge)*.55) or np.ptp(columns[sole]) < .02*scale:
            continue
        x = float(np.median(columns[sole])+x0)
        y = float(np.median(edge[sole])+y0)
        if abs(ankle[1]-y) > .26*scale:
            continue
        xyz = ground([[x,y-offset],[x,y-offset+1.]])
        if xyz is None:
            continue
        depth = float(length-xyz[0,1])
        per_px = float(abs(xyz[1,1]-xyz[0,1]))
        if not .04 <= depth <= 3.8 or not .001 < per_px < .11:
            continue
        options.append(dict(frame=i,sole_px=[x,y],pad_x_px=pad_x,pad_y_px=float(v),crease_offset_px=offset,
                            sole_x_m=float(xyz[0,0]),distance_m=depth,metres_per_pixel=per_px))
    return options[0] if len(options)==1 else None


def stance_depth(contact, frames, cal, timing):
    """Require a stable foot on distinct exposures including the contact window."""
    if not contact.get("pad_candidate") or not contact.get("deflection") or cal.get("alignment_only"):
        return None
    if not 0.06 < contact["deflection"]["position_m"][2] < .82:
        return None
    anchor = contact["nearest_frame"]
    samples = []
    for row in contact["window"]:
        i = row["frame"]
        a,b = sorted((anchor,i))
        if ("shin" not in row or timing["is_dup"][i] or not all(cal["valid_pose"][a:b+1])
                or any(a<j<=b for j in cal.get("motion_breaks",()))):
            continue
        observation = _shoe(frames[i],cal,row)
        if observation:
            samples.append(observation)
    if len({timing["t_true"][s["frame"]] for s in samples}) < 2:
        return None
    if not any(r["frame"]==anchor for r in samples):
        return None
    depth = np.array([r["distance_m"] for r in samples])
    resolution = float(np.median([r["metres_per_pixel"] for r in samples]))
    if np.ptp(depth) > max(.16,4*resolution) or np.ptp([r["sole_x_m"] for r in samples]) > .12:
        return None
    foot = float(np.median(depth))
    # The sole only anchors the pad approximately. Allow for the shin angle,
    # shoe length, ball radius, timing and incomplete separation from the bat.
    sigma = float(np.hypot(max(.16,2.5*resolution),np.std(depth)))
    if contact.get("bat_candidate"):
        sigma = float(np.hypot(sigma,.15))
    return dict(samples=samples,foot_from_stumps_m=foot,foot_beyond_crease_m=foot-OFFSET,
                target_from_stumps_m=foot+BALL_RADIUS_M,depth_sigma_m=sigma,
                time_s=contact["deflection"]["time_s"],status="measured")
