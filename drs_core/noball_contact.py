"""Temporal evidence for the front shoe in behind-bowler footage."""
import cv2 as cv
import numpy as np

from .noball_camera import reference_at, virtual_line
from .noball_geometry import rear_shoe
from .stance import camera_rays


def pitch_background(frames, rear, indices, p, foot, fps):
    """Register an earlier view of the pitch to the ankle crop.

    Compare two pre-plant pictures. A previously moving player is not usable
    background. Only warp a small neighbourhood of the observed shoe.
    """
    i = p.index
    ref = reference_at(rear,i)
    if not ref or not ref.get("reliable"):
        return None
    earlier = [j for j in indices if .16*fps <= i-j <= .38*fps
               and (old := reference_at(rear,j)) and old["reliable"]
               and old["segment"] == ref["segment"]]
    if len(earlier) < 2:
        return None
    x,y = p.points[foot,:2]
    h,w = frames[i].shape[:2]
    r = p.size
    x0,x1 = max(0,int(x-.65*r)), min(w,int(x+.65*r))
    y0,y1 = max(0,int(y-.30*r)), min(h,int(y+.6*r))
    if min(x1-x0,y1-y0)<12:
        return None
    corners = np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    _, ground = camera_rays(rear["cal"],i)
    xyz = ground(corners)
    if xyz is None:
        return None
    views = []
    for j in (earlier[0],earlier[-1]):
        project,_ = camera_rays(rear["cal"],j)
        src = project(xyz).astype(np.float32)
        if not np.isfinite(src).all() or np.any(src<0) or np.any(src>=[w,h]):
            return None
        mat = cv.getPerspectiveTransform(src,corners-np.float32([x0,y0]))
        views.append(cv.warpPerspective(frames[j],mat,(x1-x0,y1-y0)))
    a,b = views
    stable = cv.absdiff(a,b).max(axis=2)<32
    if stable.mean()<.5:
        return None
    bg = frames[i].copy()
    bg[y0:y1,x0:x1][stable] = cv.addWeighted(a,.5,b,.5,0)[stable]
    return bg


def heel_point(mask):
    """Median x of the lowest supported band avoids jumps to the toe."""
    bottom = mask[:,1].max()
    return np.array([np.median(mask[mask[:,1]>=bottom-2,0]),bottom])


def sole_ends(mask):
    """Robust lower edge at either end of a resolved shoe silhouette."""
    x,y = mask.T
    lo,hi = np.percentile(x,[30,70])
    return np.array([np.percentile(y[x<=lo],95),np.percentile(y[x>=hi],95)])


def observed_shoe(p, foot, frames, rear, indices, fps, line):
    ankle,other = p.points[foot,:2],p.points[31-foot,:2]
    if min(p.points[15:,2])<.55 or np.linalg.norm(ankle-other)<.15*p.size:
        return None
    mask = rear_shoe(frames[p.index],ankle,other,p.size,line)
    if mask is None:
        bg = pitch_background(frames,rear,indices,p,foot,fps)
        if bg is not None:
            mask = rear_shoe(frames[p.index],ankle,other,p.size,line,background=bg)
    if mask is None:
        return None
    # Screen-fixed watermarks survive camera motion. Compare the selected
    # component at identical screen coordinates before the delivery stride.
    prior = [i for i in indices if .20*fps<=p.index-i<=.45*fps]
    if len(prior)>=2:
        x,y = mask.T
        current = frames[p.index][y,x].astype(np.int16)
        static = [np.mean(np.max(abs(current-frames[i][y,x]),axis=1)<28)
                  for i in (prior[0],prior[-1])]
        if min(static)>.72:
            return None
    return mask


def relative_heel(p, foot, frames, rear, indices, fps):
    ref = reference_at(rear,p.index)
    if not ref or not ref["reliable"]:
        return None
    mask = observed_shoe(p,foot,frames,rear,indices,fps,virtual_line(ref))
    if mask is not None:
        xy = heel_point(mask)-ref["origin"]
        xy[1] -= ref["slope"]*xy[0]
        return xy/ref["scale"]


def contact_evidence(pair, path, foot, frames, rear, indices, fps, masks):
    """Test for a plateau in heel height, compensated for camera motion.

    A quiet ankle is not evidence of a grounded heel. Use the lower boundary
    of the actual shoe at both exposures. Probe adjacent pictures to detect
    continued descent or a lifted foot. Stability alone cannot resolve height.
    """
    first = pair[0]
    ref = reference_at(rear,first.index)
    def relative(p,mask):
        view = reference_at(rear,p.index)
        point = heel_point(mask)-view["origin"]
        point[1] -= point[0]*view["slope"]
        return point*ref["scale"]/view["scale"]

    a,b = [relative(q,m) for q,m in zip(pair,masks)]
    # When the shoe is oblique the lower extremities can move independently
    # as the forefoot rotates down. A rear view can hide the toe entirely.
    ends = []
    for q,mask in zip(pair,masks):
        view = reference_at(rear,q.index)
        xy = mask.astype(float)-view["origin"]
        xy[:,1] -= xy[:,0]*view["slope"]
        ends.append(sole_ends(xy)*ref["scale"]/view["scale"])
    edge_motion = ends[1]-ends[0]
    resolved = all(np.ptp(m[:,0])>.30*first.size for m in masks)
    position = indices.index(first.index)
    by_index = {p.index:p for p in path}
    # Compare motion in the same camera coordinates, per source frame.
    # Held exposures must not make the approaching foot look faster.
    def ankle(q):
        view = reference_at(rear,q.index)
        if (not view or not view["reliable"] or view["segment"]!=ref["segment"]
                or q.points[foot,2]<.6):
            return None
        return (q.points[foot,:2]-view["origin"])*ref["scale"]/view["scale"]

    speeds = None
    if position>=2:
        pre = by_index.get(indices[position-2])
        if pre and first.index-pre.index<=max(3,.10*fps):
            u,v,w = (ankle(q) for q in (pre,*pair))
            if all(point is not None for point in (u,v,w)):
                speeds = [float(np.linalg.norm(v-u)/(first.index-pre.index)),
                          float(np.linalg.norm(w-v)/(pair[1].index-first.index))]
    def probe(n):
        if n<0 or n>=len(indices):
            return None
        q = by_index.get(indices[n])
        if not q or abs(q.index-first.index)>max(3,round(.1*fps)):
            return None
        view = reference_at(rear,q.index)
        if not view or view["segment"]!=ref["segment"]:
            return None
        point = relative_heel(q,foot,frames,rear,indices,fps)
        if point is None:
            return None
        return point*ref["scale"]

    previous,after = probe(position-1),probe(position+2)
    tolerance = max(3.,.038*first.size)
    stable = abs(b[1]-a[1])<=tolerance and abs(b[0]-a[0])<=.15*first.size
    if resolved and np.max(abs(edge_motion))>2*tolerance:
        stable = False
    confirmation = (after is not None and abs(after[1]-a[1])<=tolerance
                    and abs(after[0]-a[0])<=.16*first.size)
    if after is not None and abs(after[0]-b[0])<.15*first.size and after[1]-b[1]>tolerance:
        stable = False
    # Do not call a rolling toe, a moving trailing sole or a shoe already
    # lifting at the first observable picture a stationary plant.
    if previous is not None and abs(previous[0]-a[0])<.15*first.size and previous[1]-a[1]>tolerance:
        stable = False
    linked = previous is not None and abs(previous[0]-a[0])<=.20*first.size
    return dict(stable=bool(stable),heel_motion_px=(b-a).tolist(),
                ankle_speed_px_per_frame=speeds,
                ankle_braking=bool(speeds and speeds[0]>.04*first.size and speeds[1]<.8*speeds[0]),
                sole_end_motion_px=edge_motion.tolist() if resolved else None,
                previous_drop_px=float(a[1]-previous[1]) if linked else None,
                following_frame_support=bool(confirmation),
                heel_height_resolved=False)


def _sole_patches(frame, ref, x, size):
    """Compact bright sole patches near an entering bowler, in pitch coordinates."""
    scale = ref["scale"]
    u,v = ref["origin"]
    x0,x1 = max(0,round(x-.68*size)),min(frame.shape[1],round(x+.68*size))
    y0,y1 = max(0,round(v-.55*size)),min(len(frame),round(v+.65*size))
    if min(x1-x0,y1-y0)<16:
        return []
    crop = frame[y0:y1,x0:x1]
    low = crop.min(axis=2)
    mask = (low>max(150,min(208,np.median(low)+38))) & (np.ptp(crop,axis=2)<70)
    k = max(3,round(.024*size)|1)
    mask = cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_OPEN,np.ones((k,k),np.uint8))
    _,_,stats,_ = cv.connectedComponentsWithStats(mask)
    patches = []
    for a,b,w,h,area in stats[1:]:
        if (min(a,b)<=0 or a+w>=x1-x0 or b+h>=y1-y0 or
                not .06*size<=w<=.34*size or not .045*size<=h<=.21*size
                or area<.46*w*h or w<.65*h or abs(x0+a+w/2-u)<.25*size):
            continue
        dx = x0+a+w/2-u
        dy = y0+b+h-1-v-dx*ref["slope"]
        patches.append((np.array([dx,dy])/scale, float(w/h)))
    return patches


def entering_sole(path, peak, foot, frames, indices, rear, fps):
    """Search backward beyond the first full-body pose for visual support.

    The bowler may enter shoe first. Never fabricate the missing ankle or
    assign a decision to an isolated colour patch. Require descent followed
    by three exposures at rest and a link to the later ankle region.
    """
    p = path[peak]
    ref = reference_at(rear,p.index)
    if not ref or not ref["reliable"] or min(p.points[15:,2])<.55:
        return None
    x = p.points[foot,0]
    if min(x,frames[p.index].shape[1]-x)>.85*p.size:
        return None
    if path[0].index < p.index-.12*fps:
        return None
    ids = [i for i in indices if 0<=p.index-i<=.22*fps]
    points = []
    for i in ids:
        v = reference_at(rear,i)
        if not v or not v["reliable"] or v["segment"]!=ref["segment"]:
            points.append([])
            continue
        points.append(_sole_patches(frames[i],v,x+v["origin"][0]-ref["origin"][0],p.size))
    found = []
    for j in range(2,len(ids)-2):
        if ids[j]>path[0].index or ids[j+2]-ids[j-2]>max(5,.11*fps):
            continue
        for xy,aspect in points[j]:
            if aspect<1. or np.linalg.norm((xy*ref["scale"]+ref["origin"])
                                          -p.points[foot,:2])>.58*p.size:
                continue
            def near(n):
                # Upper panels on the same boot can have the same x as
                # its sole. Bound vertical travel before linking patches.
                limit = .16*abs(n-j) if n<j else .08
                return [(pt-xy)*ref["scale"] for pt,_ in points[n]
                        if abs(pt[0]-xy[0])*ref["scale"]<.16*p.size
                        and abs(pt[1]-xy[1])*ref["scale"]<limit*p.size]
            links = [near(n) for n in (j-2,j-1,j+1,j+2)]
            if any(len(link)!=1 for link in links):
                continue
            (a,),(b,),(c,),(d,) = links
            if (a[1]<b[1]-.035*p.size and b[1]<-.035*p.size
                    and max(abs(c[1]),abs(d[1]))<max(4.,.033*p.size)
                    and max(abs(c[0]),abs(d[0]))<.075*p.size):
                view = reference_at(rear,ids[j])
                centre = xy*view["scale"]+view["origin"]
                centre[1] += xy[0]*view["scale"]*view["slope"]
                found.append(dict(candidate_frame=ids[j], window=[ids[j-2],ids[j+2]],
                                  cue="sole_descent", ankle=centre.tolist(),torso_px=p.size,
                                  wrist_peak_frame=p.index,front_foot="left" if foot==15 else "right",
                                  bowling_arm="right" if foot==15 else "left"))
    return found[0] if len(found)==1 else None


def sole_plant(path, frames, rear, indices, fps, evidence, latest=None):
    """Recover a landing when a crouch or leg crossing defeats hip tracking.

    Require a distinct wrist arc, opposite foot approaching the pitch, trailing
    leg lifting and a stable sole in three consecutive pictures. Never advance
    beyond an existing ambiguous ankle stop to find an easier measurement.
    """
    reach = max(3,round(.18*fps))
    positions = {i:n for n,i in enumerate(indices)}
    arcs = []
    for j in range(3,len(path)-2):
        p = path[j]
        ref = reference_at(rear,p.index)
        if not ref or not ref["reliable"]:
            continue
        for wrist in (9,10):
            foot,back = 25-wrist,6+wrist
            def height(q):
                return (q.points[wrist-4,1]-q.points[wrist,1])/q.size
            rise = height(p)
            if rise < 1. or p.points[wrist,2] < .65:
                continue
            start = max(0,j-reach)
            follow = path[j+1:j+reach+1]
            if not all(any(q.points[wrist,2]>.4 and height(q)<rise-.5 for q in seq)
                       for seq in (path[start:j],follow)):
                continue
            if not any(min(q.points[15:,2])>.65 and
                       q.points[foot,1]-q.points[back,1]>.30*p.size for q in follow):
                continue
            if not any(q.points[back,2]>.65 and
                       q.points[back,1]-q.points[foot,1]>.18*p.size for q in path[start:j]):
                continue
            arcs.append((rise,j,foot))
    if not arcs:
        return None
    rise,j,foot = max(arcs)
    if any(a>=rise-.1 and f!=foot for a,_,f in arcs):
        return None
    ref = reference_at(rear,path[j].index)
    cache = {}
    for t in range(max(2,j-reach),j+1):
        a,b,c = path[t:t+3]
        if latest is not None and a.index >= latest:
            break
        if (positions[c.index]-positions[a.index]!=2 or path[j].index-a.index>reach
                or c.index-a.index>max(3,.1*fps)):
            continue
        group = (a,b,c)
        refs = [reference_at(rear,q.index) for q in group]
        if not all(v and v["reliable"] and v["segment"]==ref["segment"] for v in refs):
            continue
        if min(q.points[foot,2] for q in group)<.75:
            continue
        if abs(a.points[foot,1]-refs[0]["origin"][1])>.80*a.size:
            continue
        # A heel-first plant can have very little ankle movement in the
        # final two pictures. Inspect the approach over a time window.
        approach = path[max(0,t-reach):t]
        if not any(q.points[foot,2]>.65 and
                   np.linalg.norm(q.points[foot,:2]-a.points[foot,:2])>.16*a.size
                   for q in approach):
            continue
        previous = path[t-1]
        if positions[a.index]-positions[previous.index]!=1:
            continue
        for q in (previous,*group):
            if q.index not in cache:
                cache[q.index] = relative_heel(q,foot,frames,rear,indices,fps)
        pts = [cache[q.index] for q in group]
        if any(v is None for v in pts):
            continue
        dx,dy = np.ptp(pts,axis=0)
        if dx>.07 or dy*refs[0]["scale"]>max(2.5,.026*a.size):
            continue
        # A shoe can briefly pause at the top of its swing. Test descent
        # before selecting the event so that pause cannot pre-empt impact.
        before = cache[previous.index]
        if before is None or reference_at(rear,previous.index)["segment"]!=ref["segment"]:
            continue
        du,dv = (pts[0]-before)*refs[0]["scale"]
        if abs(du)>.20*a.size or dv<max(2.,.025*a.size):
            continue
        evidence.update(plant_method="stationary_sole",ambiguous_feet=False,
                        bowling_arm="right" if foot==15 else "left",
                        wrist_peak_frame=path[j].index,
                        foot_trace=[dict(frame=q.index,left=q.points[15].tolist(),
                                         right=q.points[16].tolist())
                                    for q in path[max(0,t-reach):j+reach+1]])
        return (a,b),foot,-1
