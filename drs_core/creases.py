"""Find paired return creases and their intersections with both transverse lines.

This is for a behind-the-bowler camera with moderate roll. All coordinates remain
in the original frame. No player, ball, or assumed image centre is a landmark.
"""
from itertools import combinations, product

import cv2
import numpy as np
from scipy.optimize import least_squares

from .metrology import DEFAULT_PITCH_LENGTH, icc_stump_world_points, transport

# MCC Law 7. Distances in metres (4 ft 4 in and 4 ft).
HALF_WIDTH = 1.3208
OFFSET = 1.2192


def world_corners(length, far):
    y = length if far else 0.
    front = y - OFFSET if far else y + OFFSET
    return np.array([(x, v, 0.) for v in (front, y) for x in (-HALF_WIDTH, HALF_WIDTH)])


def _returns(frame):
    """Locate long, narrow white ridges, including worn paint on pale soil."""
    h,w = frame.shape[:2]
    size = max(9, int(round(min(h,w)*.026)) | 1)
    blue = frame[:,:,0]
    ridge = cv2.morphologyEx(blue, cv2.MORPH_TOPHAT, np.ones((1,size), np.uint8))
    mask = np.uint8((ridge >= 30) & (blue > 105))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((max(3,size//3),1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    lines = []
    for j,(x,y,b,height,area) in enumerate(stats[1:],1):
        # The bounding box includes the sideways travel of an inclined line.
        # Test paint thickness across the fitted line instead of box aspect.
        if height < max(18,.018*h) or height > .31*h or b > 1.4*height:
            continue
        yy,xx = np.nonzero(labels[y:y+height,x:x+b] == j)
        centres = np.bincount(yy,weights=xx+x)/np.maximum(1,np.bincount(yy))
        rows = np.nonzero(np.bincount(yy))[0]
        slope,intercept = np.polyfit(rows+y,centres[rows],1)
        errors = centres[rows] - slope*(rows+y) - intercept
        thickness = area / (height * np.hypot(1., slope))
        if (abs(slope) > 1. or thickness > size*.55 or thickness > .34*height
                or np.sqrt(np.mean(errors**2)) > max(1.5, .018*height)):
            continue
        lines.append((float(slope),float(intercept),int(y),int(y+height-1)))
    return lines


def _cross(ridge, a, b, y0, y1, tilt=0.):
    """Vote on a transverse ridge using both halves, avoiding the central player."""
    h,w = ridge.shape
    ys = np.arange(max(3,int(y0)),min(h-3,int(y1)+1))
    if not len(ys):
        return None
    mid = np.mean(ys)
    x0,x1 = (s*mid+c for s,c,_,_ in (a,b))
    xs = np.linspace(x0,x1,161)
    cols = np.clip(np.rint(xs).astype(int),0,w-1)
    # Small camera roll is allowed. Sample both sides of the centre independently.
    slopes = tilt + np.linspace(-.035,.035,15)
    rows = np.rint(ys[:,None,None]+slopes[None,:,None]*(xs-(x0+x1)/2)).astype(int)
    values = ridge[np.clip(rows,0,h-1),cols]
    score = np.minimum(values[:,:,5:65].mean(2),values[:,:,96:156].mean(2))
    k,j = np.unravel_index(score.argmax(),score.shape)
    if score[k,j] < 4. or score[k,j] < np.median(score)+1.5:
        return None
    m = slopes[j]
    corners = []
    for s,c,_,_ in (a,b):
        y = (ys[k]+m*(c-(x0+x1)/2))/(1-m*s)
        corners.append([s*y+c,y])
    return np.array(corners), float(score[k,j]), m


def _candidates(frame, thin=False):
    """Keep competing orientations until both ends can be assessed together."""
    h,w = frame.shape[:2]
    lines = _returns(frame)
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = max(2,round(h*.002)) if thin else max(3,round(h*.003))
    ridge = np.clip(gray-.5*(np.roll(gray,d,0)+np.roll(gray,-d,0)),0,22)
    found = {}
    for a,b in combinations(lines,2):
        if a[1]+a[0]*a[2] > b[1]+b[0]*b[2]:
            a,b = b,a
        top,bot = (a[2]+b[2])/2, (a[3]+b[3])/2
        n = bot-top
        if abs((a[3]-a[2])-(b[3]-b[2])) > .44*n+6:
            continue
        mid = (top+bot)/2
        left,right = (s*(y+z)/2+c for s,c,y,z in (a,b))
        span = right-left
        if not (.12*w < span < .99*w and .055 < n/span < 1.18
                and left < .58*w and right > .42*w and a[0] < b[0]+.025):
            continue
        # Estimate roll from the two actual midpoints, allowing opposite
        # return lines to start at different image heights.
        tilt = ((b[2]+b[3])-(a[2]+a[3]))/(2*span)
        if abs(tilt) > .25:
            continue
        if abs(tilt) < .025:
            tilt = 0.
        bowling = _cross(ridge,a,b,top+.30*n,top+.68*n,tilt)
        if bowling is None:
            continue
        for far in (True,False):
            edge = bot if far else top
            front = _cross(ridge,a,b,edge-.12*n-2,edge+.12*n+2,tilt)
            if front is None or abs(front[2]-bowling[2]) > .018:
                continue
            if not .32 < abs(front[0][:,1].mean()-bowling[0][:,1].mean())/n < .67:
                continue
            corners = np.vstack([front[0],bowling[0]])
            found.setdefault(far,[]).append((front[1]+bowling[1],corners))
    return found


def _perspective(far, near, height, length):
    """Check ordering and perspective along both return lines before solving PnP."""
    gap = near[2:,1].mean() - far[2:,1].mean()
    if gap < .13*height or far[:2,1].max() >= near[:2,1].min() or length <= 2*OFFSET:
        return False
    widths = [np.linalg.norm(p[3]-p[2]) for p in (far, near)]
    ratio = widths[0]/max(widths[1], 1.)
    if not 0 < ratio < 1:
        return False
    # Apparent width is inversely proportional to depth. Interpolate the
    # popping-crease positions in homogeneous coordinates, one side at a time.
    t = OFFSET/length
    for corners, fraction in ((far,t), (near,1-t)):
        alpha = fraction*ratio/(1-fraction+fraction*ratio)
        expected = far[2:] + alpha*(near[2:]-far[2:])
        separation = np.linalg.norm(expected-corners[2:],axis=1)
        if np.any(np.linalg.norm(corners[:2]-expected,axis=1) > 5.+.16*separation):
            return False
    return True


def _rank_pairs(found, shape, length):
    """Return only spatially distinct, physically valid two-end observations."""
    world = np.vstack([world_corners(length,k) for k in (True,False)])
    pairs = []
    # Limit nonlinear fits in cluttered pictures.
    def strongest(end):
        return sorted(found.get(end,()), key=lambda v:v[0], reverse=True)[:4]

    for (sa,a),(sb,b) in product(strongest(True),strongest(False)):
        if not _perspective(a,b,shape[0],length):
            continue
        pixels = np.vstack((a,b))
        sol = _fit(world,pixels,shape,length)
        if sol is not None:
            quality = (sa+sb)/(1+sol["rmse_px"]/max(2.,.0025*max(shape[:2])))
            pairs.append((quality,{True:a,False:b}))
    return sorted(pairs,key=lambda p:p[0],reverse=True)


def _single_end(found):
    # Preserve mixed stump/crease calibration. An ambiguous rectangle must
    # never double as both wickets when a joint solve failed.
    result = {}
    for far, options in found.items():
        options = sorted(options,key=lambda opt:-opt[0])
        if len(options)==1 or options[0][0] > 1.25*options[1][0]:
            result[far] = options[0][1]
    return result if len(result) == 1 else {}


def _winner(pairs):
    if pairs and (len(pairs)==1 or pairs[0][0] > 1.25*pairs[1][0]):
        return pairs[0][1]
    return {}


def _observations(frame,length):
    """Try native paint widths first, then a normalized scale for thin or thick lines."""
    found = _candidates(frame)
    pairs = _rank_pairs(found,frame.shape,length)
    h,w = frame.shape[:2]
    # Worn lines can be only one or two pixels wide. Try two transverse
    # filter widths, keeping the same paint contrast, angle and pose gates.
    for target,thin in ((960,False),(1280,True)):
        scale = min(2.,target/max(h,w))
        if pairs or (abs(scale-1)<.1 and not thin):
            continue
        scaled = cv2.resize(frame,None,fx=scale,fy=scale,
                            interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
        # Map pixel centres back before applying the original camera gates.
        ratio = np.array([w/scaled.shape[1],h/scaled.shape[0]])
        other = {k:[(score,(p+.5)*ratio-.5) for score,p in opts]
                 for k,opts in _candidates(scaled,thin).items()}
        pairs = _rank_pairs(other,frame.shape,length)
        if pairs or not found:
            found = other
    return found,pairs


def detect_ends(frame, length=DEFAULT_PITCH_LENGTH):
    found,pairs = _observations(frame,length)
    return _winner(pairs) if pairs else _single_end(found)


def consistent_ends(frames, indices, length, motion, step):
    """Vote for actual detected corners, never substitute a neighbour's pixels."""
    results, choices = {}, {}
    for i in indices:
        found,pairs = _observations(frames[i],length)
        if pairs:
            choices[i] = pairs
        results[i] = _winner(pairs) if pairs else _single_end(found)

    def points(pair):
        return np.vstack((pair[True],pair[False]))

    # Do not let one recovered observation confirm another. Require two
    # independently unambiguous neighbours and account for camera movement.
    anchors = {i:points(results[i]) for i in choices if results[i]}
    tolerance = max(4., .006*max(frames[0].shape[:2]))
    for i,pairs in choices.items():
        votes = np.zeros(len(pairs),dtype=int)
        total = 0
        for j,xy in anchors.items():
            if i == j or abs(i-j) > 3*step:
                continue
            predicted = transport(xy,motion,j,i)
            if predicted is None:
                continue
            total += 1
            for k,(_,pair) in enumerate(pairs):
                error = np.linalg.norm(predicted-points(pair),axis=1)
                votes[k] += error.max() <= tolerance
        if total >= 2:
            majority = np.flatnonzero(votes > total/2)
            results[i] = pairs[majority[0]][1] if len(majority)==1 else {}
    return results


def _options(far, corners, pts, conf, world, length, prefer):
    options = []
    ids = np.arange(6) + (0 if far else 6)
    ids = ids[conf[ids] >= .40]
    if len(ids) >= 4 and len(set(ids%2)) == 2:
        options.append(("stumps",world[ids],pts[ids]))
    if far in corners:
        options.append(("creases",world_corners(length,far),corners[far]))
    return options[::-1] if prefer else options


def _fit(obj, image, shape, length, locked_f=None, weights=None, directions=()):
    """Perspective pose with square pixels, centred principal point and no distortion."""
    h,w = shape[:2]
    span = max(h,w)
    if not np.isfinite(image).all() or np.any(image < 0) or np.any(image >= [w,h]):
        return None
    if np.ptp(image[:,1]) < .13*h:
        return None
    lo,hi = .4*span, 24.*span
    centre = np.array([w/2.,h/2.])

    def matrix(f):
        return np.array([[f,0.,centre[0]],[0.,f,centre[1]],[0.,0.,1.]])

    def residual(params):
        f = locked_f if locked_f is not None else np.exp(params[6])
        xy = cv2.projectPoints(obj,params[:3],params[3:6],matrix(f),None)[0][:,0]
        return (xy-image).ravel()

    def objective(params):
        residuals = residual(params)
        if weights is None:
            return residuals
        weighted = residuals * np.repeat(np.sqrt(np.clip(weights, .15, 1.)), 2)
        if not directions:
            return weighted
        # A visible return segment constrains its orientation even if its
        # second intersection is hidden. Only penalize normal displacement.
        f = locked_f if locked_f is not None else np.exp(params[6])
        pixels = cv2.projectPoints(line_points, params[:3], params[3:6], matrix(f), None)[0][:, 0]
        vectors = pixels[1::2]-pixels[::2]
        return np.r_[weighted, (vectors*normals).sum(axis=1)]

    if directions:
        line_points = np.vstack([pair for pair, normal in directions])
        normals = np.array([normal for pair, normal in directions])

    guesses = [locked_f] if locked_f is not None else span*np.array([.65,1.6,4.,10.,19.])
    best = None
    for f0 in guesses:
        try:
            method = cv2.SOLVEPNP_ITERATIVE if weights is None else cv2.SOLVEPNP_SQPNP
            ok,r,t = cv2.solvePnP(obj,image,matrix(f0),None,flags=method)
        except cv2.error:
            continue
        if not ok:
            continue
        params = np.r_[r.ravel(),t.ravel()]
        if locked_f is None:
            params = np.r_[params,np.log(f0)]
        cost = np.linalg.norm(residual(params))
        if best is None or cost < best[0]:
            best = cost,params
    if best is None:
        return None
    try:
        sol = least_squares(objective, best[1], x_scale="jac", max_nfev=120,
                            loss="linear" if weights is None else "soft_l1", f_scale=2.)
    except (ValueError, FloatingPointError, cv2.error):
        return None
    if not sol.success or not np.isfinite(sol.x).all():
        return None
    f = float(locked_f if locked_f is not None else np.exp(sol.x[6]))
    r,t = sol.x[:3],sol.x[3:6]
    R = cv2.Rodrigues(r)[0]
    eye = -R.T @ t
    # A broadcast camera can be much further away than a phone on a tripod.
    if not (lo < f < hi and -175 < eye[1] < -.4 and .35 < eye[2] < 45
            and abs(eye[0]) < 12 and np.min(obj @ R[2]+t[2]) > .4 and R[0,0] > .85):
        return None
    errors = np.linalg.norm(residual(sol.x).reshape(-1,2),axis=1)
    rmse = float(np.sqrt(np.mean(errors**2)))
    if rmse > max(2.,.0025*span) or errors.max() > max(4.,.005*span):
        return None
    if directions and np.max(np.abs(sol.fun[2*len(obj):])) > max(3., .003*span):
        return None
    K = matrix(f)
    xy = cv2.projectPoints(icc_stump_world_points(length),r,t,K,None)[0][:,0]
    if xy[8,1]-xy[2,1] < .13*h or xy[2,1]-xy[3,1] < 5:
        return None
    return dict(f=f,k1=0.,K=K,dist=np.zeros(4),rvec=r,tvec=t,cam_pos=eye,
                rmse_px=rmse,median_err_px=float(np.median(errors)),reproj_2d=xy,
                landmarks_3d=obj,landmarks_2d=image)


def solve_ends(shape, length, corners, pts, conf, prefer=False, locked_f=None):
    """Choose landmarks independently. Never count a projected wicket as observed."""
    if not corners:
        return None
    world = icc_stump_world_points(length)
    choices = [_options(far,corners,pts,conf,world,length,prefer) for far in (True,False)]
    for far,near in product(*choices):
        if "creases" not in (far[0],near[0]):
            continue
        if far[2][:,1].mean() >= near[2][:,1].mean():
            continue
        obj = np.vstack((far[1],near[1]))
        image = np.vstack((far[2],near[2]))
        solution = _fit(obj,image,shape,length,locked_f)
        if solution is not None:
            solution["sources"] = {"batter":far[0],"bowler":near[0]}
            return solution
    return None


def relock(measurement, shape, length, focal):
    result = _fit(measurement["landmarks_3d"],measurement["landmarks_2d"],shape,length,focal)
    if result is not None:
        result["sources"] = measurement["sources"]
    return result

def calibration_preview(frames,cal,destination):
    """Show what is measured and inferred, independent of ball-tracking success."""
    tagged = [(i,k) for i,k in cal["keyframes"].items() if "sources" in k]
    if not tagged:
        return
    i,k = sorted(tagged)[len(tagged)//2]
    frame = frames[i].copy()
    scale = max(.5,frame.shape[1]/720)
    cyan,gold,dark = (211,248,37),(64,196,255),(29,21,12)
    for far,end in ((True,"batter"),(False,"bowler")):
        y = cal["pitch_length_m"] if far else 0.
        mask = np.abs(k["landmarks_3d"][:,1]-y) < 1.25
        pts = np.rint(k["landmarks_2d"][mask]).astype(np.int32)
        if k["sources"][end] == "creases" and len(pts) == 4:
            for color, thickness in ((dark, 4), (cyan, 2)):
                cv2.polylines(frame, [pts[[0,1,3,2]]], True, color,
                              max(1, round(scale*thickness)), cv2.LINE_AA)
        for p in pts:
            for color,radius in ((dark,9),(cyan,6)):
                cv2.circle(frame,tuple(p),round(radius*scale),color,-1,cv2.LINE_AA)
        start = 0 if far else 6
        wicket = np.rint(k["reproj_2d"][start:start+6]).astype(int)
        for a,b in zip(wicket[::2],wicket[1::2]):
            for t in np.arange(0,1,.125):
                u = tuple(np.rint(a+t*(b-a)).astype(int))
                v = tuple(np.rint(a+(t+.07)*(b-a)).astype(int))
                for color,size in ((dark,5),(gold,3)):
                    cv2.line(frame,u,v,color,max(1,round(scale*size)),cv2.LINE_AA)
    h,w = frame.shape[:2]
    sheet = cv2.copyMakeBorder(frame,round(70*scale),round(80*scale),0,0,cv2.BORDER_CONSTANT,value=dark)
    for line,pos,color in [(f"CAMERA CALIBRATION     /     FRAME {i}     /     {k['rmse_px']:.2f} px RMSE",44,(250,250,250)),
                           ("Cyan    Landmarks used in fit",103+h/scale,cyan),
                           ("Gold    Projected wickets",134+h/scale,gold)]:
        cv2.putText(sheet,line,(round(25*scale),round(pos*scale)),cv2.FONT_HERSHEY_SIMPLEX,
                    .72*scale,color,max(1,round(2*scale)),cv2.LINE_AA)
    if not cv2.imwrite(str(destination),sheet):
        raise OSError(f"Cannot save {destination}")
