"""Measure visible paint and shoe pixels. No distances are inferred from pose alone."""
import cv2 as cv
import numpy as np


def paint(frame, anchor, scale, rear=None):
    """Fit x(y) from white paint, or y(x) after transposing a rear view.

    Require support outside the ankle and measure the stripe width. Treat
    disconnected ridges on competing lines as ambiguous.
    """
    if rear:
        frame = frame.transpose(1, 0, 2)
    h, w = frame.shape[:2]
    x, y = anchor
    r = scale
    radius = .45*r if rear else 1.6*r
    left, right = max(0, int(x-radius)), min(w, int(x+radius))
    top, bottom = max(0, int(y-1.85*r)), min(h, int(y+1.85*r))
    if right-left < 10 or bottom-top < r:
        return None
    patch = frame[top:bottom, left:right]
    blue = np.ascontiguousarray(patch[:, :, 0])
    kernel = np.ones((1, max(9, round(.18*r) | 1)), np.uint8)
    ridge = cv.morphologyEx(blue, cv.MORPH_TOPHAT, kernel)
    mask = ((ridge >= 22) & (blue > 108) & (blue.astype(int)+78 >= patch[:, :, 2])).astype(np.uint8)
    lines = cv.HoughLinesP(mask, 1, np.pi/360, max(14, int(.36*r)),
                           minLineLength=.42*r, maxLineGap=.28*r)
    if lines is None:
        return None
    ys = np.arange(len(blue)) + top - y
    offsets = np.arange(-max(4, int(.08*r)), max(4, int(.08*r))+1)
    fits = []
    for a,b,c,d in lines.reshape(-1, 4)[:120].tolist():
        if abs(d-b) < .35*r:
            continue
        slope = (c-a)/(d-b)
        u = left+a + slope*(y-top-b)
        if abs(slope) > 1.25 or abs(u-x) > radius:
            continue
        if rear and abs(slope-rear["slope"]) > .095:
            continue
        cols = np.rint(u-left + ys*slope).astype(int)[:, None] + offsets
        valid = (cols >= 0) & (cols < blue.shape[1])
        on = mask[np.arange(len(ys))[:, None], cols.clip(0, blue.shape[1]-1)] & valid
        counts = on.sum(axis=1)
        good = ((counts >= 1) & (counts < .12*r) & (np.abs(ys) > .25*r)
                & (on[:, np.abs(offsets) <= max(2, .035*r)].sum(axis=1) > 0))
        if good.sum() < .68*r or np.ptp(ys[good]) < 1.05*r:
            continue
        # Fit the central ridge then recover its two edges. Avoid a shoe
        # or a logo shifting the fit by many pixels.
        xs = ((on*cols).sum(axis=1)/np.maximum(1, counts) + left)[good]
        sy = ys[good]
        fit = cv.fitLine(np.float32(np.column_stack([sy, xs])), cv.DIST_HUBER, 0, .01, .01).ravel()
        if abs(fit[0]) < .5:
            continue
        m = float(fit[1]/fit[0])
        centre = float(fit[3]-fit[2]*m)
        errors = abs(xs-centre-m*sy)
        support = errors <= max(2., .025*r)
        if support.sum() < .65*r or abs(centre-x) > radius:
            continue
        if rear:
            wx, wy = rear["wicket"]
            gap = wy-centre-m*(wx-y)
            if abs(m-rear["slope"]) > .095 or gap < .45*(wy-rear["origin"][1]):
                continue
        width = float(np.median(counts[good][support]))
        if rear:
            # Dirt, seams and shadows can form Hough lines. A painted stripe
            # must also be brighter than the surface on BOTH sides.
            rows = np.flatnonzero(good)[support]
            mid = np.rint(centre-left+m*sy[support]).astype(int)
            step = max(4,round(width*.5+.04*r))
            ok = (mid>=step) & (mid+step<blue.shape[1])
            rows,mid = rows[ok],mid[ok]
            if len(rows)<.55*r:
                continue
            sides = np.maximum(blue[rows,mid-step],blue[rows,mid+step])
            if np.median(blue[rows,mid].astype(int)-sides)<20:
                continue
        score = support.sum()/r - .6*abs(centre-x)/r
        fits.append((score, centre, m, width))
    if not fits:
        return None
    score, centre, slope, width = max(fits)
    if any(s > score-.13 and abs(u-centre) > .13*r for s,u,_,_ in fits):
        return None
    return dict(centre=centre, slope=slope, width=width, base=float(y))


def rear_shoe(frame, ankle, other, scale, line, *, background=None):
    """Isolate a light or dark heel. Reject a merged pair instead of splitting it."""
    x,y = ankle
    r = scale
    h,w = frame.shape[:2]
    x0,x1 = max(0,round(x-.62*r)), min(w,round(x+.62*r))
    y0,y1 = max(0,round(y-.25*r)), min(h,round(y+.53*r))
    if min(x1-x0,y1-y0) < 10:
        return None
    patch = frame[y0:y1,x0:x1]
    value = patch.max(axis=2)
    low = patch.min(axis=2)
    light = (low >= max(105, min(203, np.median(low)+35))) & (np.ptp(patch,axis=2)<75)
    dark = value < min(115, .69*np.median(value))
    v,u = np.indices(low.shape)
    if line["width"]:
        stripe = line["centre"] + (u+x0-line["base"])*line["slope"]
        light &= abs(v+y0-stripe) > .5*line["width"]+1
    masks = [light,dark]
    # A coloured upper and a narrow sole often form two small components.
    # Recover both from the change against the pre-delivery pitch. Reject
    # weak changes and achromatic darkening of the ground by a cast shadow.
    changed = None
    if background is not None:
        before = background[y0:y1,x0:x1].astype(np.int16)
        delta = patch.astype(np.int16)-before
        changed = np.max(abs(delta),axis=2) > 35
        colour = np.ptp(delta,axis=2) > 42
        bright = delta.mean(axis=2) > 40
        foreground = changed & (colour | bright | dark) & (v+y0 > y-.04*r)
        masks.append(foreground)
    dark_upper = dark.copy()
    dark &= v+y0 >= y
    # Distinguish coloured uppers from grass, matting and their shadows
    # by chromaticity, independent of local brightness.
    chroma = patch.astype(np.float32)/(value[:,:,None].astype(np.float32)+1.)
    pitch = np.median(chroma[-max(3,round(.08*r)):],axis=(0,1))
    colour = (np.linalg.norm(chroma-pitch,axis=2)>.46) & (value>65)
    colour &= np.ptp(patch,axis=2)>45
    if colour.any():
        masks.append((colour | light) & (v+y0 >= y-.055*r))
    k = max(3, round(.033*r)|1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k))
    candidates = []
    for mask in masks:
        clean = cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_OPEN,kernel)
        clean = cv.morphologyEx(clean,cv.MORPH_CLOSE,kernel)
        _, labels, stats, _ = cv.connectedComponentsWithStats(clean)
        for n,(a,b,bw,bh,area) in enumerate(stats[1:],1):
            if (min(a,b) <= 0 or a+bw >= x1-x0 or b+bh >= y1-y0
                    or not .11*r <= bw <= .55*r or not .08*r <= bh <= .48*r
                    or area < max(.014*r*r, .38*bw*bh)):
                continue
            vs,us = np.nonzero(labels == n)
            if changed is not None and changed[vs,us].mean() < .45:
                continue
            if mask is dark and dark_upper[max(0,b-k):b,a:a+bw].mean() > .5:
                # The artificial ankle cut ran through dark trousers.
                continue
            us,vs = us+x0,vs+y0
            bottom = vs.max()
            if not .05*r <= bottom-y <= .45*r or abs(vs.min()-y) > .18*r:
                continue
            # Use a contiguous patch along the sole. Disconnected spikes
            # and a single bright pixel must not move the measured boundary.
            width = max(4,round(.08*r))
            for edge in range(int(bottom),int(bottom)-max(2,round(.05*r)),-1):
                base = np.unique(us[vs >= edge-max(1,round(.025*r))])
                runs = np.split(base,np.flatnonzero(np.diff(base)>1)+1)
                base = max(runs,key=len)
                if len(base)>=width:
                    break
            else:
                continue
            bottom = edge
            us,vs = us[vs<=edge],vs[vs<=edge]
            centre = np.array([np.median(base), bottom-.18*r])
            distance = np.linalg.norm(centre-ankle)
            if distance > .24*r or np.linalg.norm(centre-other) <= distance+.05*r:
                continue
            if np.min(np.hypot(us-other[0],vs-other[1])) < .065*r:
                continue
            candidates.append((distance, np.column_stack((us,vs)),centre))
    candidates.sort(key=lambda c:c[0])
    if not candidates:
        return None
    best, pixels, centre = candidates[0]
    for score, other_pixels, other_centre in candidates[1:]:
        if score-best >= .08*r:
            break
        if np.linalg.norm(centre-other_centre) > .08*r:
            return None
        if other_pixels[:,1].max() > pixels[:,1].max():
            pixels = other_pixels
    return pixels


def shoe(frame, ankle, scale, direction, rear=False, line=None):
    """Find a shoe near an ankle. Reject clipped or merged blobs."""
    x, y = ankle
    h, w = frame.shape[:2]
    r = scale
    x0, x1 = max(0, round(x-.88*r)), min(w, round(x+.88*r))
    y0, y1 = max(0, round(y-.18*r)), min(h, round(y+.52*r))
    if min(x1-x0, y1-y0) < 8:
        return None
    patch = frame[y0:y1, x0:x1]
    dark = patch.min(axis=2)
    limit = max(128, min(200, int(np.percentile(dark, 40))+38))
    light = (dark >= limit) & (np.ptp(patch, axis=2) < 70)
    if line and not rear:
        # Paint next to a dark shoe must not become part of a light sole.
        v,u = np.indices(light.shape)
        stripe = line["centre"] + (v+y0-line["base"])*line["slope"]
        light &= abs(u+x0-stripe) > .5*line["width"]+1
    mask = np.uint8(light)
    if not rear:
        # Recover dark heel panels joined to a light sole, while excluding
        # the leg above the ankle and isolated shadows on the ground.
        black = patch.max(axis=2) < min(83, .63*np.median(patch.max(axis=2)))
        below = np.arange(y0,y1)[:,None] > y+.04*r
        mask |= np.uint8(black & below)
    k = max(3, round(.045*r) | 1)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((k, 2*k+1), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    candidates = []
    for n, (a,b,bw,bh,area) in enumerate(stats[1:], 1):
        if not .018*r*r <= area <= .43*r*r or not .105*r < bw < 1.1*r:
            continue
        if a <= 0 or a+bw >= x1-x0 or b+bh >= y1-y0:
            continue
        bottom = y0+b+bh-1
        if not .05*r <= bottom-y <= .48*r:
            continue
        vs, us = np.nonzero(labels == n)
        us, vs = us+x0, vs+y0
        # Keep the lower portion when trousers meet the shoe.
        keep = vs >= max(y if not rear else y-.06*r, bottom-.29*r)
        us, vs = us[keep], vs[keep]
        if len(us) < .015*r*r or np.ptp(us) < .10*r or light[vs-y0,us-x0].sum() < .012*r*r:
            continue
        dist = np.hypot(us-x, vs-y)
        if dist.min() > .34*r:
            continue
        if not rear and (np.max(direction*(us-x)) < .20*r or not .23*r < np.ptp(us) < .85*r or
                         np.min(direction*(us-x)) > .23*r):
            continue
        candidates.append((float(dist.min() - .5*(bottom-y)), us, vs))
    if not candidates and not rear:
        # Dark uppers on lighter, warm ground. Require a compact component
        # reaching from the ankle to the sole, distinct from deep shadows.
        value = patch.max(axis=2)
        neutral = ((value < np.median(value)*.77) & (patch[:,:,1] > 5)
                   & (patch[:,:,0].astype(int)+12 >= patch[:,:,2]))
        kernel = np.ones((k,k),np.uint8)
        mask = cv.morphologyEx(neutral.astype(np.uint8),cv.MORPH_CLOSE,kernel)
        mask = cv.morphologyEx(mask,cv.MORPH_OPEN,kernel)
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        for n,(a,b,bw,bh,area) in enumerate(stats[1:],1):
            if (a <= 0 or b <= 0 or a+bw >= x1-x0 or b+bh >= y1-y0
                    or not .24*r < bw < .74*r or not .15*r < bh < .49*r
                    or area < .35*bw*bh or abs(y0+b-y) > .13*r):
                continue
            vs,us = np.nonzero(labels == n)
            us,vs = us+x0,vs+y0
            if (np.hypot(us-x,vs-y).min() < .15*r and
                    direction*(np.mean(us)-x) > .08*r and vs.max()-y > .17*r):
                candidates.append((0.,us,vs))
        if len(candidates) != 1:
            return None
    if not candidates:
        return None
    _, us, vs = min(candidates, key=lambda v:v[0])
    return np.column_stack([us, vs])


def visible_heel_gap(frame, pixels, line, direction, scale, heel, separation):
    """Check for exposed ground from the far edge of the paint to a dark heel.

    Scan parallel to the delivery across the lower heel. Require a bright
    stripe, a distinct strip of ground and then a dark shoe on adjacent rows.
    Return the distance from the back edge to the end of the verified strip.
    """
    width = line["width"]
    if abs(line["slope"]) > .32 or width < 3:
        return None
    # Leave a small guard at each end for antialiasing and mask erosion.
    guard = max(2, round(.025*scale))
    start = int(np.ceil(width)) + 1
    stop = int(np.floor(separation)) - guard
    if stop-start < 3:
        return None
    strip = np.arange(start, stop)
    paint_core = np.arange(int(np.ceil(width*.25)), int(np.floor(width*.75))+1)
    run = 0
    height = max(5, round(.055*scale))
    for y in range(int(heel[1]), min(int(pixels[:,1].max())+1, int(heel[1])+3*height)):
        row = pixels[pixels[:,1] == y,0]
        if len(row) < 3*guard:
            run = 0
            continue
        edge = line["centre"] + line["slope"]*(y-line["base"]) - direction*width/2
        x = int(round(edge))
        near = int(row.min() if direction > 0 else row.max())
        inside = direction*(row-near)
        core = row[(inside >= guard) & (inside <= 3*guard)]
        if (direction*(near-edge) > separation+2*guard or
                not 0 <= x < frame.shape[1] or len(core) < guard):
            run = 0
            continue
        # Compare original pixels, independent of the morphological shoe mask.
        values = cv.cvtColor(frame[y:y+1], cv.COLOR_BGR2GRAY)[0]
        paint = np.median(values[x+direction*paint_core])
        ground = values[x+direction*strip]
        dark = np.median(values[core])
        if (paint >= 145 and ground.min() >= 45 and ground.max() < paint-25
                and np.median(ground) >= dark+25):
            run += 1
            if run >= height:
                return stop-1
        else:
            run = 0
    return None


def measure(pixels, line, direction, scale, rear=None, *, frame=None):
    """Positive separation means some shoe is behind the back edge, in image pixels."""
    x, y = pixels.T if not rear else pixels.T[::-1]
    edge = line["centre"] + line["slope"]*(y-line["base"]) - direction*line["width"]/2
    gaps = direction*(edge-x)
    j = int(np.argmax(gaps))
    margin = float(gaps[j])
    # Keep a wider upper bound for an unseen dark heel and raised shoe.
    uncertainty = max(3., .052*scale) + abs(line["slope"])*.14*scale
    mask_allowance = .17*scale
    hidden = max(mask_allowance, rear["lift"] if rear else 0.)
    clearance = None
    if frame is not None and not rear and uncertainty < -margin <= uncertainty+hidden:
        clearance = visible_heel_gap(frame, pixels, line, direction, scale, pixels[j], -margin)
        if clearance is not None:
            # An unsegmented heel could fill the unverified part of the gap.
            # Preserve the full crease and perspective allowance.
            hidden = min(hidden, -margin-clearance)
    return dict(margin_px=margin, range_px=[margin-uncertainty, margin+uncertainty+hidden],
                mask_allowance_px=mask_allowance,
                verified_clearance_px=clearance, hidden_heel_allowance_px=hidden,
                shoe_point=pixels[j].tolist(), sole_y=int(pixels[:, 1].max()),
                shoe_box=[*pixels.min(axis=0).tolist(), *pixels.max(axis=0).tolist()], line=line)
