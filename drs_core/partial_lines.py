"""Recover individual intersections from pieces of painted lines in a bowler view."""
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

from .creases import _returns


@dataclass(frozen=True)
class Intersection:
    xy: np.ndarray
    slope: float
    support: float
    gap: float
    return_slope: float


def _transverse(ridge, line, expected, direction):
    """Fit the transverse paint centre from separated, inlying strips.

    Parameterize a line by its intersection with the return. Allow a small
    occlusion at the intersection, never extrapolate beyond the image.
    """
    h, w = ridge.shape
    slope, intercept, top, bottom = line
    length = bottom - top
    radius = max(3, round(.13 * length))
    ys = np.arange(expected - radius, expected + radius + 1.)
    xs = slope * ys + intercept
    offsets = direction * np.linspace(max(5., .12 * length), min(.42*w, 5*length), 60)
    tilts = np.linspace(-.18, .18, 37)
    cols = np.rint(xs[:, None] + offsets).astype(int)
    rows = np.rint(ys[:, None, None] + tilts[None, :, None] * offsets).astype(int)
    inside = (cols >= 0) & (cols < w)
    values = ridge[rows.clip(0, h-1), cols[:, None, :].clip(0, w-1)]
    values *= inside[:, None, :] & (rows >= 0) & (rows < h)
    support = (values >= 6).mean(axis=2)
    score = values.mean(axis=2) * support
    a, b = np.unravel_index(score.argmax(), score.shape)
    if support[a, b] < .34 or score[a, b] < 1.9:
        return None
    inliers = offsets[values[a, b] >= 6]
    if np.ptp(inliers) < .4 * np.ptp(offsets):
        return None
    x, y = xs[a], ys[a]
    if not (0 <= x < w and 0 <= y < h):
        return None
    gap = max(top-y, y-bottom, 0.) + abs(inliers[0])
    if gap > max(12., .8*length):
        return None
    return Intersection(np.array([x, y]), float(tilts[b]), float(score[a, b]), float(gap), float(slope))


def _ridges(frame):
    h = frame.shape[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = max(3, round(h*.0035))
    ridge = np.clip(gray - .5*(np.roll(gray, d, 0) + np.roll(gray, -d, 0)), 0, 22)
    ridge[:d] = ridge[-d:] = 0
    return ridge


def popping_corners(frame):
    """Look for two complete popping creases when the bowling lines are obscured.

    In a long-lens shot both returns can fall within the centre third of
    the image. Assign ends jointly using their span, convergence and paint
    direction. Never use a painted tip as an intersection on its own.
    """
    h,w = frame.shape[:2]
    ridge = _ridges(frame)
    pairs = {True: [], False: []}
    lines = _returns(frame)
    crossings = {}
    def intersection(line, edge, direction):
        key = (line,edge,direction)
        if key not in crossings:
            crossings[key] = _transverse(ridge,line,line[edge],direction)
        return crossings[key]

    for left,right in product([l for l in lines if l[0]<0], [l for l in lines if l[0]>0]):
        a,b = left[0],right[0]
        lengths = [line[3]-line[2] for line in (left,right)]
        if min(lengths) < .65*max(lengths):
            continue
        for far in (True,False):
            edge = 3 if far else 2
            y,z = left[edge],right[edge]
            x = a*y+left[1]
            u = b*z+right[1]
            span = u-x
            if not (.14*w < span < .85*w and x < w/2 < u and
                    abs(y-z) < .035*span and .035*span < min(lengths) and
                    max(lengths) < .28*span):
                continue
            p = intersection(left,edge,1)
            q = intersection(right,edge,-1)
            if p is None or q is None:
                continue
            slope = (q.xy[1]-p.xy[1])/(q.xy[0]-p.xy[0])
            if max(abs(p.slope-slope),abs(q.slope-slope)) > .045:
                continue
            pairs[far].append((p,q))
    candidates = []
    for far in pairs[True]:
        for near in pairs[False]:
            gap = np.mean([n.xy[1]-f.xy[1] for n,f in zip(near,far)])
            if gap < .13*h:
                continue
            ratio = (near[1].xy[0]-near[0].xy[0])/(far[1].xy[0]-far[0].xy[0])
            if not 1.06 < ratio < 1.8:
                continue
            # Both pieces of each return should point along the same pitch edge.
            if all(max(abs(r.return_slope-(n.xy[0]-f.xy[0])/gap) for r in (f,n)) < .20
                   for f,n in zip(far,near)):
                candidates.append(dict(zip((12,13,16,17),far+near)))
    return candidates[0] if len(candidates)==1 else {}


def partial_corners(frame):
    """Return {12..19: intersection}. Reject ambiguous side/end assignments."""
    h, w = frame.shape[:2]
    ridge = _ridges(frame)
    candidates = {}
    for line in _returns(frame):
        slope, intercept, top, bottom = line
        x = slope * (top+bottom)/2 + intercept
        if abs(x-w/2) < .16*w or top < .12*h:
            continue
        right = int(x > w/2)
        direction = -1 if right else 1
        bowling = _transverse(ridge, line, (top+bottom)/2, direction)
        for far, edge in ((True, bottom), (False, top)):
            front = _transverse(ridge, line, edge, direction)
            if front is None:
                continue
            first = (12 if far else 16) + right
            pair = {first: front}
            if bowling is not None and abs(bowling.slope-front.slope) <= .04:
                separation = abs(bowling.xy[1]-front.xy[1])/(bottom-top)
                if .31 < separation < .7:
                    pair[first+2] = bowling
            quality = sum(p.support for p in pair.values()) * len(pair)
            candidates.setdefault(first, []).append((quality, pair))
    result = {}
    for options in candidates.values():
        options.sort(key=lambda item: -item[0])
        if len(options) == 1 or options[0][0] > 1.25*options[1][0]:
            result.update(options[0][1])
    # A return segment can have paint at both tips. It cannot serve both ends.
    for i in (12, 13):
        if i in result and i+4 in result and result[i+4].xy[1]-result[i].xy[1] < .10*h:
            for j in (i, i+2, i+4, i+6):
                result.pop(j, None)
    for left in (12, 16):
        if left not in result or left+1 not in result:
            continue
        a, b = result[left], result[left+1]
        dx, dy = b.xy-a.xy
        if dx <= 0 or abs(dy-dx*a.slope) > max(6., .05*dx):
            # Keep only an unambiguous return with both crossings.
            if (left+2 in result) != (left+3 in result):
                result.pop(left+1 if left+2 in result else left)
            else:
                for key in range(left, left+4):
                    result.pop(key, None)
    return result


def middle_base(frame, lines):
    """Locate a partly occluded upright using paired short paint marks as a search ROI.

    Only accept a bright shaft with two edges terminating near the bowling line.
    The midpoint alone is not a wicket detection.
    """
    if 16 not in lines or 18 not in lines:
        return None
    front, back = lines[16], lines[18]
    height = back.xy[1] - front.xy[1]
    if height < 9:
        return None
    blue = frame[:, :, 0]
    h, w = blue.shape
    size = max(9, round(.029*min(h, w)) | 1)
    ridge = cv2.morphologyEx(blue, cv2.MORPH_TOPHAT, np.ones((1, size), np.uint8))
    mask = np.uint8((ridge > 30) & (blue > 105))
    marks = []
    for x, y, width, length, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (.68*height < length < 1.32*height and .25 < width/length < .9
                and area > .42*width*length and x+width < w):
            continue
        u = x+width/2
        expected = front.xy[1]+front.slope*(u-front.xy[0])
        if abs(y-expected) < .45*height and u-front.xy[0] > 2*width:
            marks.append((u, y+length))
    if len(marks) != 2:
        return None
    (left, a), (right, b) = sorted(marks)
    span = right-left
    if span < .3*w or not .16 < (left-front.xy[0])/span < .36:
        return None
    if abs((b-a)/span-front.slope) > .025:
        return None
    mid = round((left+right)/2)
    base = round((a+b)/2)
    radius = max(4, round(span*.03))
    if base-height < 0 or base+radius >= h or mid-radius < 1 or mid+radius >= w:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
    strip = gray[base-round(.65*height):base-round(.25*height), mid-radius:mid+radius+1]
    profile = np.median(strip, axis=0)
    gradient = np.diff(profile)
    start = int(gradient.argmax())+1
    stop = int(gradient.argmin())+1
    if not (.009*span < stop-start < .036*span and
            gradient[start-1] > 15 and gradient[stop-1] < -10):
        return None
    centre = mid-radius+(start+stop-1)/2
    if abs(centre-mid) > .02*span:
        return None
    band = max(3, round(height*.3))
    signal = gray[base-band:base+band+1, mid-radius+start:mid-radius+stop].mean(axis=1)
    fall = signal[:-2]-signal[2:]
    if fall.max() < 10:
        return None
    return np.array([centre, base-band+int(fall.argmax())+1])

