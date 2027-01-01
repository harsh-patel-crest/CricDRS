"""Side-on observations, in native image pixels. No metric assumptions in detection."""
from itertools import combinations
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drs_core.metrology import StumpMetrology
from drs_core.wicket_break import uprights

DEFAULT_MODEL = ROOT / "downloads/calibration.tflite"


def _wicket(model, frame, box):
    """Check a vertical ridge at wicket scale. Either heatmap group may fire."""
    x, y, w, h = box
    height, width = frame.shape[:2]
    for factor in (3., 2.):
        rw, rh = min(width, round(factor*h)), min(height, round(1.6*factor*h))
        l = min(width-rw, max(0, x+(w-rw)//2))
        t = min(height-rh, max(0, y+(h-rh)//2))
        pts, scores = model.detect_keypoints(frame[t:t+rh, l:l+rw])
        pts += (l, t)
        candidates = []
        for start in (0, 6):
            pairs = []
            for j in range(start, start+6, 2):
                base, top = pts[j:j+2]
                if (min(scores[j:j+2]) >= .35
                        and abs(base[1]-y-h) < .20*h and abs(top[1]-y) < .20*h
                        and all(x-.22*h <= u <= x+w+.22*h for u in (base[0], top[0]))):
                    pairs.append(j)
            if len(pairs) >= 2:
                candidates.append((len(pairs), sum(scores[j:j+2].sum() for j in pairs), pairs))
        if candidates:
            _, _, best = max(candidates)
            return {key: np.median(pts[np.array(best)+i], axis=0)
                    for i, key in enumerate(("base", "top"))}
    return {}


def _segments(image, shallow):
    """Extract white paint segments and merge repeated Hough votes for one stripe."""
    h, w = image.shape[:2]
    white = image.min(axis=2)
    size = max(9, round(.019*w) | 1)
    ridge = cv2.morphologyEx(white, cv2.MORPH_TOPHAT, np.ones((size, size), np.uint8))
    level = np.clip(np.percentile(white, 99.85)-30, 125, 185)
    mask = np.uint8((white >= level) & (ridge > 45))*255
    if shallow:
        # At low tripod heights the two line directions can be only 10 degrees
        # apart. Thin the paint vertically to keep thick stripes from merging.
        dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        mask[dt < cv2.dilate(dt, np.ones((3, 1), np.uint8))] = 0
    votes, length, gap = (.033, .055, .023) if shallow else (.048, .078, .04)
    lines = cv2.HoughLinesP(mask, 1, np.pi/720, max(16, round(votes*w)),
                            minLineLength=length*w, maxLineGap=gap*w)
    if lines is None:
        return [], []
    along, across = [], []
    for x, y, u, v in sorted(lines.reshape(-1, 4).tolist(),
                              key=lambda p: -np.hypot(p[2]-p[0], p[3]-p[1])):
        # Both ends are processed looking inward from the image edge.
        if abs(v-y) < (.075 if shallow else .22)*abs(u-x):
            group = along
        elif abs(v-y) > (.11 if shallow else .27)*abs(u-x):
            group = across
            x, y, u, v = y, x, v, u
        else:
            continue
        m = (v-y)/(u-x)
        b = y-m*x
        if len(group) >= 18 or any(max(abs(m*i+b-a*i-c) for i in (x, u)) < .012*w
                                   for a, c, *_ in group):
            continue
        group.append((m, b, min(x, u), max(x, u)))
    return along, across


def _intersection(line, cross, tol):
    m, b, left, right = line
    k, d, top, bottom = cross
    if abs(1-k*m) < .35:
        return
    x = (d+k*b)/(1-k*m)
    y = m*x+b
    if left-tol <= x <= right+tol and top-tol <= y <= bottom+tol:
        return np.array([x, y])


def _corners(image, shallow=False):
    """Choose a complete return/return/bowling/popping quadrilateral."""
    h, w = image.shape[:2]
    along, across = _segments(image, shallow)
    best, result = 0., {}
    for a, b in combinations(across, 2):
        if abs(np.arctan(a[0])-np.arctan(b[0])) > .35:
            continue
        rows = []
        for line in along:
            p, q = (_intersection(line, s, (.06 if shallow else .037)*w) for s in (a, b))
            if p is None or q is None:
                continue
            if not .045*w < abs(q[0]-p[0]) < .32*w:
                continue
            if not all(0 <= x < w and 0 <= y < h for x, y in (p, q)):
                continue
            if p[0] > q[0]:
                p, q = q, p
            rows.append((p, q, line))
        for r1, r2 in combinations(rows, 2):
            (p, q, l1), (s, t, l2) = sorted((r1, r2), key=lambda r: r[0][1])
            if min(s[1]-p[1], t[1]-q[1]) < .012*w or abs(l1[0]-l2[0]) > .12:
                continue
            if not .55 < (t[0]-s[0])/(q[0]-p[0]) < 1.8:
                continue
            # The outer returns enclose extra training marks on some pitches.
            score = (s[1]-p[1]+t[1]-q[1]) * sum(j[3]-j[2] for j in (a, b, l1, l2))
            if score > best:
                best = score
                result = dict(bowling_back=p, popping_back=q, bowling_front=s, popping_front=t)
    if not shallow and (not result or result["bowling_front"][1]-result["bowling_back"][1] < .05*w):
        return _corners(image, shallow=True) or result
    return result


def _small_uprights(frame):
    # Full-pitch framing often leaves a stump only 4–7% of the frame height.
    # Reuse the single-end ridge detector at a smaller vertical field of view.
    h = frame.shape[0]
    for start in (0, h//4, h//2):
        for x, y, w, height in uprights(frame[start:start+h//2]):
            if height < .08*h and y+height < h//2-1:
                yield [x, start+y, w, height]


def detect(frame, model_path=DEFAULT_MODEL, use_paint=True):
    h, w = frame.shape[:2]
    notes, points = [], {}
    model = None
    if model_path:
        try:
            model = StumpMetrology(str(model_path))
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            notes.append(f"Stump model unavailable: {exc}")
    boxes = [*uprights(frame), *_small_uprights(frame)] if model else []
    for end, view in (("left", frame), ("right", frame[:, ::-1])):
        crop = view[:, :round(.45*w)]
        corners = _corners(crop) if use_paint else {}
        if end == "right":
            for p in corners.values():
                p[0] = w-1-p[0]
        points.update({end+"."+k: v for k, v in corners.items()})
        if not model:
            continue
        candidates = [b for b in boxes if (b[0]+b[2]/2 < .45*w if end == "left"
                                           else b[0]+b[2]/2 > .55*w)]
        if corners:
            centre = (corners["bowling_back"]+corners["bowling_front"])/2
            candidates.sort(key=lambda b: np.linalg.norm(centre-[b[0]+b[2]/2, b[1]+b[3]]))
        else:
            candidates.sort(key=lambda b: -b[3])
        attempted = []
        for box in candidates:
            if any(np.linalg.norm(np.subtract(box, prior)) < .15*box[3] for prior in attempted):
                continue
            attempted.append(box)
            wicket = _wicket(model, frame, box)
            if wicket:
                points.update({end+"."+k: v for k, v in wicket.items()})
                break
            if len(attempted) == 4:
                break
    return points, notes
