"""Single, fixed bowler-end view. The umpire has already determined the edge.

All coordinates are original image pixels and frames are zero based. Visual
deflection evidence is advisory. No audio or delivery legality check is used.
"""
from collections import deque
from pathlib import Path
from math import hypot, isfinite

import cv2
import numpy as np

from .inference import InferenceDevice, YoloDetector
from .caught_edge import analyse
from .ball_input import ball_crop, resolve_ball_model


def frames(video, start=0, end=None):
    stream = cv2.VideoCapture(str(video))
    try:
        if start and not stream.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("Cannot seek to review window")
        i = start
        while end is None or i <= end:
            ok, image = stream.read()
            if not ok:
                break
            yield i, image
            i += 1
    finally:
        stream.release()


def people(detector, image, size):
    pose = detector.predict(image, imgsz=size, conf=.32, verbose=False)[0]
    for box, points in zip(pose.boxes.xyxy.tolist(), pose.keypoints.data.tolist()):
        x, y, r, b = box
        yield ((x+r)/2, b, b-y, points)


def pair(poses, width, height):
    """Find a central striker with a second, more distant person behind them."""
    candidates = []
    for x, y, h, _ in poses:
        if not (.16*height < y < .78*height and h >= max(52, .07*height)
                and abs(x-width/2) < .27*width):
            continue
        for u, v, k, _ in poses:
            dx, dy = abs(u-x)/h, (y-v)/h
            if dx < .8 and .12 < dy < 1.65 and .34 < k/h < 1.24:
                cost = dx + abs(x-width/2)/h + .5*abs(dy-.65) + .4*abs(k/h-.78)
                candidates.append((cost, (x, y, h, u, v, k)))
    return min(candidates)[1] if candidates else None


def locate(video, pose, count):
    samples = set(np.linspace(0, (count-1)*.55, 6).round().astype(int))
    pairs = []
    for i, image in frames(video, end=max(samples)):
        if i in samples:
            value = pair(list(people(pose, image, 960)), image.shape[1], image.shape[0])
            if value:
                pairs.append(value)
    if len(pairs) < 2:
        return None
    center = np.median(pairs, axis=0)
    supporting = [p for p in pairs if np.max(np.abs(p-center)) < .35*center[2]]
    if len(supporting) >= 2:
        return np.median(supporting, axis=0).round().astype(int).tolist()


def region(shape, cx, cy, width, height):
    h, w = shape[:2]
    width, height = min(w, round(width)), min(h, round(height))
    x = max(0, min(w-width, round(cx-width/2)))
    y = max(0, min(h-height, round(cy-height/2)))
    return x, y, x+width, y+height


def spots(gray, before, after):
    """Moving, compact local extrema of either polarity, in a scale-normalized crop."""
    motion = cv2.min(cv2.absdiff(gray, before), cv2.absdiff(gray, after))
    diff = cv2.absdiff(gray, cv2.GaussianBlur(gray, (17, 17), 4))
    _, _, stats, centers = cv2.connectedComponentsWithStats(
        np.uint8((motion > 18) & (diff > 23)))
    for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
        if 2 <= min(w, h) and max(w, h) <= 14 and area >= max(6, .44*w*h):
            # An edge or seam on a moving player can also have high contrast.
            # Require the centre to stand out from most surrounding pixels.
            a, b = round(x), round(y)
            patch = gray[b-7:b+8, a-7:a+8]
            if patch.shape != (15, 15):
                continue
            ring = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
            contrast = float(np.mean(patch[6:9, 6:9])) - ring.astype(float)
            if np.std(ring) < 29 and abs(np.mean(np.sign(contrast))) > .8 and abs(np.median(contrast)) > 28:
                yield float(x), float(y)


def moving_points(video, layout, fps):
    x, y, h, u, v, k = layout
    lag = max(1, round(fps*.06))
    window = deque(maxlen=2*lag+1)
    points = []
    for i, image in frames(video):
        left, top, r, b = region(image.shape, x, (y+v-k)/2, 2.6*h, y-v+k+1.2*h)
        gray = cv2.cvtColor(image[top:b, left:r], cv2.COLOR_BGR2GRAY)
        scale = 180/h
        window.append(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        if len(window) == window.maxlen:
            for a, c in spots(window[lag], window[0], window[-1]):
                points.append((i-lag, round(left+a/scale), round(top+c/scale)))
    return points


def approaches(points, layout, fps):
    """Rank rising image tracks near the striker. This only locates review time."""
    x, y, h = layout[:3]
    paths = deque()
    candidates = []
    for i, a, b in points:
        if abs(a-x) > .85*h or not y-.83*h < b < y+.65*h:
            continue
        while paths and i-paths[0][-1][0] > max(2, .105*fps):
            paths.popleft()
        best = []
        for path in paths:
            j, c, d = path[-1]
            dt = (i-j)/fps
            if dt <= 0 or not .22*dt*h < d-b < .04*h+6*h*dt:
                continue
            if abs(c-a) > h*(.035+1.65*dt):
                continue
            if len(path) > 1:
                _, e, f = path[-2]
                if abs((a-c)*(f-d)-(c-e)*(d-b)) > .065*h*hypot(c-e, f-d):
                    continue
            if len(path) > len(best):
                best = path
        chain = best+[(i, a, b)]
        paths.append(chain)
        rise = (chain[0][2]-b)/h
        if (len(chain) >= 4 and rise > .31 and b < y-.1*h
                and chain[0][2] > y-.24*h and i-chain[0][0] <= .7*fps):
            lateral = sum(abs(c[1]-d[1]) for c,d in zip(chain, chain[1:]))/h
            candidates.append((min(rise, .8)+.12*len(chain)-lateral-abs(a-x)/h, chain))
    ranked = []
    for _, chain in sorted(candidates, reverse=True):
        if all(abs(other[-1][0]-chain[-1][0]) > fps*.4 for other in ranked):
            ranked.append(chain)
    return ranked[:4]


def ball_windows(video, start, end):
    """Keep real neighbours across the review interval, even when sampling at a stride."""
    stream = frames(video, max(0, start-1), end+1)
    previous = None
    current = next(stream, None)
    while current and current[0] <= end:
        i, image = current
        following = next(stream, None)
        if i >= start:
            yield i, ((previous or current)[1], image, (following or current)[1])
        previous, current = current, following


def detect_ball(model, window, x, y, h, ball_input):
    l, t, r, b = region(window[1].shape, x, y, h*1.16, h*1.16)
    tile = ball_crop(window, 1, (l, t, r, b), ball_input)
    boxes = model.predict(tile, imgsz=320, conf=.2, verbose=False)[0].boxes
    return [(round(l+a), round(t+c), round(score, 3))
            for (a, c, w, height), score in zip(boxes.xywh.tolist(), boxes.conf.tolist())
            if .009*h < max(w, height) < .115*h]


def verify(video, candidates, model, h, ball_input):
    """Require detections at distinct positions on one moving track."""
    matches = []
    for path in candidates:
        checks = {i: (x, y) for i, x, y in path}
        support = []
        for i, window in ball_windows(video, min(checks), max(checks)):
            if i not in checks:
                continue
            x, y = checks[i]
            for a, b, score in detect_ball(model, window, x, y, h, ball_input):
                if hypot(a-x, b-y) < .055*h:
                    support.append([i, a, b, score])
                    break
            if len(support) >= 2 and support[0][2]-support[-1][2] > .12*h:
                matches.append((path, support))
                break
        if len(matches) > 1:
            break
    return matches


def keeper_pose(pose, image, layout, previous):
    _, _, h, u, v, k = layout
    l, t, r, b = region(image.shape, previous[0], v-.36*k, 2*h, 1.8*h)
    found = []
    for x, y, height, joints in people(pose, image[t:b, l:r], 512):
        x, y = x+l, y+t
        d = hypot(x-previous[0], y-previous[1])
        if d < .55*k and abs(y-v) < .55*k and .48*k < height < 1.65*k:
            wrists = [[round(l+a), round(t+c)] for a, c, conf in joints[9:11] if conf >= .5]
            found.append((d, [round(x), round(y)], wrists))
    found.sort()
    if not found or (len(found) > 1 and found[1][0]-found[0][0] < .2*k):
        return None, []
    return found[0][1:]


def follow(video, layout, path, fps, count, pose, model, ball_input):
    """Inspect the keeper independently. No interpolated ball points."""
    _, _, h, u, v, k = layout
    start, x, y = path[-1]
    previous = [u, v]
    end = min(count-1, start+round(1.25*fps))
    rows = []
    stride = max(1, int(fps/20))
    for i, window in ball_windows(video, start, end):
        if (i-start) % stride:
            continue
        body, wrists = keeper_pose(pose, window[1], layout, previous)
        if body:
            previous = body
        center = [previous[0], previous[1]-.5*k]
        if len(wrists) == 2:
            center = np.mean(wrists, axis=0).round().astype(int).tolist()
        # Include the approach and hands initially. Continue sampling below
        # the hands to retain evidence of a possible spill.
        cx, cy = center
        if i-start < .22*fps:
            cx, cy = (x+cx)/2, (y+cy)/2
        else:
            cy += .15*k
        balls = detect_ball(model, window, cx, cy, h, ball_input)
        rows.append(dict(frame=i, body=body, wrists=wrists, balls=balls))
    return rows


def catch_estimate(trace, rows, k, fps, start):
    """Return a catch-only estimate for well observed, stationary takes.

    Require an approach, proximity to both wrists, motion together and a
    settled finish. A low ball alone does not indicate a bounce.
    """
    if len(trace) < 6 or fps < 20 or trace[0][0]-start > .07*fps:
        return None
    by_frame = {row["frame"]: row for row in rows}
    samples = []
    for i, x, y in trace:
        row = by_frame[i]
        if not row["body"] or len(row["wrists"]) != 2 or len(row["balls"]) != 1:
            return None
        if samples and (i-samples[-1][0])/fps > .075:
            return None
        bx, by = row["body"]
        (a,b), (c,d) = row["wrists"]
        gap = max(hypot(x-a,y-b), hypot(x-c,y-d))
        samples.append((i, x, y, bx, by, (a+c)/2, (b+d)/2, gap))
    s = np.array(samples)
    if np.max(np.ptp(s[:,3:5], axis=0)) > .15*k or s[0,7] < .32*k:
        return None
    # A downward path reversing at the keeper's feet. Require both hands
    # to be clear of the ball around the reversal, even during a low take.
    level = (s[:,2]-s[:,4])/k
    pivot = int(np.argmax(level))
    near = np.flatnonzero(s[:,7] < .18*k)
    # The ball can enter the wrist neighbourhood several frames before
    # its closest approach. Evaluate retention from that closest sample.
    if len(near):
        first = near[0]
        arrival = near[s[near,0]-s[first,0] <= .10*fps]
        contact = arrival[np.argmin(s[arrival,7])]
    hands_above = np.array([max(y for x,y in by_frame[i]["wrists"]) for i in s[:,0]])
    if (2 <= pivot < len(s)-2 and abs(level[pivot]) < .06
            and np.all(np.diff(level[pivot-2:pivot+1]) > .04)
            and np.all(np.diff(level[pivot:pivot+3]) < -.035)
            and abs(s[pivot,1]-s[pivot,3]) < .35*k
            and np.all(hands_above[pivot-2:pivot+3] < s[pivot-2:pivot+3,2]-.22*k)):
        if np.all(hands_above[:pivot] < s[:pivot,2]-.22*k):
            return "LIKELY GROUNDED"
        if (len(near) and contact < pivot-2 and level[contact] < -.35
                and (s[pivot,0]-s[contact,0])/fps < .4
                and np.all(np.diff(level[contact:pivot+1]) > .01)):
            return "POSSIBLE DROP"
    if not len(near) or np.any(level > -.2):
        return None
    held = s[contact:]
    if (held[-1,0]-held[0,0] < .55*fps or rows[-1]["frame"]-held[-1,0] > .075*fps
            or np.max(held[:,7]) > .2*k):
        return None
    relative = held[:,1:3]-held[:,5:7]
    settled = held[held[:,0] >= held[-1,0]-.2*fps]
    if (np.max(np.ptp(relative, axis=0)) < .09*k
            and np.max(np.ptp(held[:,1:3], axis=0)) > .12*k
            and np.max(np.ptp(settled[:,1:5], axis=0)) < .07*k):
        return "LIKELY CLEAN"


def assess(rows, layout, fps, path):
    """Conservative image-plane findings. Proximity cannot certify possession."""
    k = layout[5]
    last, a, b = path[-1]
    trace = []
    close = []
    low = []
    for row in rows:
        i, body, wrists = row["frame"], row["body"], row["wrists"]
        dt = (i-last)/fps
        balls = [(x,y) for x,y,_ in row["balls"]
                 if dt <= .12 and hypot(x-a, y-b) <= k*(.12+6*dt)]
        if len(balls) != 1:
            continue
        a, b = balls[0]
        last = i
        trace.append([i, a, b])
        if body and b >= body[1]-.12*k:
            low.append(i)
        if body and len(wrists) == 2 and min(hypot(a-x,b-y) for x,y in wrists) <= .17*k:
            close.append(i)
    start = path[-1][0]
    reasons = []
    if not any(len(row["wrists"]) == 2 for row in rows):
        reasons.append("Keeper hands could not be located reliably.")
    if low:
        reasons.append("Ball appears near foot level. Ground contact is unresolved.")
    if not close:
        reasons.append("No continuous ball track into the keeper's hands.")
    elif (close[-1]-close[0] < .45*fps or
          any(b-a > .12*fps for a,b in zip(close, close[1:]))):
        reasons.append("Ball retention could not be followed through the take.")
    if not rows or rows[-1]["frame"]-start < .75*fps:
        reasons.append("Insufficient footage after the approach.")
    estimate = catch_estimate(trace, rows, k, fps, start)
    if estimate == "POSSIBLE DROP":
        reasons = ["Ball appears to fall from the hands and bounce near foot level."]
    elif estimate == "LIKELY GROUNDED":
        reasons = ["Ball reverses near foot level before reaching the keeper's hands."]
    elif estimate == "LIKELY CLEAN" and not reasons:
        reasons = ["Ball moves with both hands and settles above foot level."]
    else:
        estimate = None
        if not reasons:
            reasons.append("Proximity alone cannot establish keeper control.")
    return dict(ball_track=trace, near_hands_frames=close, low_ball_frames=low,
                decision=estimate or "INCONCLUSIVE",
                reception="possible" if close else "unresolved",
                carry="likely_grounded" if estimate == "LIKELY GROUNDED" else
                      "likely_carried" if estimate == "LIKELY CLEAN" else "low_ball" if low else "unresolved",
                control={"LIKELY CLEAN": "likely_held", "POSSIBLE DROP": "possible_drop"}.get(
                    estimate, "unresolved"), reasons=reasons)


def review(video, model_dir, device="auto", *, ball_model=None, ball_input=None):
    weights, ball_input = resolve_ball_model(ball_model, ball_input, model_dir)
    cap = cv2.VideoCapture(str(video))
    try:
        fps, count, width, height = [cap.get(prop) for prop in (
            cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    finally:
        cap.release()
    if not all(isfinite(v) and v > 0 for v in (fps, count, width, height)):
        raise ValueError("Cannot read video or its frame rate")
    count = int(count)
    report = dict(review="caught_behind", scope="keeper_catch", video=Path(video).name,
                  ball_model=weights.name, ball_input=ball_input,
                  fps=fps, frames=count, width=int(width), height=int(height),
                  status="unavailable", decision="INCONCLUSIVE", edge="assumed",
                  reasons=[], carry="unresolved", control="unresolved", reception="unresolved")
    if count < 6 or fps < 10:
        report["reasons"].append("Too few frames for tracking.")
        return report
    runtime = InferenceDevice(device)
    report["inference"] = runtime.report
    pose = YoloDetector(str(Path(model_dir)/"yolov8n-pose.pt"), runtime, "pose")
    layout = locate(video, pose, count)
    if not layout:
        report["reasons"].append("No stable striker and keeper pair found.")
        return report
    candidates = approaches(moving_points(video, layout, fps), layout, fps)
    if not candidates:
        report["reasons"].append("No distinct ball approach found.")
        return report
    model = YoloDetector(str(weights), runtime, "ball")
    matches = verify(video, candidates, model, layout[2], ball_input)
    if len(matches) != 1:
        report["reasons"].append("Multiple possible deliveries." if matches else
                                 "Could not validate the moving object as a ball.")
        return report
    path, support = matches[0]
    rows = follow(video, layout, path, fps, count, pose, model, ball_input)
    report.update(assess(rows, layout, fps, path))
    focus = path[-1][0]
    start = max(path[0][0], focus-round(.38*fps))
    stop = min(count-1, focus+round(.32*fps))
    report.update(analyse(ball_windows(video, start, stop), layout, path, fps, pose, model, ball_input))
    report.update(status="review_ready", layout=layout, approach=path, detections=support,
                  observations=rows, approach_frame=focus,
                  window=[max(0, focus-round(.65*fps)), min(count-1, focus+round(1.65*fps))])
    return report
