"""Side-on run-out review. Locate a replay cue, never infer grounding from pixels."""
from collections import deque
import json

import cv2
import numpy as np

from .bundle import video_digest
from .creases import OFFSET
from .metrology import STUMP_HEIGHT


def wickets(frame):
    """Find slender blue uprights and the vertical extent of pink LED light inside."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (98, 60, 52), (140, 255, 255))
    kernel = np.ones((max(3, h // 35 | 1), 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    for x, y, width, height, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if not (.08*h < height < .82*h and 2 <= width < height*.26
                and area > .24*width*height and 0 < x < w-width):
            continue
        # Exclude the bail and the white stump markings at ground level.
        crop = frame[y+height//12:y+9*height//10, x:x+width].astype(np.int16)
        b, g, r = cv2.split(crop)
        rows = ((r > 155) & (r > g+14) & (b > 115)).any(axis=1)
        yield [x, y, width, height], float(rows.sum()/height)


def same_wicket(a, b):
    x, y, w, h = a
    u, v, s, t = b
    # A white ball can obscure the bottom of the upright on the flash frame.
    return (.58*h <= t <= 1.75*h and abs(x+w/2-u-s/2) < .22*h
            and abs(y-v) < .22*h)


def led_onsets(history):
    """Two dark observations then two illuminated ones on the same moving wicket."""
    if len(history) != 4:
        return
    (_, before), (_, prior), (index, current), (_, after) = history
    for box, light in current:
        if (light >= .08
                and all(any(score < .05 and same_wicket(box, other) for other, score in obs)
                        for obs in (before, prior))
                and any(score >= .08 and same_wicket(box, other) for other, score in after)):
            previous = next(other for other, score in prior if score < .05 and same_wicket(box, other))
            if box[3] < .8*previous[3]:
                box = [*box[:3], previous[3]]
            yield index, box


def crease_centre(frame, box):
    """Frame the long painted ridge near a side-on wicket. Never a legal line estimate."""
    x, y, w, h = box
    height, width = frame.shape[:2]
    base = y+h
    top = max(0, base-int(1.7*h))
    blue = frame[top:min(height, base+int(.8*h)), :, 0]
    ridge = cv2.morphologyEx(blue, cv2.MORPH_TOPHAT, np.ones((1, max(9, int(.21*h) | 1)), np.uint8))
    paint = np.uint8((ridge >= 23) & (blue > 116))*255
    lines = cv2.HoughLinesP(paint, 1, np.pi/360, max(15, int(.35*h)),
                             minLineLength=.7*h, maxLineGap=.22*h)
    options = []
    for x1, y1, x2, y2 in (() if lines is None else lines.reshape(-1, 4).tolist()):
        if abs(y2-y1) < .52*h or abs(x2-x1) > 2.2*abs(y2-y1):
            continue
        if not min(y1,y2)-.22*h <= base-top <= max(y1,y2)+.22*h:
            continue
        u = x1+(base-top-y1)*(x2-x1)/(y2-y1)
        distance = abs(u-x-w/2)/h
        if 0 <= u < width and .9 < distance < 2.5:
            score = abs(y2-y1)/h - abs(distance-OFFSET/STUMP_HEIGHT)
            options.append((score, round(u)))
    if options:
        return [max(options)[1], min(height-1, base)]


def scan(cap, args):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < np.inf:
        raise ValueError("Missing source frame rate")
    manual = args.break_frame
    history = deque(maxlen=4)
    distinct, hits = [], []
    previous = None
    i = 0
    box = args.wicket_box
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i == 0:
            height, width = frame.shape[:2]
        if frame.shape[:2] != (height, width):
            raise ValueError("Frame size changed during review")
        # Keep source indices. Repeated pictures must not corroborate an LED flash.
        sample = frame[::4, ::4]
        repeated = False
        if previous is not None:
            delta = cv2.absdiff(previous, sample)
            # Local motion (including a small LED) matters even on a static field.
            repeated = delta.mean() < .75 and np.count_nonzero(delta > 48) < 3
        previous = sample.copy()
        if not repeated or i == manual:
            distinct.append(i)
            if manual is None:
                history.append((i, list(wickets(frame))))
                hits.extend(led_onsets(history))
            elif i == manual and box is None:
                box = max((b for b, _ in wickets(frame)), key=lambda b: b[3], default=None)
        i += 1
    if not i:
        raise ValueError("No decodable video frames")
    info = dict(total_frames=i, nominal_fps=fps, duplicates=i-len(distinct), width=width, height=height)
    if manual is None and len(hits) != 1:
        reason = "Multiple possible LED events" if hits else "No supported LED onset"
        return info, dict(status="unavailable", decision=None, frame=None,
                          candidates=[j for j, _ in hits],
                          reasons=[reason + ". Select --break-frame for manual review."])
    if manual is None:
        index, box = hits[0]
    else:
        index = manual
        if not 0 <= index < i:
            raise ValueError(f"Break frame must be in 0..{i-1}")
    if box is not None:
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
            raise ValueError("Wicket box must be inside the source frame")
    if args.crease_point is not None:
        x, y = args.crease_point
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Crease point must be inside the source frame")
    pos = distinct.index(index)
    steps = distinct[max(0, pos-4):pos+5]
    # Source time is the video clock, including repeats, never a physical margin.
    slow = [j for j in distinct if index-.60*fps <= j <= index+.20*fps]
    call = {"out":"OUT", "not-out":"NOT OUT"}.get(args.runout_decision)
    return info, dict(status="reviewed" if call else "candidate", decision=call,
                      reasons=[] if call else ["Confirm a fair break and the runner's grounding."],
                      frame=index, video_time_s=index/fps, cue="manual" if manual is not None else "led_onset",
                      wicket_box=box, crease_point=args.crease_point, step_frames=steps, slow_frames=slow)


def read_frames(video, indices):
    """Decode sequentially to avoid keyframe seek errors. Hold only the replay window."""
    cap = cv2.VideoCapture(str(video))
    frames = {}
    try:
        for i in range(max(indices)+1):
            if not cap.grab():
                raise ValueError(f"Missing frame {i} on replay")
            if i in indices:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {i}")
                frames[i] = frame
    finally:
        cap.release()
    return frames


def review_clip(video, directory, prefix, args):
    result = dict(video=str(video), folder=str(directory))
    try:
        cap = cv2.VideoCapture(str(video))
        try:
            info, review = scan(cap, args)
        finally:
            cap.release()
        result.update(info, video_sha256=video_digest(video), reviews={"runout": review},
                      review_inputs=dict(break_frame=args.break_frame, wicket_box=args.wicket_box,
                                         crease_point=args.crease_point, decision=args.runout_decision))
        index = review["frame"]
        if index is not None:
            selected = {index} if args.check else set(review["slow_frames"] + review["step_frames"])
            frames = read_frames(video, selected)
            if review["crease_point"] is None and review["wicket_box"] is not None:
                review["crease_point"] = crease_centre(frames[index], review["wicket_box"])
            if not args.check:
                from .runout_replay import render
                review["replay"] = render(frames, review, info, directory, prefix, args.width)
        path = directory / f"{prefix}_runout_bundle.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        result["bundle"] = str(path)
        print("[Run out]", review["decision"] or review["status"].upper(),
              "frame", index, *review["reasons"])
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        result["error"] = str(exc)
        print("[Run out] ERROR", exc)
    return result


def exit_code(result):
    if "error" in result:
        return 1
    return 2 if result["reviews"]["runout"]["status"] == "unavailable" else 0
