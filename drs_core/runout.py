"""Side-on run-out review with model-checked timing and separate reviewed calls."""
from collections import deque
import json

import cv2
import numpy as np

from .bundle import video_digest
from .creases import OFFSET
from .metrology import STUMP_HEIGHT, _frame_motion
from .runout_models import WicketModels
from .wicket_break import observe, select_event, uprights, same_play


def crease_lines(frame, box):
    """Find long painted ridges, in x = u + slope * (y - base) form."""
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
            options.append((score, u, (x2-x1)/(y2-y1)))
    if options:
        score, centre, slope = max(options)
        return [(u, m) for s, u, m in options
                if s >= score-.65 and abs(u-centre) < .15*h and abs(m-slope) < .12]
    return []


def crease_centre(frame, box):
    lines = crease_lines(frame, box)
    if lines:
        return [round(float(np.median([u for u, _ in lines]))), min(len(frame)-1, box[1]+box[3])]


def scan(cap, args):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < np.inf:
        raise ValueError("Missing source frame rate")
    manual = args.break_frame
    mode = getattr(args, "wicket_mode", "auto")
    history = deque(maxlen=4)
    models = WicketModels(args)
    window = deque(maxlen=4)
    motion = deque(maxlen=3)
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
            if box is not None:
                x, y, w, h = box
                if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                    raise ValueError("Wicket box must be inside the source frame")
                box = list(box)
        if frame.shape[:2] != (height, width):
            raise ValueError("Frame size changed during review")
        # Keep source indices. Repeated pictures cannot corroborate a moving bail.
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
                boxes = [box] if box is not None else uprights(frame)
                observations = [obs for candidate in boxes
                                if (obs := observe(frame, candidate, mode)) is not None]
                history.append((i, observations))
                if window:
                    # Estimate once per distinct pair. Fixed boxes are in source coordinates.
                    transform = None if box is not None else _frame_motion([window[-1][1], frame])[1]
                    motion.append(transform)
                window.append((i, frame))
                hits.extend(models.proposals(history, dict(window), mode, box is not None, motion))
            elif i == manual and box is None:
                box = max(uprights(frame), key=lambda b: b[3], default=None)
        i += 1
    if not i:
        raise ValueError("No decodable video frames")
    info = dict(total_frames=i, nominal_fps=fps, duplicates=i-len(distinct), width=width, height=height)
    if mode == "auto":
        # A bail or light cue takes priority over inferred plastic contact on the same play.
        hits = [hit for hit in hits if hit["cue"] != "ball_contact" or not any(
            other["cue"] != "ball_contact" and abs(other["frame"]-hit["frame"]) <= max(1, .1*fps)
            and same_play(hit, other) for other in hits)]
    detector = models.path.name if models.stumps is not None else None
    event = select_event(hits, fps)
    if manual is None and event is None:
        reason = "Multiple possible wicket events" if hits else "No clear wicket event"
        if mode == "contact" and not models.contact_available:
            reason = "Ball contact requires local stump and ball models"
        return info, dict(status="unavailable", decision=None, frame=None, stump_model=detector,
                          candidates=[hit["frame"] for hit in hits], evidence=hits,
                          reasons=[reason + ". Select --break-frame for manual review."])
    if manual is None:
        index, box = event["frame"], event["box"]
    else:
        index = manual
        if not 0 <= index < i:
            raise ValueError(f"Break frame must be in 0..{i-1}")
    if args.crease_point is not None:
        x, y = args.crease_point
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Crease point must be inside the source frame")
    pos = distinct.index(index)
    steps = distinct[max(0, pos-4):pos+5]
    # Source time is the video clock, including repeats, never a physical margin.
    slow = [j for j in distinct if index-.60*fps <= j <= index+.20*fps]
    call = {"out":"OUT", "not-out":"NOT OUT"}.get(args.runout_decision)
    reasons = [] if call else ["Confirm a fair break and the runner's grounding."]
    if manual is None and detector is None:
        reasons.append("Stump model missing. Timing is based on appearance only.")
    return info, dict(status="reviewed" if call else "candidate", decision=call,
                      reasons=reasons,
                      frame=index, video_time_s=index/fps, cue="manual" if manual is not None else event["cue"],
                      evidence=hits, stump_model=detector, decision_source="reviewer" if call else None,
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
                      review_inputs=dict(wicket_mode=getattr(args, "wicket_mode", "auto"),
                                         break_frame=args.break_frame, wicket_box=args.wicket_box,
                                         crease_point=args.crease_point, decision=args.runout_decision))
        index = review["frame"]
        if index is not None:
            selected = set(review["step_frames"])
            if not args.check:
                selected.update(review["slow_frames"])
            frames = read_frames(video, selected)
            if review["crease_point"] is None and review["wicket_box"] is not None:
                review["crease_point"] = crease_centre(frames[index], review["wicket_box"])
            if review["cue"] != "manual" and review["stump_model"]:
                from .runout_decision import estimate
                estimate(frames, review, crease_lines)
            if not args.check:
                from .runout_replay import render
                review["replay"] = render(frames, review, info, directory, prefix, args.width)
        path = directory / f"{prefix}_runout_bundle.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        result["bundle"] = str(path)
        print("[Run out]", review["status"].upper(), review["decision"] or "INCONCLUSIVE",
              "frame", index, *review["reasons"])
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as exc:
        result["error"] = str(exc)
        print("[Run out] ERROR", exc)
    return result


def exit_code(result):
    if "error" in result:
        return 1
    return 2 if result["reviews"]["runout"]["status"] == "unavailable" else 0
