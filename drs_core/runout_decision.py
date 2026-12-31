"""Conservative bat-led estimates for side views. Distances are image pixels."""
import cv2
import numpy as np


def blade(frame, box, lines):
    """Look for a single bright, elongated blade sloping down toward the wicket."""
    if len(lines) < 3:
        return
    x, y, w, h = box
    base = y+h
    line_x = round(float(np.median([u for u, _ in lines])))
    direction = 1 if x+w/2 > line_x else -1
    left = max(0, line_x-round((1.6 if direction == 1 else .55)*h))
    right = line_x+round((.55 if direction == 1 else 1.6)*h)
    top = max(0, base-round(.65*h))
    gray = cv2.cvtColor(frame[top:base+round(.45*h), left:right], cv2.COLOR_BGR2GRAY)
    size = max(1, round(.01*h) | 1)
    mask = cv2.morphologyEx(np.uint8(gray > 185), cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for j, (_, _, width, height, area) in enumerate(stats[1:].tolist(), 1):
        if not (.25*h <= width <= 1.45*h and .05*h <= height <= .65*h
                and width > 1.35*height and .006*h*h < area < .16*h*h):
            continue
        ys, xs = np.where(labels == j)
        if direction*np.corrcoef(xs, ys)[0, 1] < .72:
            continue
        toe = int(xs.max() if direction > 0 else xs.min())
        row = int(ys[np.abs(xs-toe) <= .04*h].max())
        if not -.36*h <= top+row-base <= .24*h:
            continue
        # A dark band under the toe gives a second possible ground row when
        # perspective puts an airborne blade over the painted line.
        radius = max(2, round(.07*h))
        patch = gray[row:row+round(.18*h), toe-radius:toe+radius]
        if patch.shape != (round(.18*h), 2*radius):
            continue
        profile = patch.mean(axis=1)
        depth = int(profile.argmin())
        if profile[0]-profile[depth] < 18 or depth > .15*h:
            continue
        def margin(v):
            edges = [direction*(u+m*(v-base)) for u, m in lines]
            return round(float(direction*(left+toe)-np.percentile(edges, 90)), 1)

        candidates.append(dict(toe=[left+toe, top+row], direction=direction,
                               shadow_offset_px=depth, toe_margin_px=margin(top+row),
                               ground_margin_px=margin(top+row+depth)))
    if len(candidates) == 1:
        return candidates[0]


def bat_call(track, height):
    """Positive margins point into the ground. Withhold close or inconsistent calls."""
    if len(track) != 3 or len({p["direction"] for p in track}) != 1:
        return
    a, b, c = track
    for prev, cur in ((a, b), (b, c)):
        dx = cur["direction"]*(cur["toe"][0]-prev["toe"][0])
        if not 0 < dx < .45*height or abs(cur["toe"][1]-prev["toe"][1]) > .16*height:
            return
    tolerance = max(4, .04*height)
    if (all(p["toe_margin_px"] < 0 and p["ground_margin_px"] < -tolerance for p in track)
            and a["ground_margin_px"] < b["ground_margin_px"] < c["ground_margin_px"]):
        return "OUT"
    if all(min(p["ground_margin_px"], p["toe_margin_px"]) > tolerance
           and p["shadow_offset_px"] <= .035*height for p in (b, c)):
        return "NOT OUT"


def estimate(frames, review, crease_lines):
    if review["cue"] == "led_onset" and not any(
            hit["cue"] == "bail_gap" for hit in review["evidence"]):
        review["reasons"] = ["Light detected without supporting bail separation."]
        return
    box = review["wicket_box"]
    steps = review["step_frames"]
    pos = steps.index(review["frame"])
    track = []
    for index in steps[max(0, pos-2):pos+1]:
        observation = blade(frames[index], box, crease_lines(frames[index], box))
        if observation:
            track.append(dict(frame=index, **observation))
    review["bat_track"] = track
    call = bat_call(track, box[3])
    if call:
        review.update(decision=call, status="estimated", decision_source="bat_position",
                      reasons=["Assumes a fair wicket event and a leading held bat. "
                               "Verify grounding, earlier contact and the runner's body."])
    else:
        review["reasons"] = ["Insufficient evidence of bat position or grounding for a call."]
