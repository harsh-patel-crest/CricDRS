"""Side-view wicket observations. All distances for matching are relative to shaft height."""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


@dataclass
class Observation:
    box: list
    light: float
    objects: list
    head: np.ndarray | None
    projected: bool = False


def uprights(frame):
    """Find vertical ridges of either contrast polarity in any colour channel."""
    height = frame.shape[0]
    scale = max(1, height / 540)
    small = frame
    if scale > 1:
        small = cv2.resize(frame, None, fx=1/scale, fy=1/scale, interpolation=cv2.INTER_AREA)
    rows = len(small)
    kernel = np.ones((1, max(9, int(.068*rows) | 1)), np.uint8)
    bright = cv2.morphologyEx(small, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, kernel)
    b, g, r = cv2.split(cv2.max(bright, dark))
    mask = np.uint8(cv2.max(cv2.max(b, g), r) > 34)
    vertical = np.ones((max(5, int(.049*rows) | 1), 1), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((int(.028*rows) | 1, 3), np.uint8))
    rods = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if (.08*rows < h < .82*rows and .019*h <= w < .40*h and area > .32*w*h
                and 0 < x < small.shape[1]-w and y > 0):
            rods.append((x, y, w, h))

    # In an oblique side view the three shafts may appear separately.
    while rods:
        x, y, w, h = rods.pop(0)
        for other in rods.copy():
            u, v, a, b = other
            left, right = min(x,u), max(x+w,u+a)
            if right-left < .40*h and abs(y-v) < .09*h and abs(y+h-v-b) < .10*h:
                rods.remove(other)
                top = min(y,v)
                x, y, w, h = left, top, right-left, max(y+h,v+b)-top
        yield [round(t*scale) for t in (x, y, w, h)]


def light_fraction(frame, box):
    x, y, w, h = box
    shaft = frame[y+h//6:y+max(1, int(.85*h)), x:x+w].astype(np.int16)
    b, g, r = cv2.split(shaft)
    lit = (r > 155) & (r > g+14) & ((b > 115) | (r > g+65))
    rows = lit.any(axis=1)
    indices = np.flatnonzero(rows)
    # A single red ball covering part of the shaft is not an LED strip.
    if not len(indices) or np.ptp(np.percentile(indices, [10, 90])) < .25*len(rows):
        return 0.
    return float(rows.mean())


def observe(frame, box, mode):
    """Estimate the local background on each row either side of the bail seat."""
    light = light_fraction(frame, box) if mode != "bails" else 0.
    obs = Observation(box, light, [], None)
    x, y, w, h = box
    cx = x + w//2
    side = round(.48*h)
    above = min(side, y)
    if (h < 32 or above < .16*h
            or cx < side or cx+side > frame.shape[1]):
        return obs
    patch = frame[y-above:y+int(.10*h), cx-side:cx+side]
    flanks = np.hstack([patch[:, :side//4], patch[:, -side//4:]])
    background = np.median(flanks, axis=1, keepdims=True).astype(np.int16)
    mask = np.uint8(np.abs(patch-background).max(axis=2) > 38)
    # A player or clutter across the seat can hide a flash and create a
    # spurious onset when they move clear. Require a readable baseline.
    if mask[max(0, above-side//2):above].mean() > .18:
        return None
    if mode == "led":
        return obs
    # Compare the outline immediately around the seat on neighbouring frames.
    radius = round(.23*h)
    head = mask[above-int(.065*h):, side-radius:side+radius]
    obs.head = cv2.resize(head.astype(np.float32), (46,16), interpolation=cv2.INTER_AREA)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2,2),np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for label, (u, v, a, b, area) in enumerate(stats[1:].tolist(), 1):
        # Ignore sub-resolution gaps caused by edge noise or compression.
        gap = above-v-b
        if (gap < max(1, .01*h) or u == 0 or v == 0 or u+a >= 2*side
                or area < max(5, h*h*.00048) or not .032*h <= max(a,b) <= .28*h
                or min(a,b) > .10*h):
            continue
        # A tumbling LED bail can look round end-on. Check the detached
        # component itself for a luminous core while the shaft is lit.
        glowing = False
        if light > .25:
            blue, green, red = cv2.split(patch[v:v+b, u:u+a])
            core = (red > 230) & (green > 130) & (blue < 210)
            glowing = np.count_nonzero(core & (labels[v:v+b, u:u+a] == label)) >= max(3, .06*area)
        obs.objects.append(((u+a/2-side)/h, (gap+b/2)/h, gap/h, max(a,b)/min(a,b), glowing))
    return obs


def same_wicket(a, b):
    x, y, w, h = a
    u, v, s, t = b
    return (.73*h <= t <= 1.37*h and abs(x+w/2-u-s/2) < .19*h
            and abs(y-v) < .18*h and abs(y+h-v-t) < .19*h)


def closest(box, observations):
    x, y, w, h = box

    def distance(obs):
        u, v, a, b = obs.box
        return abs(x+w/2-u-a/2) + abs(y-v) + abs(y+h-v-b)

    return min((obs for obs in observations if same_wicket(box, obs.box)),
               key=distance, default=None)


def separation(before, prior, current, after):
    """A new detached piece moves away from a changed wicket head over two pictures."""
    if not current.objects or not after.objects or prior.head is None or before.head is None:
        return False
    if any(abs(x) < .19 and y < .22 for obs in (before, prior) for x,y,*_ in obs.objects):
        return False
    # Require lost material at the seat. A passing object can add pixels
    # just above an intact bail, especially on a stationary camera.
    seated = np.minimum(before.head, prior.head)
    changed = np.maximum(seated-current.head, 0).mean() > .02
    # A flush bail may match the shaft colour and width. In that case a
    # downward shift of the top must also shorten the visible upright.
    _, y, _, h = prior.box
    _, top, _, height = current.box
    if not changed and not (top-y >= .015*h and height < .99*h):
        return False
    for x, y, gap, aspect, glowing in current.objects:
        if abs(x) > .21 or gap > .15:
            continue
        for u, v, next_gap, next_aspect, still_glowing in after.objects:
            if (next_gap > gap+.010 and hypot(u-x, v-y) < .30
                    and hypot(u,v) > hypot(x,y)+.012
                    and (max(aspect,next_aspect) >= 1.4 or (glowing and still_glowing))):
                return True
    return False


def project_box(box, matrix):
    """Carry an upright's centre and scale through a camera pan or zoom."""
    if matrix is None:
        return box
    x, y, w, h = box
    u, v = matrix @ (x+w/2, y+h/2, 1)
    scale = np.linalg.norm(matrix[:, 0])
    return [round(float(z)) for z in (u-scale*w/2, v-scale*h/2, scale*w, scale*h)]


def tracks(history, motion, impact_frame=None):
    """Associate adjacent sightings in each picture's coordinates, before model checks."""
    (_, early), (_, previous), (_, present), (_, later) = history
    back = cv2.invertAffineTransform(motion[0]) if motion[0] is not None else None
    for prior in previous:
        before = closest(project_box(prior.box, back), early)
        if before is None:
            continue
        predicted = project_box(prior.box, motion[1])
        current = closest(predicted, present)
        if current is None:
            # An illuminated or partly obscured shaft can lose its upright
            # outline. Measure the actual pixels inside the carried box.
            if impact_frame is None:
                continue
            x, y, w, h = predicted
            if min(x,y) < 0 or x+w > impact_frame.shape[1] or y+h > len(impact_frame):
                continue
            current = observe(impact_frame, predicted, "led")
            if current is None or current.light < .08:
                continue
            current.projected = True
        after = closest(project_box(current.box, motion[2]), later)
        if after is not None:
            yield before, prior, current, after


def cues(track, mode):
    before, prior, current, after = track
    baseline = max(before.light, prior.light)
    if (mode in ("auto", "led") and baseline < .26
            and min(current.light, after.light) >= baseline+.08):
        yield "led_onset"
    if mode in ("auto", "bails") and separation(before, prior, current, after):
        yield "bail_gap"


def same_play(first, second):
    """Compare at a common picture when the camera moved between cues."""
    boxes = {p["frame"]: p["box"] for p in first.get("track", [])}
    shared = [p for p in second.get("track", []) if p["frame"] in boxes]
    if shared:
        return all(same_wicket(boxes[p["frame"]], p["box"]) for p in shared)
    return same_wicket(first["box"], second["box"])


def select_event(hits, fps):
    """An LED onset and a nearby separation of the same wicket describe one play."""
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 2 and {hit["cue"] for hit in hits} == {"led_onset", "bail_gap"}:
        led, gap = sorted(hits, key=lambda hit: hit["cue"] != "led_onset")
        # A slow-motion source can hold the flash for several video frames.
        # Extend the window only with overlapping tracks and continuous light.
        linked = (led["confirmed_on"] in {p["frame"] for p in gap.get("track", [])}
                  and all(p["light"] >= .08 for p in gap["track"] if p["frame"] >= led["frame"]))
        if ((abs(led["frame"]-gap["frame"]) <= max(1, fps*.10)
             or (linked and 0 <= gap["frame"]-led["frame"] <= .3*fps))
                and same_play(led, gap)):
            return led
