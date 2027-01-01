"""Supplementary visual evidence near the striker in a fixed bowler-end shot.

Measurements are in the original image. Neither a deflection nor the absence
of one establishes bat contact. Keep them separate from the keeper decision.
"""
from math import atan2, degrees, hypot

import cv2
import numpy as np

from .contact import anatomy
from .ball_input import ball_crop


def _striker(image, pose, layout):
    x, y, h = layout[:3]
    left, top = max(0, round(x-.88*h)), max(0, round(y-1.3*h))
    tile = image[top:round(y+.43*h), left:round(x+.88*h)]
    result = pose.predict(tile, imgsz=512, conf=.35, verbose=False)[0]
    matches = []
    for box, joints in zip(result.boxes.xyxy.tolist(), result.keypoints.data.tolist()):
        a, b, c, d = box
        if not .6*h < d-b < 1.35*h or hypot((a+c)/2+left-x, d+top-y) > .38*h:
            continue
        points = np.array(joints)
        points[:, :2] += [left, top]
        hands = points[9:11]
        hands = hands[hands[:, 2] >= .55]
        if len(hands):
            matches.append(dict(keypoints=points[:, :2], keypoint_conf=points[:, 2],
                                batter_box=box, wrist=hands[:, :2].mean(axis=0)))
    return matches[0] if len(matches) == 1 else None


def _background(gray, reference, layout):
    """Reject camera motion using features away from the striker and score strip."""
    x, y, h = layout[:3]
    scale = min(1., 720/gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if not reference:
        mask = np.full_like(small, 255)
        mask[round(.83*len(mask)):] = 0
        cv2.rectangle(mask, (round((x-h)*scale), 0), (round((x+h)*scale),
                      round((y+.5*h)*scale)), 0, -1)
        points = cv2.goodFeaturesToTrack(small, 150, .006, 10, mask=mask)
        reference.extend([small, points])
        return 0.
    base, points = reference
    if points is None:
        return None
    moved, ok, err = cv2.calcOpticalFlowPyrLK(base, small, points, None)
    good = (ok[:, 0] == 1) & (err[:, 0] < 10)
    if good.sum() < 8:
        return None
    shifts = (moved-points)[good, 0]/scale
    return float(np.median(np.linalg.norm(shifts, axis=1)))


def _match(gray, template, last, h, dt):
    """Recover a few blurred ball candidates for zoom only, using a fixed patch."""
    x, y = last
    radius = len(template)//2
    reach = round(h*(.035+4*dt))+radius
    l, t = max(0, x-reach), max(0, y-reach)
    patch = gray[t:y+reach+1, l:x+reach+1]
    if min(patch.shape) < len(template):
        return None
    scores = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a, b) = cv2.minMaxLoc(scores)
    if score >= .80:
        return [l+a+radius, t+b+radius]


def _measure(images, layout, path, fps, pose, ball, ball_input):
    x, y, h = layout[:3]
    left, top = max(0, round(x-.83*h)), max(0, round(y-1.28*h))
    anchors = {i: (a,b) for i,a,b in path}
    cue = path[-1][0]
    background = []
    measurements = []
    last = template = last_detection = None
    for i, window in images:
        image = window[1]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        shift = _background(gray, background, layout)
        player = _striker(image, pose, layout) if abs(i-cue) <= .2*fps else None
        tile = ball_crop(window, 1, (left, top, round(x+.83*h), round(y+.38*h)), ball_input)
        boxes = ball.predict(tile, imgsz=480, conf=.2, verbose=False)[0].boxes
        choices = []
        for (u,v,w,k), score in zip(boxes.xywh.tolist(), boxes.conf.tolist()):
            a,b = round(left+u), round(top+v)
            if not .012*h < max(w,k) < .105*h:
                continue
            if last is None and i not in anchors:
                continue
            if i in anchors and hypot(a-anchors[i][0], b-anchors[i][1]) > .06*h:
                continue
            if last is not None:
                j,p,q = last
                dt = (i-j)/fps
                if dt > .1 or hypot(a-p,b-q) > h*(.045+6*dt):
                    continue
            choices.append((a,b,round(score,3),round(max(w,k))))
        row = dict(frame=i, shift_px=None if shift is None else round(shift,2))
        if player:
            row["wrist"] = player["wrist"].round().astype(int).tolist()
        if len(choices) == 1:
            a,b,score,size = choices[0]
            row.update(ball=[a,b], confidence=score)
            last_detection = i
            radius = max(4, round(.55*size))
            template = gray[b-radius:b+radius+1, a-radius:a+radius+1].copy()
            if template.shape != (radius*2+1,)*2 or template.std() < 12:
                template = None
            if player:
                cues = anatomy(image, player, np.array([a,b]), size)
                row["blade_near"] = cues.get("bat_near")
                row["pad_near"] = cues.get("pad_near")
        elif (not choices and template is not None and i-last_detection <= .13*fps
              and i-last[0] <= .08*fps):
            match = _match(gray, template, last[1:], h, (i-last[0])/fps)
            if match:
                row["patch_candidate"] = match
        position = row.get("ball") or row.get("patch_candidate")
        if position:
            last = (i,*position)
        measurements.append(row)
    return measurements


def bat_zoom(rows, path, layout, fps):
    """Frame a stable lens around the ball and the area below the wrists."""
    x, y, h = layout[:3]
    cue = path[-1][0]
    wrists = [r["wrist"] for r in rows if "wrist" in r and abs(r["frame"]-cue) <= .15*fps]
    grip = np.median(wrists, axis=0) if wrists else np.array([x, y-.58*h])
    target = grip + [0., .16*h]
    candidates = [(i,a,b) for i,a,b in path if abs(i-cue) <= .25*fps]
    detected = [(r["frame"], *r["ball"]) for r in rows if "ball" in r
                and abs(r["frame"]-cue) <= .25*fps]
    blade = [(r["frame"], *r["ball"]) for r in rows
             if r.get("blade_near") and "ball" in r and not r.get("pad_near")]
    focus, a,b = min(blade or detected or candidates,
                     key=lambda p: hypot(p[1]-target[0], p[2]-target[1]))
    center = np.array([a,b]) + np.clip((target-[a,b])*.45, -.10*h, .10*h)
    window = [focus+round(sec*fps) for sec in (-.24, -.08, .22, .43)]
    # Keep nearby patch matches inside the lens without moving the lens
    # between frames or counting them as deflection measurements.
    for row in rows:
        if "patch_candidate" in row and focus < row["frame"] <= window[2]:
            delta = row["patch_candidate"]-center
            distance = np.linalg.norm(delta)
            if .20*h < distance < .34*h:
                center += delta*(1-.20*h/distance)
    return dict(frame=focus, center_px=center.round().astype(int).tolist(),
                diameter_px=round(1.04*h), factor=2., window=window,
                basis="blade_candidate" if blade else "ball_and_wrists" if wrists else "ball_and_stance")


def deflection(rows, focus, h, fps):
    """Compare incoming and departing image directions using measured points.

    Use distance along the incoming line as the independent variable, so a
    speed change alone cannot masquerade as a change of direction.
    """
    points = []
    for row in rows:
        i = row["frame"]
        if "ball" not in row or abs(i-focus) > .25*fps:
            continue
        x,y = row["ball"]
        if points and hypot(x-points[-1][1], y-points[-1][2]) < max(1.5,.006*h):
            continue
        points.append((i,x,y))
    before = [p for p in points if p[0] <= focus][-6:]
    after = [p for p in points if p[0] > focus][:5]
    result = dict(status="inconclusive", incoming_frames=[p[0] for p in before],
                  departing_frames=[p[0] for p in after])
    if len(before) < 4:
        return dict(result, reason="Fewer than four distinct ball detections on approach.")
    if len(after) < 3:
        return dict(result, reason="Fewer than three distinct ball detections after the estimated bat passage.")
    sample = np.array(before+after)
    if before[-1][0] != focus or np.max(np.diff(sample[:,0])) > max(1,.085*fps):
        return dict(result, reason="Gap in the ball track at passage.")
    shifts = [r["shift_px"] for r in rows if before[0][0] <= r["frame"] <= after[-1][0]]
    if None in shifts or max(shifts) > max(2.,.01*h):
        return dict(result, reason="Cannot verify a stable camera.")
    n = len(before)
    xy = sample[:,1:].astype(float)
    xy -= xy[n-1].copy()
    direction = -xy[0]
    length = np.linalg.norm(direction)
    if length < .17*h or direction[1] >= 0:
        return dict(result, reason="Approach too short or includes a bounce.")
    u,v = direction/length
    along, across = (xy @ np.array([[u,-v],[v,u]])).T
    if np.any(np.diff(along) <= 0) or along[-1] < .12*h:
        return dict(result, reason="Track reverses or departure too short.")
    # Compare a continuous two-line fit against smooth curvature of equal complexity.
    hinge = np.maximum(along, 0)
    base = np.column_stack([np.ones_like(along), along])
    design = np.column_stack([base, hinge])
    fit = np.linalg.lstsq(design, across, rcond=None)[0]
    smooth = np.column_stack([base, along**2])
    smooth_fit = np.linalg.lstsq(smooth, across, rcond=None)[0]
    residual = float(np.sqrt(np.mean((across-design@fit)**2)))
    curve_error = float(np.sqrt(np.mean((across-smooth@smooth_fit)**2)))
    noise = max(1., .006*h, residual)
    angle = degrees(atan2(fit[1]+fit[2],1)-atan2(fit[1],1))
    offset = abs(fit[2]*along[-1])
    result.update(angle_deg=round(float(angle),2), deviation_px=round(float(offset),2),
                  fit_error_px=round(residual,2), smooth_error_px=round(curve_error,2))
    if residual > max(2.,.012*h):
        return dict(result, reason="Ball positions are too scattered.")
    if offset < 3*noise:
        return dict(result, status="no_clear_change", reason="Deviation within tracking uncertainty.")
    if abs(angle) < 4:
        return dict(result, status="no_clear_change", reason="Small image-plane direction change.")
    if curve_error < residual+.45*noise:
        return dict(result, reason="Smooth curvature also explains the observations.")
    return dict(result, status="direction_change", reason="Visible change in image direction near passage.")


def analyse(images, layout, path, fps, pose, ball, ball_input="rgb"):
    rows = _measure(images, layout, path, fps, pose, ball, ball_input)
    zoom = bat_zoom(rows, path, layout, fps)
    focus = zoom["frame"]
    change = deflection(rows, focus, layout[2], fps)
    near = [row for row in rows if abs(row["frame"]-focus) <= .08*fps]
    evidence = "no_clear_deflection" if change["status"] == "no_clear_change" else "inconclusive"
    if change["status"] == "direction_change":
        if any(row.get("pad_near") for row in near):
            evidence = "possible_pad_contact"
        elif any(row.get("blade_near") and row.get("pad_near") is False for row in near):
            evidence = "possible_edge"
        else:
            evidence = "unattributed_deflection"
    return dict(bat_zoom=zoom, visual_edge=dict(assessment=evidence, deflection=change, observations=rows))
