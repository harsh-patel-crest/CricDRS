"""Image-space association and bounded zoom searches, independent of the 3D verdict."""
import numpy as np

from .flight_recovery import _search, _xy, continuous
from .physics_drs import DETECTOR_SOURCES
from .visual_flight import visual_flight


def record_visual(track, report):
    lead, post = track["incoming"], track["outgoing"]
    if not lead:
        return
    count = len(post)
    status = ("incoming only" if not count else "partial rebound" if count == 1 else
              "tentative rebound" if count == 2 else "observed rebound")
    turn = track.get("bounce_frame")
    report["visual"] = dict(
        basis="2D only", status=status, incoming=len(lead), outgoing=count,
        bounce_frame=int(turn) if turn is not None else None,
        points=[dict(frame=int(p["frame"]), u=float(p["u"]), v=float(p["v"]),
                     source=p["source"], confidence=float(p["conf"])) for p in lead + post])


def zoom_turn(frames, cal, timing, first, perc, track, report, window=None):
    """Search around a low point and a possible rebound. Only detector hits can join."""
    lead = track["incoming"]
    if len(lead) < 5 or perc is None or cal.get("alignment_only"):
        return track
    t = timing["t_true"]
    low = lead[-1]
    k = low["frame"]
    start = lead[-3]
    dt = t[k] - t[start["frame"]]
    if dt <= 0 or not continuous(cal, start["frame"], k):
        return track
    speed = (_xy(low) - _xy(start)) / dt
    if speed[1] <= 0:
        return track
    size = float(np.clip(np.median([min(p.get("bw", 8), p.get("bh", 8))
                                   for p in lead[-3:]]), 4, 18))
    # Align both searches on source pixels. _search stacks the same ROI at t-1,t,t+1.
    enlarged = {f: list(row) for f, row in first.items()}
    searched = 0
    last = min(len(frames)-1, window[1]) if window else len(frames)-1
    for i in range(k+1, last+1):
        elapsed = float(t[i]-t[k])
        if elapsed > .28 or searched >= 8 or not continuous(cal, k, i):
            break
        if timing["is_dup"][i] or elapsed <= 0:
            continue
        searched += 1
        centers = [_xy(low) + elapsed*speed*[.8, -.72],
                   _xy(low) + min(elapsed, .10)*speed*[.85, .8]]
        for j, center in enumerate(centers):
            if j and np.linalg.norm(center-centers[0]) < max(36., 5*size):
                continue
            if not (0 <= center[0] < cal["W"] and 0 <= center[1] < cal["H"]):
                continue
            hits = _search(frames, cal, timing, perc, i, center, size, report, refine=bool(j))
            for p in hits:
                if p["source"] not in DETECTOR_SOURCES or p["conf"] < .08:
                    continue
                row = enlarged.setdefault(i, [])
                if all(np.linalg.norm(_xy(p)-_xy(q)) > .5*size for q in row):
                    row.append(p)
    report["visual_zoom_frames"] = searched
    if not searched:
        return track
    revised = visual_flight(enlarged, timing)
    # A different moving object must not displace the original approach.
    original = {p["frame"]: _xy(p) for p in lead}
    shared = sum(p["frame"] in original and np.linalg.norm(original[p["frame"]]-_xy(p)) <= 5
                 for p in revised["incoming"])
    if shared < .75*len(lead) or len(revised["outgoing"]) < len(track["outgoing"]):
        return track
    if len(revised["incoming"])+len(revised["outgoing"]) <= len(lead)+len(track["outgoing"]):
        return track
    record_visual(revised, report)
    return revised
