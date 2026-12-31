"""Locate one bowler-to-batter approach without turning bat motion into contact."""
import cv2
import numpy as np

from .metrology import STUMP_HEIGHT
from .physics_drs import DETECTOR_SOURCES


def approach_window(rows, motion, times):
    """Find a sustained descent toward the wicket followed by local batting activity.

    Rows use wicket heights relative to its base. A short, low arc alone (for
    example a ball returning off a side net) cannot establish a delivery.
    """
    paths = []
    choices = []
    for i, x, y, conf in sorted(rows):
        best = [(i, x, y, conf)]
        for path in reversed(paths):
            j, u, v, _ = path[-1]
            dt = times[i]-times[j]
            if dt > .105:
                break
            if dt <= 0 or not .65*dt < y-v < 32*dt or abs(x-u) > .12+20*dt:
                continue
            if len(path) > 1:
                k, a, b, _ = path[-2]
                ratio = dt/(times[j]-times[k])
                if np.hypot(x-u-(u-a)*ratio, y-v-(v-b)*ratio) > .14+4*dt:
                    continue
            if len(path) >= len(best):
                best = path+[(i, x, y, conf)]
        paths.append(best)
        first, sx, sy, _ = best[0]
        if (len(best) < 6 or times[i]-times[first] < .12 or sy > -1.1 or y-sy < 1.25
                or abs(x) > 1.65 or abs(x) > abs(sx)+.65 or not -.85 < y < 2.4
                or sum(row[3] for row in best) < .9):
            continue
        # Require independent evidence at the batting end. A stationary
        # batter or an ambiguous second delivery leaves the search unrestricted.
        ids = np.flatnonzero((times >= times[i]-.04) & (times <= times[i]+.42))
        if np.count_nonzero(motion[ids] > .025) < 2:
            continue
        peak = int(ids[np.argmax(motion[ids])])
        choices.append((len(best)+sum(row[3] for row in best), first, i, peak))
    if not choices:
        return None
    score, first, last, peak = max(choices)
    if any(s >= .75*score and abs(times[j]-times[last]) > .50 for s, _, j, _ in choices):
        return None
    lo = int(np.searchsorted(times, times[first]-.55))
    hi = int(np.searchsorted(times, max(times[last]+.36, times[peak]+.14), side="right")-1)
    return dict(start=lo, end=hi, approach_start=int(first), approach_end=int(last),
                activity_frame=peak, zoom_start=int(np.searchsorted(times, times[last]-.08)))


def locate(frames, cal, timing, candidates):
    from .zoom_detector import crop_at
    length = cal["pitch_length_m"]
    wicket = np.array([[0., length, 0.], [0., length, STUMP_HEIGHT]])
    rows, previous = [], None
    motion = np.zeros(len(frames))
    for i, frame in enumerate(frames):
        if not cal["valid_pose"][i] or i in cal.get("motion_breaks", ()):
            previous = None
            continue
        if timing["is_dup"][i]:
            continue
        base, top = cv2.projectPoints(wicket, cal["rvecs"][i], cal["tvecs"][i],
                                      cal["K"], cal["dist"])[0][:, 0]
        size = np.linalg.norm(base-top)
        if size < 10 or not (0 < base[0] < cal["W"] and 0 < base[1] < cal["H"]):
            previous = None
            continue
        crop = crop_at(frame, base, size, 160)
        gray = cv2.cvtColor(crop[39:122, 49:111], cv2.COLOR_BGR2GRAY)
        if previous is not None:
            motion[i] = np.mean(cv2.absdiff(gray, previous) > 28)
        previous = gray
        for p in candidates.get(i, ()):
            if p["source"] not in DETECTOR_SOURCES:
                continue
            x, y = (np.array([p["u"], p["v"]])-base)/size
            if abs(x) < 5 and -7 < y < 2.4:
                rows.append((i, x, y, p["conf"]))
    result = approach_window(rows, motion, timing["t_true"])
    if result and any(result["start"] < j <= result["end"] for j in cal.get("motion_breaks", ())):
        return None
    return result


def off_lane(points, cal):
    """A low trail entirely by the side net is inadequate for a delivery estimate."""
    length = cal["pitch_length_m"]
    wicket = np.array([[0., length, 0.], [0., length, STUMP_HEIGHT]])
    measured = 0
    for p in points:
        if p["source"] not in DETECTOR_SOURCES:
            continue
        i = p["frame"]
        base, top = cv2.projectPoints(wicket, cal["rvecs"][i], cal["tvecs"][i],
                                      cal["K"], cal["dist"])[0][:, 0]
        size = np.linalg.norm(base-top)
        if size < 10 or p["v"] < top[1] or abs(p["u"]-base[0]) <= 3*size:
            return False
        measured += 1
    return measured >= 5


def same_approach(path, times, report):
    """An independent retry may move the bounce, but cannot switch to a later ball."""
    if "incoming_span" not in report:
        return True
    start, end = report["incoming_span"]
    a, b = path[0]["frame"], path[-1]["frame"]
    return times[a] <= times[end]+.15 and times[b] >= times[start]-.15
