"""Estimate the time and framing of a striker close-up, never the contact type."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np

from .inference import InferenceDevice, YoloDetector
from .ball_input import stack_ball_frames

from .bundle import check_bundle
from .lens import source_pixels
from .metrology import StumpMetrology, STUMP_HEIGHT, DEFAULT_PITCH_LENGTH, _frame_motion
from .creases import detect_ends, HALF_WIDTH
from .zoom_motion import pitch_blobs, swing_window


@dataclass
class Target:
    frame: int
    centers: np.ndarray
    method: str
    partial_approach: bool = False
    wicket_heights: np.ndarray | None = None


def from_bundle(path, video, width, height, fps, count):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    check_bundle(data, video)
    cal, drs = data["calibration"], data["drs"]
    if (width, height) != (cal["W"], cal["H"]) or abs(fps-data["timing"]["nominal_fps"]) > .05:
        raise ValueError("Bundle dimensions or frame rate differ from this video")
    from .replay_review import replay_review
    review = replay_review(drs,cal)
    f = review.frame
    if not 0 <= f < count:
        raise ValueError("The video ends before the saved zoom time")
    # Centre between the striker's wicket and the impact line. Keep the bat
    # and both pads in frame even when the estimated ball is wide.
    L = cal["pitch_length_m"]
    x = float(np.clip(review.marker[0] if review.marker is not None else drs["r_impact"][0], -.55, .55))
    pts = np.array([[0., L, .78], [x, L-1., .65]])
    centers = []
    for i in range(count):
        j = min(i, len(cal["rvecs"])-1, len(cal["tvecs"])-1)
        xy = cv2.projectPoints(pts, np.array(cal["rvecs"][j], float),
                               np.array(cal["tvecs"][j], float),
                               np.array(cal["K"], float), np.array(cal["dist"], float))[0]
        centers.append(source_pixels(xy.reshape(-1, 2),cal.get("lens"),width,height).mean(axis=0))
    return Target(f, smooth(centers, fps), "saved analysis")


def smooth(points, fps):
    """A symmetric filter removes detector jitter without adding tracking lag."""
    p = np.asarray(points, dtype=float)
    radius = max(1, round(fps * .065))
    weights = np.hanning(2 * radius + 3)[1:-1]
    weights /= weights.sum()
    return np.column_stack([np.convolve(np.pad(v, radius, mode="edge"), weights, mode="valid")
                            for v in p.T])


def find_model(explicit, name, video, directory=None):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError(f"Missing model {path}")
        return path
    if directory:
        path = Path(directory)/name
        return path if path.is_file() else None
    project = Path(__file__).resolve().parents[1]
    for base in (Path.cwd(), project, project.parent, video.parent, video.parent.parent):
        for folder in ("downloads", "models"):
            p = base / folder / name
            if p.is_file():
                return p
    return None


def read_frames(video):
    cap = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def follow_wicket(video, count, width, height, calibration, landmarks="auto", pitch_length=DEFAULT_PITCH_LENGTH,
                  batter_region=None):
    """Lock onto the far wicket before the swing, then transport it with background flow."""
    sample_ids = set(np.linspace(0, (count-1)*.58, min(count, 5)).round().astype(int))
    model = StumpMetrology(str(calibration)) if calibration else None
    if model:
        model.batter_region = batter_region
    small, anchors = [], []
    scale = min(1., 640 / max(width, height))
    for i, frame in enumerate(read_frames(video)):
        small.append(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        if model and i in sample_ids:
            p, conf = model.detect_keypoints(frame)
            base = np.median(p[:6:2], axis=0)
            top = np.median(p[1:6:2], axis=0)
            size = base[1] - top[1]
            if (np.median(conf[:6]) > .48 and .012*height < size < .17*height
                    and abs(base[0]-top[0]) < .45*size and .15*height < base[1] < .8*height):
                anchors.append((i, base, size))
    if len(small) != count:
        raise ValueError("Unexpected frame count while reading the input")
    transforms = [np.eye(3)]
    for m in _frame_motion(small)[1:]:
        delta = np.eye(3)
        if m is not None:
            delta[:2] = m
            delta[:2, 2] /= scale
        transforms.append(delta @ transforms[-1])
    transforms = np.array(transforms)
    if model and landmarks != "stumps" and (not anchors or landmarks == "creases"):
        # For a 2D lens, the batting-end bowling crease alone can locate the
        # wicket. This width-based scale is never used as a 3D measurement.
        candidates = []
        for i, frame in enumerate(read_frames(video)):
            if i > max(sample_ids):
                break
            if i not in sample_ids:
                continue
            corners = detect_ends(frame,pitch_length).get(True)
            if corners is None:
                continue
            left,right = corners[2:]
            base = (left+right)/2
            size = np.linalg.norm(right-left)*STUMP_HEIGHT/(2*HALF_WIDTH)
            if .012*height < size < .20*height and .1*height < base[1] < .7*height:
                candidates.append((i,base,size))
        if len(candidates) >= 3:
            origins = np.array([np.linalg.solve(transforms[i],np.r_[pt,1.])[:2]
                                for i,pt,_ in candidates])
            median = np.median(origins,axis=0)
            scale0 = np.median([s for _,_,s in candidates])
            consistent = [row for row,pt in zip(candidates,origins)
                          if np.linalg.norm(pt-median) < .12*scale0 and abs(row[2]/scale0-1) < .12]
            if len(consistent) >= 3:
                anchors = consistent
                print("[Zoom] Framing from the batting crease")
    if anchors:
        origin = np.median([np.linalg.solve(transforms[i], np.r_[pt, 1.])
                            for i, pt, _ in anchors], axis=0)
        size = np.median([s / np.linalg.norm(transforms[i, :2, 0]) for i, _, s in anchors])
    else:
        size = .045*height
        origin = np.array([.5*width, .48*height+size, 1.])
    bases = (transforms @ origin)[:, :2]
    sizes = size * np.linalg.norm(transforms[:, :2, 0], axis=1)
    return bases, sizes, bool(anchors)


def crop_at(frame, base, size, pixels):
    """Map a small region at the batting end into fixed wicket-relative coordinates."""
    # The far wicket base is at (0.5, 0.70) of a square five stump heights wide.
    unit = pixels / 5
    a = size / unit
    mat = np.array([[a, 0., base[0]-2.5*size], [0., a, base[1]-3.5*size]])
    return cv2.warpAffine(frame, mat, (pixels, pixels),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def collect(video, bases, sizes, fps, weights, runtime=None, ball_input="rgb"):
    """Use the existing ball checkpoint on small stabilized crops, at up to 30 Hz."""
    step = max(1, round(fps/30))
    model = None
    if weights:
        model = YoloDetector(str(weights), runtime or InferenceDevice(), "zoom ball")
    rows, motion = [], np.zeros(len(bases))
    batch, ids = [], []
    prev = None

    def flush():
        if not batch:
            return
        names = model.names
        classes = [32] if names.get(32) == "sports ball" else None
        results = model.predict(batch, imgsz=320, conf=.045, verbose=False,
                                classes=classes, max_det=6)
        for j, result in zip(ids, results):
            for x, y, right, bottom, conf, _ in result.boxes.data.cpu().numpy():
                # Ultralytics returns left, top, right, bottom, score, class.
                dx, dy = right-x, bottom-y
                if 2 <= max(dx, dy) <= 25 and max(dx, dy) < 3*min(dx, dy):
                    rows.append((j, float((x+right)/128 - 2.5), float((y+bottom)/128 - 3.5), float(conf)))
        batch.clear()
        ids.clear()

    stream = iter(read_frames(video))
    current = next(stream, None)
    previous = None
    i = 0
    while current is not None:
        following = next(stream, None)
        base, size = bases[i], sizes[i]
        if not (0 <= base[0] < current.shape[1] and 0 < base[1] < current.shape[0]):
            prev = None
            previous, current, i = current, following, i + 1
            continue
        patch = crop_at(current, base, size, 320)
        gray = cv2.cvtColor(patch[78:245, 98:222], cv2.COLOR_BGR2GRAY)
        if prev is not None:
            motion[i] = np.mean(cv2.absdiff(gray, prev) > 28)
        prev = gray
        if model and i % step == 0:
            ids.append(i)
            if ball_input == "3frame":
                before = previous if previous is not None else current
                after = following if following is not None else current
                batch.append(stack_ball_frames(
                    crop_at(before, base, size, 320),
                    patch,
                    crop_at(after, base, size, 320),
                ))
            else:
                batch.append(patch)
            if len(batch) == 4:
                flush()
        previous, current, i = current, following, i + 1
    flush()
    return rows, motion


def approach(rows, motion, fps):
    """Find a descending approach and estimate pad arrival in wicket-height units.

    Image Y increases downward. Require multiple different frames and genuine
    displacement, so a bright stationary shoe cannot trigger a replay by itself.
    """
    chains = []
    best, score = None, 0.
    for row in sorted(rows):
        i, x, y, confidence = row
        path = [row]
        for chain in reversed(chains):
            j, u, v, _ = chain[-1]
            dt = (i-j)/fps
            if dt > .115:
                break
            if dt <= 0 or not 1.1*dt < y-v < 25*dt or abs(x-u) > 14*dt+.08:
                continue
            if len(chain) > 1:
                k, ex, ey, _ = chain[-2]
                ratio = (i-j)/(j-k)
                error = np.hypot(x-u-(u-ex)*ratio, y-v-(v-ey)*ratio)
                if error > .10 + 3.5*dt:
                    continue
            if len(chain)+1 > len(path):
                path = chain + [row]
        chains.append(path)
        if (len(path) < 4 or y-path[0][2] < .85 or abs(x) > 1.5
                or y < -1.25 or path[0][2] > -.8):
            continue
        support = sum(c for _, _, _, c in path)
        if support < .65:
            continue
        merit = len(path) + support + min(1., y-path[0][2])
        if merit > score:
            score, best = merit, path
    if best is None:
        return None

    last, x, y, _ = best[-1]
    # If the ball bounced well in front of the batter, look for a sustained
    # return towards the foot of the wicket before the direction changes again.
    returning = []
    for j, u, v, c in sorted(rows):
        if not last < j <= last+.65*fps or c < .16:
            continue
        i0, x0, y0 = returning[-1] if returning else (last, x, y)
        dt = (j-i0)/fps
        if dt <= 0 or dt > .14 or abs(u-x0) > 9*dt+.06:
            continue
        if v < y0-.008 and y0-v < 14*dt:
            returning.append((j, u, v))
        elif returning and v > y0+.06:
            break
    if len(returning) >= 3 and returning[-1][2] < .4 and abs(returning[-1][1]) < .95:
        return returning[-1][0], "ball approaching pads"

    # Partial flight under occlusion. Restrict the search for swing motion to
    # a short period after the observed approach. Never infer a bat/pad verdict.
    j, _, v, _ = best[-min(4, len(best))]
    downward = (y-v)*fps/(last-j)
    time_to_feet = np.clip((.35-y)/downward, 0., .24)
    arrival = last + (time_to_feet+.13)*fps
    if arrival > len(motion)-1+.12*fps:
        return None
    activity = smooth(motion[:, None], fps)[:, 0]
    frames = np.arange(len(motion))
    proximity = np.exp(-.5*((frames-arrival)/(.095*fps))**2)
    local = activity * proximity
    frame = int(np.argmax(local)) if local.max() > .008 else min(round(arrival), len(motion)-1)
    return frame, "ball approach and estimated arrival"


def pose_offset(video, weights, focus, bases, sizes, fps, runtime=None):
    """Refine the horizontal and vertical offset from the far wicket with lower-body keypoints."""
    model = YoloDetector(str(weights), runtime or InferenceDevice(), "zoom pose")
    ids = {focus, max(0, focus-round(.12*fps)), min(len(bases)-1, focus+round(.08*fps))}
    offsets = []
    for i, frame in enumerate(read_frames(video)):
        if i > max(ids):
            break
        if i not in ids:
            continue
        patch = crop_at(frame, bases[i], sizes[i], 320)
        result = model.predict(patch, imgsz=320, conf=.18, verbose=False)[0]
        if result.keypoints is None:
            continue
        options = []
        for points in result.keypoints.data.cpu().numpy():
            legs = points[11:17]
            if len(legs) != 6 or legs.shape[1] < 3:
                continue
            valid = legs[:, 2] > .25
            if valid.sum() < 2:
                continue
            center = np.median(legs[valid,:2], axis=0)/64 - [2.5, 3.5]
            # Use the hips, knees and ankles to place the bat and feet just
            # below the lens centre. Prefer the player in front of the wicket.
            x, y = center
            if abs(x) < .95 and -1.7 < y < .35:
                cost = abs(x) + .45*abs(y+.45)
                options.append((cost, x, y))
        if options:
            _, x, y = min(options)
            offsets.append([x, y-.25])
    if not offsets:
        return np.array([0., -.95])
    return np.clip(np.median(offsets, axis=0), [-.65, -1.2], [.65, -.55])


def elevated_approach(rows, fps, count):
    """In elevated views the ball can stay below the wicket base until arrival.

    Require a visible turn and a sustained approach. Used only for lens timing.
    """
    track = {}
    for i,x,y,c in rows:
        if c >= .18 and abs(x) <= 1.7 and -.2 <= y <= 1.48:
            if i not in track or c > track[i][2]:
                track[i] = (x,y,c)
    ids = sorted(track)
    for j in range(3,len(ids)-2):
        seq = ids[j-3:j+3]
        dt = np.diff(seq)/fps
        x,y,_ = np.array([track[i] for i in seq]).T
        if (max(dt) > .085 or y[3] < .6 or y[3]-y[0] < .15
                or min(np.diff(y[:4])) < 0 or max(np.diff(y[3:])) >= -.04
                or y[3]-y[5] < .35 or abs(x[5]) > .55
                or max(np.abs(np.diff(x)/dt)) > 7.):
            continue
        speed = (y[3]-y[5])/(seq[5]-seq[3])
        delay = max(0., (y[5]-.18)/speed)
        target = round(seq[5]+delay)
        if delay/fps <= .12 and target < count:
            return target, "estimated arrival from elevated-view approach"
    return None


def detect(video, count, width, height, fps, calibration, ball, pose,
           force=False, manual=None, center=None, landmarks="auto", pitch_length=DEFAULT_PITCH_LENGTH,
           device="auto", ball_input="rgb", delivery_window=None, batter_region=None):
    # Older callers passed the delivery window and batter region directly after device.
    if isinstance(ball_input, dict) or ball_input is None:
        if batter_region is None:
            batter_region = delivery_window
        delivery_window, ball_input = ball_input, "rgb"
    if manual is not None and center is not None:
        return Target(manual, np.tile(center, (count, 1)), "manual time and centre")
    if manual is None and not force and not (calibration and ball):
        raise ValueError("Automatic timing needs calibration.tflite and a ball checkpoint. "
                         "Use --model-dir or supply --impact-frame.")
    needs_model = (manual is None and not force) or (center is None and pose)
    runtime = InferenceDevice(device) if needs_model else None
    bases, sizes, locked = follow_wicket(video, count, width, height, calibration, landmarks, pitch_length,
                                         batter_region)
    partial = False
    if center is not None and not locked:
        bases[:] = np.array(center) + [0., np.median(sizes)]
    if manual is not None:
        impact, method = manual, "manual time"
    else:
        if not locked and not force:
            raise ValueError("Could not locate the striker's wicket. Use --force-zoom or manual controls.")
        # Forced mode skips expensive ball inference. Estimate timing from
        # stabilized swing activity when the caller explicitly requests a zoom.
        rows, motion = collect(video, bases, sizes, fps, None if force else ball, runtime,
                               ball_input=ball_input)
        if force:
            activity = smooth(motion[:, None], fps)[:, 0]
            impact = int(np.argmax(activity)) if activity.max() > .008 else count//2
            method = "forced, estimated from motion" if activity.max() > .008 else "forced, midpoint"
        else:
            if delivery_window:
                lo, hi = delivery_window["start"], delivery_window["end"]
                rows = [row for row in rows if lo <= row[0] <= hi]
                motion[:lo] = motion[hi+1:] = 0
            result = approach(rows, motion, fps)
            if result is None and locked:
                result = elevated_approach(rows,fps,count)
            if result is None and locked:
                rows = pitch_blobs(read_frames(video),bases,sizes)
                if delivery_window:
                    rows = [row for row in rows if lo <= row[0] <= hi]
                result = swing_window(rows,motion,fps)
                partial = result is not None
            if delivery_window and (result is None or not delivery_window["zoom_start"] <= result[0] <= hi):
                if "activity_frame" not in delivery_window:
                    raise ValueError("No supported zoom time within the incoming delivery")
                result = delivery_window["activity_frame"], "batting activity after tracked approach"
                partial = True
            if result is None:
                raise ValueError("No reliable incoming ball track. Try --force-zoom or --impact-frame.")
            impact, method = result
    if center is not None:
        centers = np.tile(center, (count, 1))
    else:
        offset = np.array([0., -.95])
        if pose:
            offset = pose_offset(video, pose, impact, bases, sizes, fps, runtime)
        centers = smooth(bases + sizes[:, None] * offset, fps)
        if not locked:
            method += ", approximate framing"
    return Target(impact, centers, method, partial_approach=partial,
                  wicket_heights=sizes if locked else None)
