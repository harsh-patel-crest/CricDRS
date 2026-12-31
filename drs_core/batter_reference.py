"""Wide-only pose measurements in the calibrated striker's crease plane."""
from dataclasses import dataclass
import cv2
import numpy as np

from .creases import OFFSET
from .metrology import project_box_roi


@dataclass(frozen=True)
class Batter:
    release_frame: int | None = None
    release_source: str = "unknown"
    release: tuple | None = None
    crossing: tuple | None = None
    samples: tuple = ()  # (frame, left edge, right edge) in bowler-view metres
    height_m: float | None = None
    shoulder_m: float | None = None
    height_frames: tuple = ()
    issue: str | None = None
    hand_estimate: str | None = None
    hand_frames: tuple = ()
    guard_m: float | None = None
    guard_frames: tuple = ()
    release_bracket: tuple = ()
    contact_cues: tuple = ()


def release_frame(track, timing, reviewed):
    if reviewed is not None:
        return reviewed, "reviewed"
    if track.get("separation"):
        return track["separation"][0], "wrist_ball_separation"
    cue = track.get("release_cue")
    if cue:
        return cue["frame"], "wrist_estimate"
    # The first detection can be well down the pitch. Limit backtracking
    # to a short interval around the bowler's popping crease.
    if "r0" in track and track["v0"][1] > 0:
        dt = (track["r0"][1] - OFFSET) / track["v0"][1]
        t = track["t0_abs"] - dt
        if -.05 <= dt <= .15 and t >= 0:
            ids = np.flatnonzero(~timing["is_dup"])
            i = int(ids[np.argmin(abs(timing["t_true"][ids] - t))])
            if abs(timing["t_true"][i] - t) <= .04:
                return i, "flight_estimate"
    return None, "unknown"


def measure_pose(points, cal, i):
    """Reject unreliable feet and crouches. Ankle edges are approximate, not shoe masks."""
    if points.shape != (17, 3) or not np.isfinite(points).all() or min(points[15:, 2]) < .55:
        return None
    rotation = cv2.Rodrigues(cal["rvecs"][i])[0]
    eye = -rotation.T @ np.asarray(cal["tvecs"][i]).reshape(3)
    normalized = cv2.undistortPoints(points[:, :2].copy(), cal["K"], cal["dist"]).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(17))) @ rotation
    depth = cal["pitch_length_m"] - OFFSET
    if np.any(rays[:, 1] < .1):
        return None
    world = eye + rays * ((depth - eye[1]) / rays[:, 1:2])
    feet = world[15:]
    # Reject the keeper, bowler and clipped or airborne feet where distinguishable.
    if np.max(abs(feet[:, 0])) > 1.5:
        return None
    if eye[2] > 0 and np.all(rays[15:, 2] < -.04):
        ankle_y = eye[1] + rays[15:, 1] * (.10 - eye[2]) / rays[15:, 2]
        depth = float(np.mean(ankle_y))
        if not .12 < cal["pitch_length_m"] - depth < 4 or np.ptp(ankle_y) > 1.8:
            return None
        world = eye + rays * ((depth - eye[1]) / rays[:, 1:2])
        feet = world[15:]
    elif np.max(abs(feet[:, 2] - .10)) > .19:
        return None
    left, right = sorted(feet[:, 0])
    if right-left >= 1.25:
        return None
    legs = (float(left-.055), float(right+.055))
    if min(points[[0, 5, 6, 11, 12, 13, 14], 2]) < .55:
        return legs, None
    # Use only upright observations for stature. Estimate the crown from
    # the nose and shoulder span vertically, never from a raised hand or bat.
    shoulder = world[5:7, 2].mean()
    hip = world[11:13, 2].mean()
    knee = world[13:15, 2].mean()
    ankle = feet[:, 2].mean()
    nose = world[0, 2]
    height = nose - ankle + .10 + .14
    if (not 1.0 < height < 2.4 or not .07 < nose-shoulder < .29
            or not .49 < (hip-ankle+.10)/height < .64
            or not .21 < (knee-ankle+.10)/height < .36
            or abs(world[5:7, 0].mean() - world[11:13, 0].mean()) > .20
            or abs(world[0, 0] - world[11:13, 0].mean()) > .26):
        return legs, None
    return legs, (float(height), float(shoulder-ankle+.10))


def stance_hand(points):
    """Screen side-on guards with both hands together, low and in front of the hips."""
    if min(points[[0,5,6,9,10,11,12],2]) < .50:
        return None
    wrists, hips = points[9:11,:2], points[11:13,:2].mean(axis=0)
    size = points[15:,1].mean() - points[0,1]
    if (size < 40 or np.linalg.norm(wrists[0]-wrists[1]) > .22*size
            or abs(wrists[:,1].mean()-hips[1]) > .26*size):
        return None
    offsets = (np.array([points[0,0],points[5:7,0].mean(),wrists[:,0].mean()])-hips[0])/size
    if np.all(offsets < -.10):
        return "RHB"
    if np.all(offsets > .10):
        return "LHB"
    return None


def detect_pose(model, image, cal, i, registration=None, observer=None):
    length = cal["pitch_length_m"]
    x0, y0, x1, y1 = project_box_roi(
        cal["K"], cal["dist"], cal["rvecs"][i], cal["tvecs"][i], cal["W"], cal["H"],
        x_lim=(-1.5, 1.5), y_lim=(length-2.6, length+.6), z_lim=(0., 2.35), pad_px=30)
    crop = image[y0:y1, x0:x1]
    if not crop.size:
        return None
    result = model.predict(crop, imgsz=384, conf=.30, verbose=False)[0]
    if result.keypoints is None:
        return None
    eligible = []
    for person in result.keypoints.data.cpu().numpy():
        points = person.astype(float)
        points[:, :2] += (x0, y0)
        original = points.copy()
        pose_frame = i
        if registration:
            pose_frame, transform = registration
            points[:, :2] = cv2.transform(points[None, :, :2].copy(),
                                          cv2.invertAffineTransform(transform))[0]
        sample = measure_pose(points, cal, pose_frame)
        if sample:
            eligible.append(((*sample, stance_hand(points)), original))
    if len(eligible) != 1:
        return None
    sample, original = eligible[0]
    if observer is not None:
        observer(i, original)
    return sample


def observe_guard(frames, cal, timing, model, stop=None):
    """Sample the striker's guard independently of bounce or passage evidence.

    Without a release cue, use only the opening of the shot. Never borrow a
    stance from a different shot or count a duplicated exposure as a vote.
    """
    if model is None or not frames:
        return Batter(issue="No pose model or frames")
    times = timing["t_true"]
    if stop is None:
        stop = int(np.searchsorted(times, times[0] + .35, side="right")) - 1
    if not 0 <= stop < len(frames):
        raise ValueError("Guard frame outside clip")
    start = max((i for i in cal.get("motion_breaks", ()) if i <= stop), default=0)
    valid = [i for i in range(start, stop+1) if times[stop]-times[i] <= .70
             and cal["valid_pose"][i] and not timing["is_dup"][i]]
    votes = {}
    for k in np.linspace(0, len(valid)-1, min(24, len(valid))).round().astype(int):
        i = valid[k]
        row = detect_pose(model, frames[i], cal, i)
        if row and row[2]:
            votes[i] = row[2]
    hands = set(votes.values())
    if len(hands) == 1 and len(votes) >= 3:
        return Batter(hand_estimate=next(iter(hands)), hand_frames=tuple(votes))
    issue = "Conflicting guard poses" if len(hands) > 1 else "Insufficient clear guard poses"
    return Batter(hand_frames=tuple(votes), issue=issue)


def observe_batter(track, passage, frames, cal, timing, model, reviewed=None, anchor=None,
                   history_start=None, contact_pixels=None, mcc=False):
    release, source = release_frame(track, timing, reviewed)
    end = passage.frame
    if release is not None and (not 0 <= release < end or timing["is_dup"][release]
                                or not cal["valid_pose"][release]):
        if reviewed is not None:
            raise ValueError("Reviewed release must be a distinct, calibrated frame before the crossing")
        release, source = None, "unknown"
    if model is None:
        return Batter(release, source, issue="No pose model or saved measurements")
    times = timing["t_true"]
    start = release if release is not None else track["f0"]
    if history_start is not None and not 0 <= history_start <= start:
        raise ValueError("In-play start must precede release")
    cut = max((j for j in cal.get("motion_breaks", ()) if j <= start), default=0)
    first = history_start if history_start is not None else cut if mcc else max(
        cut, int(np.searchsorted(times, times[start]-.8)))
    valid = [i for i in range(first,end+1) if
             cal["valid_pose"][i] and not timing["is_dup"][i]]
    if not valid or any(valid[0] < j <= end for j in cal.get("motion_breaks", ())):
        return Batter(release, source, issue="Discontinuous camera")
    # Sample the whole in-play interval, with denser coverage at both endpoints.
    targets = np.r_[np.linspace(times[valid[0]], times[start], 24 if mcc else 12),
                    np.linspace(times[start], times[end], 16)]
    ids = {min(valid, key=lambda j: abs(times[j]-t)) for t in targets}
    ids.update(i for i in valid if abs(times[i]-times[start]) <= .055 or times[end]-times[i] <= .055)
    ids.update(i for i in (contact_pixels or {}) if i in valid or
               (end < i and cal["valid_pose"][i] and not timing["is_dup"][i]
                and not any(end < j <= i for j in cal.get("motion_breaks",()))))
    ids = sorted(ids)
    cues = []
    def observe_contact(i, points):
        from .wide_observations import contact_cue
        cue = contact_cue(frames[i], points, contact_pixels[i])
        if cue:
            cues.append((i, cue))
    if anchor is not None:
        # Use the same camera reference for legs and ball on limited tracks.
        from .wide_recovery import _registration
        depth = cal["pitch_length_m"] - OFFSET
        centre, right = cv2.projectPoints(np.array([[0.,depth,.55],[1.,depth,.55]]),
                                          cal["rvecs"][anchor],cal["tvecs"][anchor],
                                          cal["K"],cal["dist"])[0][:,0]
        transforms = _registration(frames,anchor,ids,centre,np.linalg.norm(right-centre))
    samples, heights, hands = [], [], []
    for i in ids:
        kwargs = {"observer": observe_contact} if contact_pixels and i in contact_pixels else {}
        if anchor is None:
            row = detect_pose(model, frames[i], cal, i, **kwargs)
        elif i in transforms:
            row = detect_pose(model, frames[i], cal, i, (anchor,transforms[i]), **kwargs)
        else:
            continue
        if row and i <= end:
            legs, stature, hand = row
            if hand and i <= start:
                hands.append((i,hand))
            samples.append((i, *legs))
            if stature:
                heights.append((i, *stature))

    # A single inconsistent ankle detection must not set the maximum reach.
    def supported(row):
        i,l,r = row
        return any(0 < abs(times[j]-times[i]) <= .13 and
                   max(abs(l-a),abs(r-b)) <= .09 + 2.5*abs(times[j]-times[i])
                   for j,a,b in samples)
    samples = [row for row in samples if supported(row)]
    baseline = [s for s in samples if times[s[0]] <= times[start]-.12][:5]
    guard = None
    guard_frames = ()
    if (release is not None and len(baseline) >= 3 and
            times[baseline[-1][0]]-times[baseline[0][0]] >= .08 and
            np.ptp(np.array(baseline)[:,1:],axis=0).max() <= .10):
        guard = float(np.median([(l+r)/2 for _,l,r in baseline]))
        guard_frames = tuple(i for i,_,_ in baseline)

    def edges(frame):
        if frame is None:
            return None
        near = [s for s in samples if abs(times[s[0]]-times[frame]) <= .065]
        if len(near) < 2 or not any(s[0] == frame for s in near):
            return None
        positions = np.array(near)[:, 1:]
        actual = next(s[1:] for s in near if s[0] == frame)
        if np.max(abs(np.median(positions,axis=0)-actual)) > .09:
            return None
        return tuple(map(float, actual))

    height = shoulder = None
    if len(heights) >= 2 and np.ptp(np.array(heights)[:, 1:], axis=0).max() <= .12:
        height, shoulder = map(float, np.median(np.array(heights)[:, 1:], axis=0))
    hand = hands[0][1] if len(hands) >= 3 and len({h for _,h in hands}) == 1 else None
    return Batter(release, source, edges(release), edges(end), tuple(samples),
                  height, shoulder, tuple(h[0] for h in heights),
                  None if samples else "No unambiguous striker pose",
                  hand, tuple(i for i,_ in hands), guard, guard_frames,
                  tuple(track.get("separation", ())) if source == "wrist_ball_separation" else (),
                  tuple(cues))
