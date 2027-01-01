"""Automatic front-foot overstep review for one continuous delivery."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .bundle import video_digest
from .inference import InferenceDevice, YoloDetector
from .noball_camera import (corroborated_paint, ground_margin, rear_reference, reference_at, resolve_line,
                            virtual_line)
from .noball_geometry import measure, paint, rear_shoe, shoe
from .noball_contact import contact_evidence, entering_sole, observed_shoe, sole_plant
from .noball_stride import find_stride


def decode(video):
    cap = cv.VideoCapture(str(video))
    frames, indices = [], []
    previous = None
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frames and frames[0].shape != frame.shape:
                raise ValueError("Use a continuous clip with fixed dimensions")
            if (len(frames)+1)*frame.nbytes > 2*1024**3:
                raise ValueError("Trim the clip to one delivery (2 GiB decoded frame limit)")
            # Broadcast holds often differ slightly due to re-encoding. Retain
            # original indices and compare to the last independent picture.
            small = cv.resize(frame, (320, 240), interpolation=cv.INTER_AREA)
            delta = None if previous is None else cv.absdiff(previous, small).max(axis=2)
            if (delta is None or np.count_nonzero(delta > 24) >= .003*320*240
                    or np.count_nonzero(delta > 55) >= 16):
                indices.append(len(frames))
                previous = small
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError("Cannot decode video")
    return frames, indices, fps if 0 < fps < 1000 else 30.


@dataclass
class Pose:
    index: int
    points: np.ndarray
    hip: np.ndarray
    size: float


def tracks(rows, indices, shape):
    """Associate people by hip location and torso size, allowing brief pose loss."""
    paths = []
    for step, i in enumerate(indices):
        people = []
        for k in rows[i]:
            if len(k) != 17 or min(k[11:13, 2]) < .38 or min(k[5:7, 2]) < .35:
                continue
            hip = k[11:13, :2].mean(axis=0)
            size = float(np.linalg.norm(k[5:7, :2].mean(axis=0)-hip))
            if size >= max(32., .046*min(shape[:2])):
                people.append(Pose(i, k, hip, size))
        pairs = []
        for n, (last, path) in enumerate(paths):
            if step-last > 2:
                continue
            a = path[-1]
            for j,b in enumerate(people):
                dist = np.linalg.norm(a.hip-b.hip)/a.size
                if dist < .68*(step-last) and .58 < b.size/a.size < 1.6:
                    pairs.append((dist + abs(np.log(b.size/a.size)), n, j))
        used = set()
        for _, n, j in sorted(pairs):
            if paths[n][0] != step and j not in used:
                paths[n][1].append(people[j])
                paths[n][0] = step
                used.add(j)
        paths.extend([step, [p]] for j,p in enumerate(people) if j not in used)
    return [path for _, path in paths if len(path) >= 5]


def ground_motion(before, after, pose):
    """Local pan at foot level from tracked background on either side of the legs."""
    h,w = before.shape[:2]
    y = int(pose.points[15:,1].mean())
    r = pose.size
    top = max(0, round(y-1.35*r))
    bottom = min(h, round(y+1.35*r))
    if bottom-top < 32:
        return None
    a,b = (cv.cvtColor(im[top:bottom], cv.COLOR_BGR2GRAY) for im in (before,after))
    mask = np.full(a.shape,255,np.uint8)
    for leg in (11,12):
        pts = pose.points[leg:leg+5:2,:2].astype(np.int32)
        pts[:,1] -= top
        cv.polylines(mask,[pts],False,0,round(.78*r))
    points = cv.goodFeaturesToTrack(a,240,.009,9,mask=mask)
    if points is None or len(points) < 12:
        return None
    moved,ok,err = cv.calcOpticalFlowPyrLK(a,b,points,None)
    keep = (ok.ravel() == 1) & (err.ravel() < 20)
    if keep.sum() < 10:
        return None
    start, end = points[keep,0], moved[keep,0]
    fit, votes = cv.estimateAffinePartial2D(start,end,ransacReprojThreshold=3.)
    if fit is None or votes.sum() < max(9,.4*len(start)):
        return None
    if np.ptp(start[votes.ravel()>0,0]) < .22*w or not .94 < np.linalg.norm(fit[:,0]) < 1.06:
        return None
    pos = np.array([pose.hip[0],y-top])
    return fit[:,:2]@pos + fit[:,2] - pos


def side_plant(path, frames):
    """Locate the first check in forward and downward travel in a split stride."""
    motion = {}
    for j in range(3, len(path)-1):
        window = path[j-3:j+2]
        a, _, prev, now, after = window
        r = now.size
        if abs(now.points[15,0]-now.points[16,0]) < 1.38*r:
            continue
        for s,t in zip(window,window[1:]):
            if t.index not in motion:
                motion[t.index] = ground_motion(frames[s.index],frames[t.index],s)
        shifts = [motion[t.index] for t in window[1:]]
        pan = np.zeros(2)
        if all(d is not None for d in shifts):
            pan = np.sum(shifts,axis=0)
        travel = after.hip[0]-a.hip[0]-pan[0]
        if abs(travel) < .40*r:
            continue
        sign = 1 if travel > 0 else -1
        foot = 15 + int(sign*(now.points[16,0]-now.points[15,0]) > 0)
        other = 31-foot
        if min(p.points[foot,2] for p in window) < .62 or now.points[other,2] < .55:
            continue
        x, y = now.points[foot,:2]
        if (sign*(x-now.points[other,0]) < 1.38*r or sign*(x-now.hip[0]) < .52*r
                or sign*(now.hip[0]-now.points[other,0]) < .38*r):
            continue
        # Front leg extends as the leading arm drops. Exclude a static wide
        # stance, a runner crossing the crease and late frames after a slide.
        if not any(p.points[foot-6,2] > .38 and p.points[foot-6,1] < p.points[foot-10,1]
                   for p in path[max(0,j-8):j]):
            continue
        if abs(pan[0]) > .28*r:
            # A pan can reverse apparent travel. Require a dropping lead arm
            # and a slowing foot relative to the tracked playing surface.
            step = after.points[foot,:2]-now.points[foot,:2]-shifts[-1]
            wrist = now.points[foot-6]
            if (wrist[2] < .55 or wrist[1] < now.points[foot-10,1]-.22*r or
                    wrist[1]-a.points[foot-6,1] < .4*r or np.linalg.norm(step) > .16*r or
                    sign*(x-a.points[foot,0]-pan[0]+shifts[-1][0]) < .24*r):
                continue
            return (now,after),foot,sign,shifts[-1]
        if (y-a.points[foot,1] >= .13*r and y-prev.points[foot,1] >= .065*r
                and sign*(x-a.points[foot,0]) >= .28*r
                and abs(after.points[foot,1]-y) <= .074*r
                and abs(after.points[foot,0]-x) <= .30*r):
            return (now, after), foot, sign, np.zeros(2)


def rear_plant(path, rear, fps, evidence=None):
    """Anchor at the bowling wrist's overhead arc. Follow the opposite foot
    as the trailing foot lifts. A rear view without a release cue is unsafe.
    """
    reach = max(3, round(.14*fps))
    refs = [reference_at(rear,p.index) for p in path]
    # Express both ankles and hips relative to the moving wicket. Retain
    # the original pixel coordinates for segmentation and the replay.
    def relative(i, point):
        ref = refs[i]
        return (point-ref["origin"])/ref.get("scale",1.)

    feet = [relative(i,p.points[15:,:2]) if refs[i] else None for i,p in enumerate(path)]
    options = []
    for j in range(3, len(path)-2):
        p = path[j]
        r = p.size
        if not refs[j] or abs(p.points[15:,1].mean()-refs[j]["origin"][1]) > .82*r:
            continue
        unit = r/refs[j].get("scale",1.)
        for wrist in (9, 10):
            hand = p.points[wrist]
            rise = (p.points[wrist-4,1]-hand[1])/r
            if hand[2] < .65 or rise < 1.0:
                continue
            foot = 25-wrist
            back = 31-foot
            follow = path[j+1:j+reach+1]
            if not any(min(q.points[back,2],q.points[foot,2]) > .65
                       and q.points[foot,1]-q.points[back,1] > .36*r
                       for q in follow):
                continue
            start = next((i for i in range(max(0,j-2*reach),j) if refs[i]),None)
            if (start is None or relative(start,path[start].hip)[1]
                    - relative(j,p.hip)[1] < .20*unit):
                continue
            for t in range(max(2,j-reach),j+1):
                now, after = path[t:t+2]
                if (not all(refs[t-2:max(t+2,j+1)])
                        or min(now.points[foot,2],after.points[foot,2]) < .76
                        or path[t-2].points[foot,2] < .5):
                    continue
                a,b = foot-15,back-15
                pos = feet[t][a]
                if (np.linalg.norm(pos-feet[t+1][a]) > .14*unit or
                        np.linalg.norm(pos-feet[j][a]) > .26*unit or
                        np.linalg.norm(pos-feet[t-2][a]) < .10*unit):
                    continue
                # Detect an identity swap across the landing pair.
                same = np.linalg.norm(feet[t]-feet[t+1],axis=1).sum()
                cross = np.linalg.norm(feet[t]-feet[t+1][::-1],axis=1).sum()
                ambiguous = bool(cross < same+.04*unit or
                                 min(q.points[back,2] for q in (now,after)) < .5 or
                                 min(np.linalg.norm(feet[n][a]-feet[n][b])
                                     for n in (t,t+1)) < .15*unit)
                options.append((rise,(now,after),foot,j,t,ambiguous))
                break
    if options:
        rise,pair,foot,j,t,ambiguous = max(options,key=lambda x:x[0])
        if evidence is not None:
            trace = [dict(frame=q.index, left=q.points[15].tolist(), right=q.points[16].tolist())
                     for q in path[max(0,t-reach):j+reach+1]]
            evidence.update(bowling_arm="right" if foot==15 else "left",
                            wrist_peak_frame=path[j].index, foot_trace=trace,
                            ambiguous_feet=ambiguous or any(o[2]!=foot and o[0]>=rise-.1 for o in options))
        return pair,foot,-1


def classify(observations):
    """Only call a sign that survives every supported contact picture."""
    if len(observations) < 2:
        return None
    key = "margin_range_cm" if any("margin_range_cm" in o for o in observations) else "range_px"
    if not all(key in o for o in observations):
        return None
    if all(o[key][1] < 0 for o in observations):
        return "NO BALL"
    if all(o[key][0] > 0 for o in observations):
        return "FAIR FRONT FOOT"
    return None


def first_visible_plant(pair, path, foot, rear, frames, indices, fps):
    """Look back from ankle deceleration for the same already stationary heel.

    Pose can lag behind the shoe as the legs separate. Never look past an
    occlusion, jump over a missing picture or advance to a later, clearer step.
    """
    first = pair[0]
    start = next(j for j,p in enumerate(path) if p.index == first.index)
    pos = indices.index(first.index)
    if not pos or indices[pos-1] != path[start-1].index:
        return pair
    anchor = reference_at(rear, first.index)
    def heel(p):
        ref = reference_at(rear,p.index)
        if (not ref or not ref["reliable"] or ref["segment"] != anchor["segment"]
                or min(p.points[15:,2]) < .65):
            return None
        ankle,other = p.points[foot,:2],p.points[31-foot,:2]
        if np.linalg.norm(ankle-other) < .15*p.size:
            return None
        x,y = ref["origin"]
        centre = y+ref["slope"]*(ankle[0]-x)
        stripe = paint(frames[p.index],(centre,ankle[0]),p.size,ref)
        line = resolve_line(ref,stripe,ankle[0])
        if not line:
            return None
        mask = observed_shoe(p,foot,frames,rear,indices,fps,line)
        if mask is None:
            return None
        bottom = mask[:,1].max()
        u = np.median(mask[mask[:,1]>=bottom-.04*p.size,0])
        return (np.array([u,bottom])-ref["origin"])/ref["scale"]

    target = heel(first)
    if target is None:
        return pair
    for step in range(1,min(start,pos,max(1,round(.08*fps)))+1):
        p = path[start-step]
        if p.index != indices[pos-step]:
            break
        previous = heel(p)
        if (previous is None or np.linalg.norm(previous-target) > .04
                or abs(previous[1]-target[1])*anchor["scale"]>max(2.,.025*first.size)):
            break
        pair = p,path[start-step+1]
    return pair


def analyze(frames, indices, rows, rear, fps):
    result = dict(scope="front_foot_overstep", status="unavailable", decision=None,
                  camera="behind_bowler" if rear else "unknown", frame=None, reasons=[])

    def withhold(reason):
        result["reasons"].append(reason)
        return result

    def preview(stride, reason):
        result["stride"] = stride
        if calibrated:
            result["projected_crease"] = {str(i):virtual_line(ref)
                                          for i,ref in rear["by_frame"].items() if ref["reliable"]}
            n = indices.index(stride["candidate_frame"])
            if n+1<len(indices):
                lines = corroborated_paint(frames,indices,rear,indices[n:n+2],
                                           stride["ankle"][0],fps)
                result["projected_crease"].update({str(i):line for i,line in lines.items()})
        return withhold(reason)

    people = tracks(rows, indices, frames[0].shape)
    calibrated = rear is not None and "by_frame" in rear
    if calibrated:
        result["calibration"] = rear["summary"]
        stride = find_stride(people,fps,rear)
        if stride:
            result["stride"] = stride
        if not rear["summary"]["reliable_frames"]:
            return withhold("Insufficient two-wicket calibration for the main camera")
    candidates = []
    for path in people:
        evidence = {}
        event = rear_plant(path, rear, fps, evidence) if rear else side_plant(path,frames)
        if calibrated and (not event or evidence["ambiguous_feet"]):
            limit = event[0][0].index if event else None
            event = sole_plant(path,frames,rear,indices,fps,evidence,limit) or event
        if event:
            if calibrated and not evidence["ambiguous_feet"] and "plant_method" not in evidence:
                pair,foot,sign = event
                refined = first_visible_plant(pair,path,foot,rear,frames,indices,fps)
                evidence.update(plant_method="ankle_stop",ankle_stop_frame=pair[0].index)
                event = refined,foot,sign
            if rear:
                event = (*event,np.zeros(2))
            candidates.append((*event,evidence,path))
    if not candidates and not rear:
        # Without a camera fit, a motion interval can still guide inspection.
        # This path has neither a crease projection nor a legal verdict.
        stride = find_stride(people,fps)
        if stride:
            result["stride"] = stride
    if not candidates and result.get("stride"):
        return preview(result["stride"],"Delivery stride detected but first foot contact is unconfirmed")
    if len(candidates) != 1:
        return withhold("Multiple possible bowlers" if candidates else
                        "Cannot isolate a delivery stride and front-foot landing")
    pair, foot, sign, shift, evidence, path = candidates[0]
    first, second = pair
    if calibrated:
        peak = next(j for j,p in enumerate(path) if p.index==evidence["wrist_peak_frame"])
        early = entering_sole(path,peak,foot,frames,indices,rear,fps)
        if early and early["candidate_frame"]<first.index:
            return preview(early,"Sole settles before both legs can be tracked")
        stride = result.get("stride")
        if stride and abs(stride["wrist_peak_frame"]-evidence["wrist_peak_frame"])<=.12*fps:
            if first.index>stride["window"][1] and any(
                    stride["window"][0]<=p.index<=stride["window"][1] and
                    np.linalg.norm(p.points[15,:2]-p.points[16,:2])<.15*p.size for p in path):
                return preview(stride,"Ankles overlap before the first visible stop")
        elif stride:
            result.pop("stride")
        a,b = (reference_at(rear,p.index) for p in pair)
        if a["segment"] != b["segment"]:
            return withhold("Camera tracking interrupted during landing")
        shift = np.subtract(b["origin"],a["origin"])
        result["projected_crease"] = {str(i):virtual_line(ref)
                                      for i,ref in rear["by_frame"].items() if ref["reliable"]}
    result.update(status="withheld", frame=first.index, landing_window=[p.index for p in pair],
                  front_foot="left" if foot == 15 else "right", direction=sign,
                  camera="behind_bowler" if rear else "side_on", observations=[],
                  ankle=first.points[foot,:2].tolist(), torso_px=first.size,
                  camera_shift_px=shift.tolist(), **evidence)
    if indices.index(second.index)-indices.index(first.index) != 1:
        return withhold("Pose lost during possible landing")
    if evidence.get("ambiguous_feet"):
        return withhold("Cannot distinguish the front foot from the trailing foot at landing")
    masks = []
    tracked = (corroborated_paint(frames,indices,rear,[first.index,second.index],
                                  first.points[foot,0],fps) if calibrated else {})
    if tracked:
        result["projected_crease"].update({str(i):line for i,line in tracked.items()})
    for p in pair:
        x,y = p.points[foot,:2]
        frame = frames[p.index]
        anchor = (x,y)
        ref = reference_at(rear,p.index) if rear else None
        if ref:
            if calibrated and not ref["reliable"]:
                return withhold("Insufficient calibration near landing")
            u,v = ref["origin"]
            anchor = (v+ref["slope"]*(x-u), x)
            if abs(x-ref["wicket"][0]) < .32*p.size:
                return withhold("Foot overlaps the near wicket")
        line = tracked.get(p.index) or paint(frame, anchor, p.size, ref)
        if calibrated and p.index not in tracked:
            line = resolve_line(ref,line,x)
            if not line:
                return withhold("Painted crease disagrees with the calibrated projection")
        if not line:
            return withhold("Popping crease is missing or ambiguous near the foot")
        if not rear and abs(line["slope"]) > .32:
            result["camera"] = "oblique_side"
        if calibrated:
            pixels = observed_shoe(p,foot,frames,rear,indices,fps,line)
        elif rear:
            pixels = rear_shoe(frame,p.points[foot,:2],p.points[31-foot,:2],p.size,line)
        else:
            pixels = shoe(frame,(x,y),p.size,sign,line=line)
        if pixels is None:
            return withhold("Cannot isolate the complete shoe at landing")
        masks.append(pixels)
        obs = measure(pixels, line, sign, p.size, ref, frame=frame)
        result["observations"].append(dict(frame=p.index, **obs))
    if calibrated:
        contact = contact_evidence(pair,path,foot,frames,rear,indices,fps,masks)
        result["heel_contact"] = contact
        if not contact["stable"]:
            return withhold("Heel or forefoot is still moving at the proposed landing")
        if (result["plant_method"]=="ankle_stop" and not contact["ankle_braking"]
                and not contact["following_frame_support"]):
            return withhold("Ankle deceleration and sustained shoe contact are unconfirmed")
        if result["plant_method"]=="stationary_sole":
            if not contact["following_frame_support"]:
                return withhold("Cannot confirm the stationary heel in a third picture")
            drop = contact["previous_drop_px"]
            if drop is None or drop < max(2.,.025*first.size):
                return withhold("Cannot see the heel descending into the stationary position")
        for obs in result["observations"]:
            ref = reference_at(rear,obs["frame"])
            metric = ground_margin(rear["cal"],obs["frame"],ref,obs)
            if metric is None:
                return withhold("Unstable ground projection near the heel")
            obs.update(metric,calibration_error_px=ref["error_px"])
    a,b = result["observations"]
    l,m = a["line"],b["line"]
    along,across = shift if rear else shift[::-1]
    if (abs(l["slope"]-m["slope"]) > .09 or
            abs(l["centre"] + across + l["slope"]*(m["base"]-l["base"]-along)
                -m["centre"]) > .10*first.size):
        return withhold("Crease position changes during landing")
    if abs(a["sole_y"]+shift[1]-b["sole_y"]) > .21*first.size:
        return withhold("Shoe has not settled near the apparent contact")
    if calibrated:
        if np.linalg.norm(np.subtract(a["ground_point_m"],b["ground_point_m"])) > .12:
            return withhold("Heel position is not stable across landing frames")
        result["crease_source"] = l["source"] if l["source"]==m["source"] else "projected"
        result["margin_range_cm"] = [min(a["margin_range_cm"][0],b["margin_range_cm"][0]),
                                     max(a["margin_range_cm"][1],b["margin_range_cm"][1])]
    decision = classify(result["observations"])
    if decision is None:
        return withhold("Shoe and crease uncertainty overlap")
    result.update(status="estimated", decision=decision)
    return result


def review_clip(video, directory, prefix, args):
    result = dict(video=str(video), folder=str(directory))
    try:
        cal_model = getattr(args, "cal_model", None)
        default_dir = Path(cal_model).parent if cal_model else Path("downloads")
        models = Path(getattr(args, "model_dir", None) or default_dir)
        pose = Path(getattr(args,"pose_model",None) or models/"yolov8n-pose.pt")
        if not pose.is_file():
            raise ValueError(f"Missing pose checkpoint {pose.name}")
        frames, indices, fps = decode(video)
        runtime = InferenceDevice(args.device)
        rows = {}
        rear = None
        if len(indices) >= 5:
            rear = rear_reference(frames, Path(cal_model or models/"calibration.tflite"),
                                  args.pitch_length, fps)
            model = YoloDetector(str(pose), runtime, "bowler_pose")
            for i in indices:
                pred = model.predict(frames[i], imgsz=960, conf=.32, verbose=False)[0]
                if pred.keypoints is None:
                    raise ValueError("A pose checkpoint with body keypoints is required")
                rows[i] = pred.keypoints.data.cpu().numpy()
        review = analyze(frames, indices if rows else [], rows, rear, fps)
        result.update(video_sha256=video_digest(video), total_frames=len(frames), fps=fps,
                      distinct_frames=len(indices), inference=runtime.report, reviews={"noball":review})
        if not args.check and (review["frame"] is not None or review.get("stride")):
            from .noball_replay import render
            review["replay"] = render(frames, indices, review, directory, prefix, args.width)
        bundle = directory/f"{prefix}_noball_bundle.json"
        bundle.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        result["bundle"] = str(bundle)
        print("[Front foot]", review["status"].upper(), review["decision"] or "INCONCLUSIVE",
              "frame", review["frame"], *review["reasons"])
    except (ImportError, OSError, ValueError, RuntimeError, cv.error) as exc:
        result["error"] = str(exc)
        print("[Front foot] ERROR", exc)
    return result


def exit_code(result):
    if "error" in result:
        return 1
    return 0 if result["reviews"]["noball"]["decision"] else 2
