"""Re-examine native pixels only in the predicted post-bounce region."""
from __future__ import annotations

import cv2
import numpy as np

from .metrology import TrackingUnavailable
from .ball_input import ball_crop
from .camera_recovery import transport
from .physics_drs import DETECTOR_SOURCES
from .temporal_tracking import bracketed, flights, rank_tracks


def source_box(box, rect, scale):
    x, y, w, h = map(float, box)
    return rect[0]+x/scale, rect[1]+y/scale, w/scale, h/scale


def search_rect(points, diameter, shape):
    h,w = shape[:2]
    valid = points[np.isfinite(points).all(axis=1)]
    if not len(valid):
        return None
    margin = int(np.clip(4*diameter, 28, 65))
    left, top = np.floor(valid.min(axis=0)).astype(int)-margin
    right, bottom = np.ceil(valid.max(axis=0)).astype(int)+margin
    x,y = max(0,int(left)), max(0,int(top))
    x1,y1 = min(w,int(right)), min(h,int(bottom))
    return (x,y,x1,y1) if x1-x >= 16 and y1-y >= 16 else None


def temporal_difference(frames, cal, timing, i, rect, signed=False):
    """Three-frame difference, skipping duplicate exposures and missing motion."""
    x,y,x1,y1 = rect
    patch = frames[i][y:y1,x:x1]
    diffs = []
    for direction in (-1,1):
        j = i
        mat = np.eye(3)
        while True:
            k = j+direction
            if k < 0 or k >= len(frames) or abs(k-i) > 4:
                return None
            transform = cal["frame_motion"][max(k,j)]
            if transform is None:
                return None
            matrix = np.eye(3)
            matrix[:2] = transform if direction < 0 else cv2.invertAffineTransform(transform)
            mat = mat @ matrix
            j = k
            if timing["t_true"][j] != timing["t_true"][i] and not timing["is_dup"][j]:
                break
        if abs(timing["t_true"][j]-timing["t_true"][i]) > .1+1e-6:
            return None
        mat[:2,2] -= [x,y]
        neighbor = cv2.warpAffine(frames[j], mat[:2], (x1-x,y1-y), borderMode=cv2.BORDER_REPLICATE)
        if signed:
            grey = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.int16)
            diffs.append(grey-cv2.cvtColor(neighbor,cv2.COLOR_BGR2GRAY))
        else:
            diffs.append(cv2.absdiff(patch,neighbor).max(axis=2))
    if signed:
        # Require the same contrast polarity relative to both neighbours.
        return np.maximum(np.minimum(*diffs),-np.maximum(*diffs))
    return np.minimum(*diffs)


def motion_blobs(patch, diff, rect, diameter, frame):
    """Find compact or streak-shaped changes with white or red contrast."""
    if diff is None:
        return []
    cutoff = max(16., 3*float(np.median(diff)))
    mask = (diff > cutoff).astype(np.uint8)
    contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    results = []
    for contour in contours:
        if not .055*diameter**2 <= cv2.contourArea(contour) <= 4.5*diameter**2:
            continue
        box = cv2.minAreaRect(contour)
        short, long = sorted(box[1])
        if (not .20*diameter <= short <= 1.65*diameter or
                not .45*diameter <= long <= 5.5*diameter or long > 6*short):
            continue
        px,py = box[0]
        x,y,w,h = cv2.boundingRect(contour)
        if x < 1 or y < 1 or x+w >= patch.shape[1] or y+h >= patch.shape[0]:
            continue
        colors = patch[y:y+h,x:x+w].astype(float)
        active = mask[y:y+h,x:x+w].astype(bool)
        blue,green,red = colors[active].T
        white = (np.minimum(np.minimum(blue,green),red) > 118) & (np.ptp(colors[active],axis=1)<80)
        crimson = (red > 65) & (red > 1.3*green) & (red > 1.25*blue)
        # Strong compact changes with an ambiguous colour (e.g. a sunlit
        # pitch) require two flanking detections before they can be used.
        ambiguous = np.mean(white | crimson) < .30
        if ambiguous and (long > 1.6*short or short < .5*diameter
                          or np.median(diff[y:y+h,x:x+w][active]) < 25):
            continue
        corners = cv2.boxPoints(box)
        edges = np.diff(corners,axis=0)
        axis = edges[np.argmax(np.linalg.norm(edges,axis=1))]
        results.append(dict(frame=frame, u=rect[0]+px, v=rect[1]+py, bw=short, bh=long,
                            sigma=max(2.5, .36*diameter, .25*long), conf=.065,
                            axis=axis.tolist() if long > 1.65*short else None,
                            source="recovery_bracketed_motion" if ambiguous else "recovery_motion"))
    return results


def detector_hits(perc, patch, rect, scale, diameter, frame, diff, frames=None, cal=None, timing=None):
    # Pad to whole network strides. Sending every resize back to a common
    # imgsz would effectively cancel the requested magnification.
    source = patch
    if getattr(perc, "ball_input", "rgb") == "3frame":
        if frames is None:
            raise ValueError("Three-frame ball input needs the source frames")
        source = ball_crop(frames, frame, rect, "3frame", cal=cal, timing=timing)
    image = cv2.resize(source,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) if scale != 1 else source
    h,w = image.shape[:2]
    if max(h,w) > 1024:
        return []
    hpad, wpad = (-h)%32, (-w)%32
    padded = cv2.copyMakeBorder(image,0,hpad,0,wpad,cv2.BORDER_CONSTANT,value=(114,114,114))
    pred = perc.ball_model.predict(padded, imgsz=padded.shape[:2], conf=.02,
                                   classes=perc.classes, verbose=False, max_det=12)[0]
    if pred.boxes is None:
        return []
    results = []
    for box, conf in zip(pred.boxes.xywh.cpu().numpy(), pred.boxes.conf.cpu().numpy()):
        u,v,bw,bh = source_box(box, rect, scale)
        a,b = int(u-rect[0]),int(v-rect[1])
        short,long = sorted((bw,bh))
        if (not 0 <= a < patch.shape[1] or not 0 <= b < patch.shape[0]
                or short < .22*diameter or short > 2*diameter
                or long < .32*diameter or long > 5.5*diameter or long > 6*short):
            continue
        r = max(2,round(diameter*.55))
        moving = diff is not None and np.percentile(
            diff[max(0,b-r):b+r+1,max(0,a-r):a+r+1],90) > 14
        streak = long > 2.8*short or long > 2.8*diameter
        if (streak or conf < .12) and not moving:
            continue
        results.append(dict(frame=frame,u=u,v=v,bw=bw,bh=bh,conf=float(conf),
                            sigma=max(1.1,.26*long),source="recovery_yolo",scale=scale,
                            moving=bool(moving),
                            axis=([1.,0.] if bw > bh else [0.,1.]) if streak else None))
    return results


def merge_hits(points, diameter):
    """Multiple scale votes improve provenance, never the observation count."""
    result = []
    ordered = sorted(points,key=lambda p:(p["source"] not in DETECTOR_SOURCES,-p["conf"]))
    for p in ordered:
        match = next((q for q in result if np.hypot(q["u"]-p["u"],q["v"]-p["v"])
                      < max(2.,.5*diameter)),None)
        if match is None:
            result.append(dict(p))
        elif ("scale" in p and p["scale"] != match.get("scale")
              and p["scale"] not in match.get("other_scales", [])):
            match.setdefault("other_scales",[]).append(p["scale"])
    return result[:12]


def bridge_departure(frames, cal, timing, measured, paths, diameters, report):
    """Recover compact changes between two detectors on a common post-bounce arc."""
    from .flight_recovery import bridge_pixels
    from .physics_drs import MAX_OBSERVATION_GAP

    anchors = {}
    for i, row in measured.items():
        valid = np.flatnonzero(np.isfinite(paths[:, i]).all(axis=1))
        for p in row:
            if p["source"] not in DETECTOR_SOURCES:
                continue
            error = np.linalg.norm(paths[valid, i]-[p["u"],p["v"]],axis=1)
            matches = valid[error <= max(4., diameters[i])]
            if len(matches):
                anchors.setdefault(i, []).append((p, matches))
    ids = sorted(anchors)
    for a, b in zip(ids, ids[1:]):
        if b-a not in (2,3) or timing["t_true"][b]-timing["t_true"][a] > MAX_OBSERVATION_GAP:
            continue
        pairs = [(p,q) for p, left in anchors[a] for q, right in anchors[b]
                 if np.intersect1d(left, right).size]
        if len(pairs) != 1:
            continue
        left, right = pairs[0]
        # Native pixels only. The flow check must succeed in both directions.
        for hit in bridge_pixels(frames, cal, timing, None, left, right, diameters[a], {}):
            i = hit["frame"]
            if i not in diameters:
                continue
            point = dict(hit, source="recovery_bracketed_motion")
            measured[i] = merge_hits([point, *measured[i]], diameters[i])
            report.setdefault("post_flow_frames", []).append(int(i))


def collect_recovery(frames, cal, timing, pre, candidates, perc, solver, mode, report):
    velocities, paths, diameters = flights(pre,cal,timing,solver,mode=="aggressive")
    scales = [1,2,3,4]
    report.update(scales=scales, search=[], crop_inferences=0)
    measured = {}
    for i, diameter in diameters.items():
        rect = search_rect(paths[:,i],diameter,frames[i].shape)
        if rect is None:
            continue
        x,y,x1,y1 = rect
        patch = frames[i][y:y1,x:x1]
        diff = temporal_difference(frames,cal,timing,i,rect)
        points = [p for p in candidates.get(i,[]) if x <= p["u"] < x1 and y <= p["v"] < y1]
        points.extend(motion_blobs(patch,diff,rect,diameter,i))
        used = []
        for scale in scales:
            if scale*max(patch.shape[:2]) > 1024:
                continue
            # At 2x retain some pitch texture and context for small crops.
            if scale == 2 and max(patch.shape[:2]) < 160:
                cx,cy = np.nanmean(paths[:,i],axis=0).round().astype(int)
                l,t = max(0,int(cx)-80),max(0,int(cy)-80)
                big = (l,t,min(l+160,cal["W"]),min(t+160,cal["H"]))
                context = frames[i][t:big[3],l:big[2]]
                change = temporal_difference(frames,cal,timing,i,big)
                args = (perc,context,big,scale,diameter,i,change)
                hits = (detector_hits(*args,frames=frames)
                        if getattr(perc, "ball_input", "rgb") == "3frame"
                        else detector_hits(*args))
                hits = [p for p in hits if x <= p["u"] < x1 and y <= p["v"] < y1]
            else:
                args = (perc,patch,rect,scale,diameter,i,diff)
                hits = (detector_hits(*args,frames=frames)
                        if getattr(perc, "ball_input", "rgb") == "3frame"
                        else detector_hits(*args))
            used.append(scale)
            points.extend(hits)
            report["crop_inferences"] += 1
        measured[i] = merge_hits(points,diameter)
        report["search"].append(dict(frame=i,rect=list(rect),scales=used,
            candidates=[{k:p[k] for k in ("source","u","v","conf","scale","other_scales") if k in p}
                        for p in measured[i]]))
    bridge_departure(frames,cal,timing,measured,paths,diameters,report)
    return measured,velocities,paths,diameters


def fixed_to_background(run, motion):
    """A stationary patch can move across the image when the camera pans."""
    anchor = run[0]
    displacements = []
    for p in run[1:]:
        xy = transport([[anchor["u"], anchor["v"]]], motion, anchor["frame"], p["frame"])
        if xy is not None:
            displacements.append(np.linalg.norm(xy[0]-[p["u"], p["v"]]))
    return len(displacements) >= 2 and max(displacements) < 3.


def refit(pre, candidates, recovered, solver, cal, timing, pad, mode, report):
    points, velocities, paths, diameters = recovered
    before = {i:ds for i,ds in candidates.items() if timing["t_true"][i] <= pre["t_bounce_abs"]}
    report["rejected_fits"] = []
    for velocity, run in rank_tracks(points,velocities,paths,diameters,timing,pre["t_bounce_abs"],
                                     7 if mode=="aggressive" else 3):
        if fixed_to_background(run, cal["frame_motion"]):
            report["rejected_fits"].append("Candidates move with the background")
            continue
        trial = dict(before)
        trial.update({p["frame"]:[p] for p in run})
        try:
            fit = solver.fit_joint_drs(pre,trial,cal,timing,batter_pad_info=pad,
                                       recovery_velocity=velocity)
        except TrackingUnavailable as exc:
            report["rejected_fits"].append(str(exc))
            continue
        # The joint fit may move bounce or truncate at a candidate impact.
        # Recheck support on the actual accepted subset.
        accepted = [d for d in fit["inliers"] if d["phase"] == "post"
                    and d["frame"] <= fit["impact_frame"] and d["err_px"] <= 7.
                    and d["t_true"] > fit["t_bounce_abs"]]
        if fixed_to_background(accepted, cal["frame_motion"]):
            report["rejected_fits"].append("Accepted points move with the background")
            continue
        if any(d["source"] == "recovery_bracketed_motion"
               and not bracketed(d, accepted, timing["t_true"], diameters[d["frame"]])
               for d in accepted):
            report["rejected_fits"].append("Lost detector support for ambiguous motion")
            continue
        report["selected_frames"] = [d["frame"] for d in accepted]
        report["recovered_frames"] = [d["frame"] for d in accepted if d["source"].startswith("recovery_")]
        return fit
    reasons = list(dict.fromkeys(report["rejected_fits"]))
    raise TrackingUnavailable(" | ".join(reasons) or "No supported post-bounce chain in native or zoomed crops")

