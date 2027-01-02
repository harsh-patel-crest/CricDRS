"""Reuse camera poses only for a matching contiguous excerpt of a calibrated source."""
import json
import cv2
import numpy as np

from .bundle import video_digest
from .metrology import _frame_motion, TrackingUnavailable


def signatures(frames):
    return np.asarray([cv2.resize(f,(90,160),interpolation=cv2.INTER_AREA) for f in frames])


def locate(target, source):
    """Find a unique time offset, then reject edits, retiming and changed framing."""
    n = len(target)
    if n<5 or n>len(source):
        raise TrackingUnavailable("Reference does not cover this excerpt")
    anchors = np.linspace(0,n-1,5,dtype=int)
    scores = [np.mean(cv2.absdiff(target[anchors].reshape(-1,90,3),
                                 source[anchors+i].reshape(-1,90,3)))
              for i in range(len(source)-n+1)]
    offset = int(np.argmin(scores))
    if len(scores)>1 and np.partition(scores,1)[1] < scores[offset]+.35:
        raise TrackingUnavailable("Ambiguous frame offset in reference")
    errors = np.array([cv2.absdiff(a,b).mean() for a,b in zip(target,source[offset:])])
    if errors.max()>2.5 or errors.mean()>1.5:
        raise TrackingUnavailable("Source pixels differ from the requested excerpt")
    return offset, float(errors.max())


def load_reference(video, bundle, frames, fps, length, lens, report):
    """Use only camera data. The target gets fresh timing, detection and fitting."""
    with open(bundle,encoding="utf8") as stream:
        data = json.load(stream)
    digest = video_digest(video)
    if digest != data.get("video_sha256") or "calibration" not in data:
        raise TrackingUnavailable("Reference needs its original video and matching analysis bundle")
    cal = data["calibration"]
    h,w = frames[0].shape[:2]
    if (cal["lens"] != lens or (w,h)!=(cal["W"],cal["H"])
            or abs(cal["pitch_length_m"]-length)>.0001 or cal["quality"]["grade"]=="alignment_only"):
        raise TrackingUnavailable("Reference camera, lens or pitch mismatch")
    capture = cv2.VideoCapture(str(video))
    small = []
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-fps)>.01:
            raise TrackingUnavailable("Reference cadence mismatch")
        while True:
            ok,image = capture.read()
            if not ok:
                break
            if image.shape[:2] != (h,w):
                raise TrackingUnavailable("Reference dimensions changed")
            small.append(cv2.resize(image,(90,160),interpolation=cv2.INTER_AREA))
        if any(len(cal[k]) != len(small) for k in ("valid_pose","rvecs","tvecs")):
            raise TrackingUnavailable("Reference pose count mismatch")
        start,error = locate(signatures(frames),np.array(small))
        capture.set(cv2.CAP_PROP_POS_FRAMES,start)
        if abs(capture.get(cv2.CAP_PROP_POS_FRAMES)-start)>.1:
            raise TrackingUnavailable("Reference seek failed")
        for target in frames:
            ok,image = capture.read()
            if not ok or np.mean(cv2.absdiff(target,image))>4.:
                raise TrackingUnavailable("Full-resolution excerpt mismatch")
    finally:
        capture.release()
    stop = start+len(frames)
    valid = np.array(cal["valid_pose"][start:stop],bool)
    ids = np.flatnonzero(valid)
    if not len(ids):
        raise TrackingUnavailable("No supported reference pose in excerpt")
    rv,tv = (np.asarray(cal[k][start:stop],float) for k in ("rvecs","tvecs"))
    K = np.asarray(cal["K"],float)
    if (rv.shape != (len(valid),3) or tv.shape != rv.shape or K.shape != (3,3)
            or not all(np.isfinite(x).all() for x in (rv,tv,K)) or min(K[0,0],K[1,1])<=0):
        raise TrackingUnavailable("Invalid reference camera parameters")
    from .lens import rectify
    motion = _frame_motion(rectify(frames,lens) if lens else frames)
    cuts = {i-start for i in cal["motion_breaks"] if start<i<stop}
    cuts.update(i for i,m in enumerate(motion) if i and m is None)
    recovery = data["recovery"]
    measured = [i-start for i in recovery.get("measured_frames",[]) if start<=i<stop]
    reference = dict(video_sha256=digest,offset=start,matched_frames=len(valid),
                     max_thumbnail_error=error,source_measured_frames=recovery.get("measured_frames",[]))
    quality = dict(cal["quality"],coverage=float(np.mean(valid)))
    if "interpolation_error_px" in cal:
        cal["interpolation_error_px"] = cal["interpolation_error_px"][start:stop]
    report.update(reference=reference,measured_frames=measured,motion_breaks=sorted(cuts),
                  calibration_quality=quality,sparse_calibration=True)
    print(f"[Reference] Verified {len(frames)} frames at source offset {start}",flush=True)
    return dict(cal,K=K,dist=np.asarray(cal["dist"],float),valid_pose=valid,
                rvecs=rv,tvecs=tv,frame_motion=motion,motion_breaks=sorted(cuts),
                valid_frame_span=[int(ids[0]),int(ids[-1])],n_valid_keyframes=len(measured),
                keyframes={},tracked_from={},sparse_calibration=True,landmark_mode="mixed",
                fallback_frames=[],rejected_frames=[],median_cam_pos=np.asarray(cal["cam_pos_m"]),
                quality=quality,reference_offset=start)
