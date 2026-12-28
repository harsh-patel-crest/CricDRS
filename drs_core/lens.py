"""Rectify once before all measurements. Saved models map rectified pixels back to source."""
import json
from pathlib import Path

import cv2
import numpy as np


def _curves(frame):
    """Estimate a division coefficient from long edge segments with measurable curvature."""
    h,w = frame.shape[:2]
    center = np.array([w,h])*.5
    radius = np.linalg.norm(center)
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray,(5,5),1.2),24,65)
    segments = cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    for contour in segments:
        if len(contour) < .3*radius:
            continue
        points = contour[:,0].astype(float)
        steps = np.diff(points[::14],axis=0)
        turns = 14*(1+np.flatnonzero(np.linalg.norm(np.diff(steps,axis=0),axis=1)>6))
        for p in np.split(points,turns):
            length = np.linalg.norm(p[-1]-p[0])
            if length < .29*radius or len(p) > 1.25*length:
                continue
            dx,dy = (p[-1]-p[0])/length
            normal = np.array([-dy,dx])
            offset = (p[0]-center) @ normal
            if abs(offset) < .14*radius:
                continue
            # A straight line in corrected coordinates has observed normal
            # distance proportional to 1 + k*r^2. Remove its linear trend.
            q = (p-center)/radius
            r2 = np.sum(q*q,axis=1)
            A = np.column_stack(((p-p[0]) @ [dx,dy], np.ones(len(p))))
            B = np.column_stack(((p-p[0]) @ normal, r2*offset))
            d,z = (B-A @ np.linalg.lstsq(A,B,rcond=None)[0]).T
            k = (d@z)/max(1e-9,z@z)
            before = np.sqrt(np.mean(d*d))
            if not -.50 < k < -.055 or before < .8:
                continue
            fixed = (p-center)/(1+k*r2[:,None])
            after = np.linalg.svd(fixed-fixed.mean(axis=0),compute_uv=False)[-1]/np.sqrt(len(p))
            if after < min(.72*before,1.4):
                yield float(k),q.mean(axis=0),normal


def estimate(frames):
    """Require repeated barrel curvature in separate image regions and orientations."""
    rows = []
    for i in np.unique(np.linspace(0,len(frames)-1,5,dtype=int)):
        for k,center,normal in _curves(frames[i]):
            if not any(j==i and np.linalg.norm(c-center)<.12 for j,_,c,_ in rows):
                rows.append((i,k,center,normal))
    if len(rows) < 5:
        return None
    median = np.median([v[1] for v in rows])
    good = [v for v in rows if abs(v[1]-median) <= .085]
    if len(good) < .7*len(rows) or len({v[0] for v in good}) < 3:
        return None
    if not any(np.linalg.norm(a[2]-b[2])>.5 and abs(a[3]@b[3])<.85
               for a in good for b in good):
        return None
    return dict(model="division",k=float(np.median([v[1] for v in good])),
                source="auto",segments=len(good))


def profile(spec, frames):
    if spec == "off":
        return None
    if spec == "auto":
        return estimate(frames)
    h,w = frames[0].shape[:2]
    data = json.loads(Path(spec).read_text(encoding="utf-8-sig"))
    if not isinstance(data,dict) or data.get("size") != [w,h]:
        raise ValueError(f"Lens profile needs size [{w}, {h}] matching the original recording")
    model = data.get("model")
    if model == "division":
        k = float(data.get("k",0.))
        if not -.65 < k < 0:
            raise ValueError("Barrel division coefficient must be between -0.65 and zero")
        return dict(model=model,k=k,source="profile")
    K = np.asarray(data.get("K"),float)
    D = np.asarray(data.get("D"),float)
    if (model not in ("pinhole","fisheye") or K.shape != (3,3) or D.ndim != 1
            or D.size not in ((4,) if model=="fisheye" else (4,5,8))
            or not np.isfinite(K).all() or not np.isfinite(D).all()
            or not .05*w < K[0,0] < 30*w or not .05*h < K[1,1] < 30*h
            or not 0 <= K[0,2] < w or not 0 <= K[1,2] < h
            or not np.allclose(K[2],[0,0,1]) or K[1,0] or K[0,1]):
        raise ValueError("Expected a valid OpenCV pinhole or fisheye lens profile with K and D")
    return dict(model=model,K=K.tolist(),D=D.tolist(),source="profile")


def source_pixels(xy, lens, width, height):
    """Inverse sampling map, also used to aim the zoom on the original clip."""
    if not lens:
        return xy
    xy = np.asarray(xy,dtype=float)
    center = np.array([width,height])*.5
    if lens["model"] == "division":
        delta = xy-center
        r2 = np.sum(delta**2,axis=-1,keepdims=True)/(center@center)
        return center + delta*2/(1+np.sqrt(1-4*lens["k"]*r2))
    K,D = np.asarray(lens["K"],float),np.asarray(lens["D"],float)
    uv = (xy.reshape(-1,2)-center)/min(K[0,0],K[1,1])
    if lens["model"] == "fisheye":
        pts = cv2.fisheye.distortPoints(uv.reshape(-1,1,2),K,D)
    else:
        pts = cv2.projectPoints(np.column_stack((uv,np.ones(len(uv)))),
                                np.zeros(3),np.zeros(3),K,D)[0]
    return pts.reshape(xy.shape)


def rectify(frames, lens):
    if not lens:
        return frames
    h,w = frames[0].shape[:2]
    # Build in strips to bound temporary memory on 4K clips.
    mapping = np.empty((h,w,2),np.float32)
    for y in range(0,h,64):
        v,u = np.mgrid[y:min(y+64,h),:w]
        mapping[y:y+64] = source_pixels(np.stack((u,v),axis=-1),lens,w,h)
    if not np.isfinite(mapping).all():
        raise ValueError("Invalid lens mapping")
    return [cv2.remap(f,mapping,None,cv2.INTER_LINEAR) for f in frames]
