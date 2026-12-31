"""Automatic batting-end association. A pose can exclude a lane, never supply a stump."""
import cv2
import numpy as np


def overlay_present(frame):
    """Recognize the round white mark and neighboring text in portrait exports."""
    h, w = frame.shape[:2]
    if abs(w/h - 9/16) > .02 or w < 360:
        return False
    patch = frame[round(h*885/1280):round(h*970/1280), :round(w*278/720)]
    light = cv2.resize(patch, (278, 85)).min(axis=2) > 210
    y, x = np.ogrid[:85, :278]
    radius = np.hypot(x-83, y-54)
    return (light[radius < 24].mean() > .67 and light[(radius > 30) & (radius < 36)].mean() < .35
            and .18 < light[42:66, 123:270].mean() < .78)


def batter_region(frames, pose):
    """Require a persistent distant player in the main lane before restricting peaks."""
    h, w = frames[0].shape[:2]
    for cropped in (False, True):
        region = _sample_region(frames, pose, h, w, cropped)
        if region:
            return region
    return None


def _sample_region(frames, pose, h, w, cropped):
    samples = []
    for i in np.unique(np.linspace(0, .45*(len(frames)-1), 5).astype(int)):
        # Enlarge the distant player without feeding the bowler's entire body
        # to the pose network. Exclude boxes cut off at the crop boundary.
        top_px, left_px = (int(.21*h), int(.15*w)) if cropped else (0, 0)
        crop = frames[i][top_px:int(.70*h), left_px:int(.85*w)] if cropped else frames[i]
        result = pose.predict(crop, imgsz=640 if cropped else 960, conf=.20, verbose=False)[0]
        if result.boxes is None:
            continue
        boxes = []
        for left, top, right, bottom in result.boxes.xyxy.cpu().numpy():
            if cropped and (top < 2 or left < 2 or right > crop.shape[1]-2 or bottom > crop.shape[0]-2):
                continue
            x, height = (left+right)/2+left_px, bottom-top
            bottom += top_px
            if (.04*h < height < .19*h and .22*h < bottom < .69*h
                    and abs(x-w/2) < .21*w and right-left < height):
                boxes.append((x, bottom, height))
        if len(boxes) == 1:
            samples.append(boxes[0])
    if len(samples) < 3:
        return None
    x, y, size = np.median(samples, axis=0)
    if np.max(np.linalg.norm(np.asarray(samples)[:, :2]-[x,y], axis=1)) > .55*size:
        return None
    # Keep a broad margin for a guard outside the line, raised bats and footwork.
    dx = max(.15*w, 1.15*size)
    return [float(v) for v in (x-dx, y-1.2*size, x+dx, y+.6*size)]


def restrict_peaks(heatmaps, frame, meta, region):
    """Suppress incompatible peaks before soft argmax. Leave other lanes out of the fit."""
    scale, left, top, x0, y0 = meta
    h, w = frame.shape[:2]
    def bounds(rect):
        x, y, u, v = rect
        return (max(0, round((x-x0)*scale+left)), max(0, round((y-y0)*scale+top)),
                max(0, round((u-x0)*scale+left)), max(0, round((v-y0)*scale+top)))
    if overlay_present(frame):
        x, y, u, v = bounds((.07*w,.695*h,.48*w,.76*h))
        heatmaps[:, y:v, x:u] = 0
    if region is not None:
        x, y, u, v = bounds(region)
        heatmaps[:6, :y] = 0
        heatmaps[:6, v:] = 0
        heatmaps[:6, :, :x] = 0
        heatmaps[:6, :, u:] = 0
