"""Infer a repeating exposure interval from independent regions of moving pixels."""
import cv2
import numpy as np


def motion_steps(frames):
    """Use small grayscale images. Suppress common camera translation and static texture."""
    height, width = frames[0].shape[:2]
    scale = min(1., 480 / max(width, height))
    w, h = (2 * int(d * scale / 2) for d in (width, height))
    previous = None
    steps = []
    for frame in frames:
        image = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if previous is not None:
            flow = cv2.calcOpticalFlowFarneback(previous, image, None, .5, 3, 15, 3, 5, 1.2, 0)
            flow -= np.median(flow[::5, ::5], axis=(0, 1))
            speed = cv2.magnitude(flow[..., 0], flow[..., 1])
            tiles = speed.reshape(2, h//2, 2, w//2)
            steps.append(np.percentile(tiles, 95, axis=(1, 3)).ravel())
        previous = image
    return np.asarray(steps)


def infer_pattern(steps):
    """Require consistent 2:1 motion in multiple regions over at least six cycles."""
    trials = []
    for base in ((1, 2), (1, 2, 2), (1, 1, 2)):
        period = len(base)
        n = len(steps) // period
        if n < 6:
            continue
        blocks = steps[:n*period].reshape(n, period, -1)
        active = (blocks.min(axis=1) > .15) & (blocks.max(axis=1) > .65)
        relative = blocks / np.maximum(blocks.mean(axis=1, keepdims=True), .01)
        median = np.median(relative, axis=0)
        for offset in range(period):
            pattern = np.roll(base, offset)
            # Acceleration can perturb a single cycle. Check both the recurring
            # order and the median interval ratios over the whole clip.
            short = relative[:, pattern == 1].max(axis=1)
            long = relative[:, pattern == 2].min(axis=1)
            match = active & (short < .8*long)
            votes = match.sum(axis=0)
            expected = pattern / pattern.mean()
            error = np.max(abs(median - expected[:, None]), axis=0)
            strong = (votes >= .65*n) & (votes >= .8*active.sum(axis=0)) & (error < .15)
            if strong.sum() < 2 or np.mean(match[:, strong].sum(axis=1) >= 2) < .55:
                continue
            trials.append((int(votes.sum()), pattern.tolist(), int(strong.sum())))
    if not trials:
        return None
    trials.sort(reverse=True)
    if len(trials) > 1 and trials[1][0] >= .85*trials[0][0]:
        return None
    _, pattern, regions = trials[0]
    return dict(pattern=pattern, regions=regions, source="optical_flow")


def detect_cadence(frames):
    if len(frames) < 13 or min(frames[0].shape[:2]) < 64:
        return None
    return infer_pattern(motion_steps(frames))
