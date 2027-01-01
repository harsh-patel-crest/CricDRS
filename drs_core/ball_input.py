"""Preprocess ball detector crops for RGB or stacked three-frame input."""
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SMALL_MODEL = ROOT / "new-models" / "cricket-ball-yolo26s-p2-3frame.pt"


def resolve_ball_model(weights=None, mode=None, model_dir=None):
    """Pair trusted weights with their input. Unlabelled custom weights retain RGB."""
    if mode not in (None, "3frame", "rgb"):
        raise ValueError("Ball input must be 3frame or rgb")
    if weights is None:
        if mode == "rgb":
            return Path(model_dir or ROOT / "downloads") / "best.pt", "rgb"
        return SMALL_MODEL, "3frame"
    path = Path(weights)
    name = path.name.lower()
    required = "rgb" if name == "best.pt" else None
    if name.endswith("-3frame.pt"):
        required = "3frame"
    if required and mode and required != mode:
        raise ValueError(f"{path.name} requires --ball-input {required}")
    return path, mode or required or "rgb"


def add_ball_args(parser):
    parser.add_argument("--ball-model", type=Path, help="Trusted local YOLO checkpoint override")
    parser.add_argument("--ball-input", choices=("3frame", "rgb"),
                        help="Default: small 3-frame model. Use rgb for the legacy best.pt model.")


def stack_ball_frames(previous, current, following):
    return cv2.merge([
        cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(following, cv2.COLOR_BGR2GRAY),
    ])


def _neighbor_patch(frames, index, rect, direction, cal=None, timing=None):
    x0, y0, x1, y1 = rect
    n = len(frames)
    if timing is None:
        j = max(0, min(n - 1, index + direction))
        return frames[j][y0:y1, x0:x1]

    t_true = timing["t_true"]
    is_dup = timing["is_dup"]
    motions = cal.get("frame_motion") if cal is not None else None
    j = index
    mat = np.eye(3)
    can_warp = motions is not None
    while True:
        k = j + direction
        if k < 0 or k >= n or abs(k - index) > 4:
            j = max(0, min(n - 1, index + direction))
            can_warp = False
            break
        if can_warp:
            transform = motions[max(k, j)]
            if transform is None:
                can_warp = False
            else:
                step = np.eye(3)
                step[:2] = transform if direction < 0 else cv2.invertAffineTransform(transform)
                mat = mat @ step
        j = k
        if t_true[j] != t_true[index] and not is_dup[j]:
            break
    if can_warp:
        mat[:2, 2] -= [x0, y0]
        return cv2.warpAffine(frames[j], mat[:2], (x1 - x0, y1 - y0), borderMode=cv2.BORDER_REPLICATE)
    return frames[j][y0:y1, x0:x1]


def ball_crop(frames, index, rect, mode="rgb", cal=None, timing=None):
    x0, y0, x1, y1 = rect

    current = frames[index][y0:y1, x0:x1]

    if mode != "3frame":
        return current

    previous = _neighbor_patch(frames, index, rect, -1, cal=cal, timing=timing)
    following = _neighbor_patch(frames, index, rect, 1, cal=cal, timing=timing)

    return stack_ball_frames(previous, current, following)
