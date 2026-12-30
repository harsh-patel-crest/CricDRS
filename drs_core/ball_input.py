"""Preprocess ball detector crops for RGB or stacked three-frame input."""
import cv2


def stack_ball_frames(previous, current, following):
    return cv2.merge([
        cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(following, cv2.COLOR_BGR2GRAY),
    ])


def ball_crop(frames, index, rect, mode="rgb"):
    x0, y0, x1, y1 = rect

    current = frames[index][y0:y1, x0:x1]

    if mode != "3frame":
        return current

    previous = frames[max(0, index - 1)][y0:y1, x0:x1]
    following = frames[min(len(frames) - 1, index + 1)][y0:y1, x0:x1]

    return stack_ball_frames(previous, current, following)
