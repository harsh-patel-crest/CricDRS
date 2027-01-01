"""Deterministic side camera fixture. Uses no detector, solver or fitted parameters."""
from pathlib import Path
import json

import cv2
import numpy as np


def render(height=1.3, distance=17., width=2688, coverage=.80):
    length, offset, half = 20.1168, 1.2192, 1.3208
    rows = round(width*9/16)
    f = width*coverage*distance/length
    # Optical axis horizontal, looking straight down -X from square leg.
    def project(x, y, z=0.):
        return [width/2+f*(y-length/2)/(distance-x), rows/2+f*(height-z)/(distance-x)]

    points = {}
    img = np.empty((rows, width, 3), np.uint8)
    img[:rows//2] = (241, 214, 175)
    img[rows//2:] = (68, 137, 99)
    for i in range(1, 28):
        y1, y2 = sorted(round(project(-i*4+j, 0)[1]) for j in (0, 4))
        img[y1:y2] = (70, 143, 105) if i%2 else (65, 133, 96)
    cv2.fillConvexPoly(img, np.int32([project(x, y) for x, y in
                         [(-1.524, -1.), (-1.524, length+1.), (1.524, length+1.), (1.524, -1.)]]),
                       (116, 164, 189))
    rng = np.random.default_rng(101)
    for band in np.array_split(img[rows//2:], 16):
        noise = rng.normal(0, 6, (*band.shape[:2], 1))
        band[:] = np.clip(band+noise, 0, 255)

    def line(a, b, color=(252, 252, 252), thickness=2):
        cv2.line(img, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
                 color, thickness, cv2.LINE_AA)

    for end, y, pop in (("left", 0., offset), ("right", length, length-offset)):
        for name, x in (("back", -half), ("front", half)):
            points[f"{end}.bowling_{name}"] = project(x, y)
            points[f"{end}.popping_{name}"] = project(x, pop)
            line(project(x, y), project(x, pop))
        line(project(-half, y), project(half, y))
        line(project(-1.85, pop), project(1.85, pop))
        points[end+".base"] = project(0., y)
        points[end+".top"] = project(0., y, .7112)
        for x in (-.0968, 0., .0968):
            base, top = project(x, y), project(x, y, .7112)
            line(base, top, (28, 53, 77), 4)
            line(base, top, (74, 175, 235), 2)
            line(np.add(base, [-1, 0]), np.add(top, [-1, 0]), (143, 210, 255), 1)
        line(project(-.105, y, .72), project(.105, y, .72), (50, 129, 196), 2)

    truth = dict(size=[width, rows], camera_position_m=[distance, length/2, height],
                 K=[[f, 0, width/2], [0, f, rows/2], [0, 0, 1]], dist=[0.]*5,
                 pitch_length_m=length, landmarks=points)
    return img, truth


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1]/"samples"
    folder.mkdir(exist_ok=True)
    frame, truth = render()
    if not cv2.imwrite(str(folder/"side-reference-1.3m.png"), frame):
        raise OSError("Could not save reference frame")
    (folder/"side-reference-1.3m.truth.json").write_text(json.dumps(truth, indent=2)+"\n")
