import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate import draw_points, main, MINT
from detect import ROOT, DEFAULT_MODEL, detect
from geometry import landmarks, solve

SIZE = (1920, 1080)
K = np.array([[1510., 0., 960.], [0., 1510., 540.], [0., 0., 1.]])
LENS = dict(size=list(SIZE), K=K.tolist())


def scene(origin="left", dist=None, centre=(20., 7., 3.), length=20.1168):
    """Independent look-at reference, including a controllable off-centre camera."""
    xyz = np.array(centre, float)
    axis = np.array([0., length/2, .5])-xyz
    axis /= np.linalg.norm(axis)
    right = np.cross(axis, [0., 0., 1.])
    right /= np.linalg.norm(right)
    rotation = np.vstack([right, np.cross(axis, right), axis])
    world = landmarks(length, origin)
    pts = cv2.projectPoints(np.array(list(world.values())), cv2.Rodrigues(rotation)[0],
                            -rotation@xyz, K, dist)[0][:, 0]
    return dict(zip(world, pts))


def painted(points):
    frame = np.full((SIZE[1], SIZE[0], 3), (60, 120, 70), np.uint8)
    for end in ("left.", "right."):
        for a, b in (("bowling_back", "bowling_front"), ("popping_back", "popping_front"),
                     ("bowling_front", "popping_front"), ("bowling_back", "popping_back")):
            p, q = [np.rint(points[end+n]).astype(int) for n in (a, b)]
            cv2.line(frame, p, q, (245,)*3, 3, cv2.LINE_AA)
    return frame


class SideCalibration(unittest.TestCase):
    def test_small_wicket_markers_and_white_creases(self):
        frame = np.zeros((100, 1672, 3), np.uint8)
        draw_points(frame, {"left.base": [20, 75], "left.top": [20, 25],
                            "right.bowling_front": [1500, 75], "right.popping_front": [1450, 75]})
        np.testing.assert_array_equal(frame[25, 20], MINT)
        np.testing.assert_array_equal(frame[75, 1500], [255]*3)
        np.testing.assert_array_equal(frame[75, 1475], [255]*3)
        self.assertFalse(frame[25, 26].any())
        self.assertFalse(frame[81, 1500].any())

    def test_oblique_both_orientations(self):
        for origin, x in (("left", 20.), ("right", -20.)):
            points = scene(origin, centre=(x, 7., 3.), length=18.)
            result, report = solve(points, SIZE, length=18., origin=origin)
            self.assertEqual(result["status"], "camera_3d", report)
            np.testing.assert_allclose(result["camera"]["camera_position_m"], [x, 7, 3], atol=.001)
            np.testing.assert_allclose(result["camera"]["K"], K, atol=.001)

    def test_lens_and_stumps(self):
        dist = np.array([-.15, .01, 0., 0., 0.])
        points = {k: v for k, v in scene(dist=dist).items() if "_" not in k}
        self.assertEqual(solve(points, SIZE)[0]["status"], "unavailable")
        result, report = solve(points, SIZE, intrinsics=dict(LENS, dist=dist.tolist()))
        self.assertEqual(result["status"], "camera_3d", report)
        np.testing.assert_allclose(result["camera"]["camera_position_m"], [20, 7, 3], atol=.01)

    def test_ground_without_stumps(self):
        points = {k: v for k, v in scene().items() if "_" in k}
        result, report = solve(points, SIZE)
        self.assertEqual(result["status"], "ground_only", report)
        self.assertIsNone(result["camera"])
        matrix = np.array(result["ground"]["undistorted_px_to_world"])
        for name, pixel in points.items():
            xy = matrix @ [*pixel, 1.]
            np.testing.assert_allclose(xy[:2]/xy[2], landmarks()[name][:2], atol=.001)

    def test_crease_detector(self):
        for height in (2., 2.5, 3., 4., 5.):
            points = scene(centre=(20., 10., height))
            found, _ = detect(painted(points), model_path=None)
            self.assertEqual(len(found), 8, found)
            for n, pt in found.items():
                self.assertLess(np.linalg.norm(pt-points[n]), 10., n)
            result, report = solve(found, SIZE)
            self.assertEqual(result["status"], "ground_only", report)

    def test_spacing_is_perspective_invariant(self):
        _, report = solve(scene(), SIZE)
        for row in ("front", "back"):
            self.assertAlmostEqual(report["crease_spacing"][row+"_length_over_offset"], 16.5)

    def test_degenerate_ground(self):
        result, _ = solve({n: [300, 300] for n in landmarks()}, SIZE)
        self.assertEqual(result["status"], "unavailable")

    def test_reject_inconsistent_paint(self):
        pts = scene()
        pts["right.popping_back"][0] -= 90
        result, _ = solve(pts, SIZE)
        self.assertIsNone(result["ground"])
        self.assertIsNone(result["camera"])

    def test_reject_bad_height_keep_ground(self):
        points = scene()
        points["left.top"][1] -= 70
        result, _ = solve(points, SIZE)
        self.assertEqual(result["status"], "ground_only")

    def test_empty_and_one_end(self):
        for p in ({}, {k: v for k, v in scene().items() if k.startswith("right")}):
            self.assertEqual(solve(p, SIZE)[0]["status"], "unavailable")

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            solve({"left.top": [10, -10]}, SIZE)
        with self.assertRaises(ValueError):
            solve(scene(), SIZE, intrinsics=dict(LENS, size=[400, 300]))

    def test_manual_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cv2.imwrite(str(path/"frame.png"), painted(scene()))
            data = {n: pt.tolist() for n, pt in scene().items()}
            (path/"manual.json").write_text(json.dumps(data))
            status = main([str(path/"frame.png"), "--manual", str(path/"manual.json"),
                           "--out-dir", tmp])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads((path/"side_calibration.json").read_text())["status"],
                             "camera_3d")

    def test_supplied_image(self):
        source = ROOT/"samples/side-umpire-view.png"
        if not source.exists():
            source = ROOT/"samples/side-umpire-view-2.5m-height.png"
        if not source.exists() or not DEFAULT_MODEL.exists():
            self.skipTest("Local side image and calibration weights required")
        frame = cv2.imread(str(source))
        pts, notes = detect(frame)
        self.assertEqual(set(pts), set(landmarks()), notes)
        self.assertLess(np.linalg.norm(pts["left.top"]-[200, 566]), 15)
        self.assertLess(np.linalg.norm(pts["right.top"]-[2476, 567]), 15)
        result, report = solve(pts, frame.shape[1::-1])
        self.assertEqual(result["status"], "unavailable")
        self.assertGreater(report["camera_fit"]["rms_px"], 40.)


if __name__ == "__main__":
    unittest.main()
