"""Synthetic wicket images with independently varied lean and height."""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from drs_core.stump_edges import measure, recover, solve
from drs_core.metrology import StumpMetrology, icc_stump_world_points


def wicket():
    frame = np.full((800, 480, 3), (75, 120, 70), np.uint8)
    pts = np.zeros((12, 2))
    pts[6::2] = [(210, 660), (240, 660), (270, 660)]
    pts[7::2] = [(217, 464), (240, 440), (276, 440)]
    for foot, top in zip(pts[6::2], pts[7::2]):
        cv2.line(frame, tuple(foot.astype(int)), tuple(top.astype(int)), (15, 25, 220), 10)
    # A brief interruption should not prevent measuring a long shaft.
    frame[550:562, :] = 220
    pts[7] = pts[9]
    return frame, pts, np.ones(12)


class PortableWickets(unittest.TestCase):
    def test_measure_does_not_mutate_model_points(self):
        frame, pts, scores = wicket()
        original = pts.copy()
        xy, weights = measure(frame, pts, scores)
        np.testing.assert_array_equal(pts, original)
        np.testing.assert_array_equal(scores, np.ones(12))
        np.testing.assert_array_equal(xy[:6], pts[:6])
        self.assertEqual(weights[7], 0)
        self.assertLess(abs(xy[9, 1]-440), 9)
        self.assertLess(abs(xy[11, 1]-440), 9)

    def test_missing_evidence(self):
        frame, pts, scores = wicket()
        self.assertIsNone(measure(np.zeros_like(frame), pts, scores))
        self.assertIsNone(measure(frame[:660], pts, scores))
        self.assertIsNone(measure(frame, pts, np.zeros(12)))
        scores[:6] = 0
        self.assertIsNone(measure(frame, pts, scores))

    def test_no_support_from_one_frame(self):
        frame, pts, scores = wicket()
        met = Mock(model_path="detector")
        met.solve_camera.side_effect = RuntimeError()
        self.assertIsNone(recover(met, [frame]*20, 30, {}, {("detector", 0): (pts, scores)}))

    def test_camera_roll_is_independent_of_lateral_tip_error(self):
        met = object.__new__(StumpMetrology)
        met.world_pts = icc_stump_world_points()
        R = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
        K = np.array([[1400., 0, 360], [0, 1400., 640], [0, 0, 1.]])
        pos = np.array([0., -4., 1.3])
        pixels = cv2.projectPoints(met.world_pts, cv2.Rodrigues(R)[0], -R@pos, K, None)[0][:, 0]
        pixels[7::2, 0] += 15.
        result = solve(met, (1280,720,3), (pixels, np.ones(12)))
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["f"], 1400., delta=.1)
        self.assertAlmostEqual(result["reproj_2d"][10,1], result["reproj_2d"][6,1], delta=.1)
