from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from drs_core.recovery_video import draw_overlay, render_review


class BallOverlayTests(TestCase):
    def test_trail_stops_at_gaps_and_does_not_show_future_positions(self):
        points = {i: dict(u=x, v=40) for i, x in [(0, 20), (1, 60), (3, 120)]}
        image = np.zeros((100, 160, 3), np.uint8)
        draw_overlay(image, 2, points, {2: [dict(u=90, v=80)]}, 1)
        self.assertTrue(image[40, 40].any())
        self.assertTrue(image[80, 99].any())
        self.assertFalse(image[40, 120].any())
        draw_overlay(image, 3, points, {}, 1)
        self.assertTrue(image[40, 120].any())
        self.assertFalse(image[40, 90].any())

    def test_rejected_flight_keeps_a_playable_overlay_without_a_verdict(self):
        frames = [np.zeros((320, 180, 3), np.uint8) for _ in range(4)]
        report = dict(incoming_pixels=[dict(frame=1, u=90, v=160)],
                      failure="No supported post-bounce chain")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "delivery_overlay.mp4"
            render_review(frames, 60, None, report, "2D", path, overlay={})
            video = cv2.VideoCapture(str(path))
            try:
                video.set(cv2.CAP_PROP_POS_FRAMES, 4)
                ok, frame = video.read()
                self.assertTrue(ok)
                # The captioned canvas preserves the source aspect ratio.
                h, w = frame.shape[:2]
                self.assertAlmostEqual(w, h * 180 / 320, delta=1)
                self.assertGreater(frame[552, w // 2, 1], 100)
                self.assertLess(frame[552, w // 2 - 30, 1], 50)
            finally:
                video.release()
        self.assertFalse(any(f.any() for f in frames))
