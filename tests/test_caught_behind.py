"""Synthetic tracks for the independent, video-only keeper review."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.caught_behind import approaches, assess, pair, review, spots
from drs_core.caught_replay import render


LAYOUT = [100, 290, 160, 100, 200, 100]


def sample(i, ball_y, wrist_y, x=100):
    return dict(frame=i, body=[100, 200], wrists=[[x-6,wrist_y],[x+6,wrist_y]],
                balls=[[x, ball_y, .8]])


def take():
    rows = [sample(i, 170-10*i, 120) for i in range(5)]
    for i in range(5, 32):
        y = max(102, 120-2*(i-5))
        rows.append(sample(i, y, y))
    return rows


def result(rows):
    return assess(rows, LAYOUT, 30, [(0,100,rows[0]["balls"][0][1])])


class CatchTests(unittest.TestCase):
    def test_visible_settled_take(self):
        self.assertEqual(result(take())["decision"], "LIKELY CLEAN")

    def test_stationary_overlap_is_insufficient(self):
        rows = take()[:5]+[sample(i,120,120) for i in range(5,32)]
        self.assertEqual(result(rows)["decision"], "INCONCLUSIVE")

    def test_occlusion_does_not_count_as_control(self):
        rows = take()
        for row in rows[5:14]:
            row["balls"] = []
        r = result(rows)
        self.assertEqual(r["decision"], "INCONCLUSIVE")
        self.assertLess(r["ball_track"][-1][0], 5)

    def test_short_tail(self):
        self.assertEqual(result(take()[:12])["decision"], "INCONCLUSIVE")

    def test_missing_or_conflicting_evidence(self):
        for key, replacement in (("wrists", []), ("body", None),
                                 ("balls", [[100,102,.8], [100,110,.7]])):
            rows = take()
            for row in rows[8:23]:
                row[key] = replacement
            self.assertEqual(result(rows)["decision"], "INCONCLUSIVE")

    def test_pre_take_bounce(self):
        rows = [sample(i,y,100) for i,y in enumerate([150,162,175,188,200,190,181,173])]
        self.assertEqual(result(rows)["decision"], "LIKELY GROUNDED")

    def test_low_take_with_hands_near_ground(self):
        rows = [sample(i,y, min(y+10,195)) for i,y in enumerate([150,162,175,188,200,190,181,173])]
        self.assertEqual(result(rows)["decision"], "INCONCLUSIVE")

    def test_spill_and_rebound(self):
        rows = take()[:6]
        rows.extend(sample(i,y,120) for i,y in enumerate([130,145,163,181,200,191,180],6))
        self.assertEqual(result(rows)["decision"], "POSSIBLE DROP")

    def test_ball_polarity_and_static_clutter(self):
        plain = np.full((100,100), 128, np.uint8)
        for intensity in (0,255):
            frame = plain.copy()
            cv2.circle(frame, (50,50), 4, intensity, -1)
            self.assertTrue(list(spots(frame, plain, plain)))
            self.assertFalse(list(spots(frame, frame, frame)))

    def test_delivery_candidate(self):
        path = [(i, 100, 320-14*i) for i in range(8)]
        self.assertEqual(approaches(path, LAYOUT, 30), [path])
        self.assertFalse(approaches([(i,100,320) for i in range(8)], LAYOUT, 30))

    def test_unidentified_keeper(self):
        self.assertIsNone(pair([(100,290,160,[])], 200, 400))

    def test_silent_portrait_clip(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            src = folder/"portrait.avi"
            out = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (200,400))
            for i in range(40):
                out.write(np.full((400,200,3), i*5, np.uint8))
            out.release()
            with patch("drs_core.caught_behind.YoloDetector"), patch(
                    "drs_core.caught_behind.locate", return_value=None):
                self.assertEqual(review(src, folder, "cpu")["status"], "unavailable")
            r = dict(result(take()), fps=30, window=[0,30], layout=LAYOUT,
                     observations=take(), approach_frame=4)
            render(src, r, folder)
            self.assertTrue((folder/"keeper_sequence.png").is_file())
            cap = cv2.VideoCapture(str(folder/"caught_replay.mp4"))
            try:
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 124)
                ok, first = cap.read()
                self.assertTrue(ok)
                # The all-black source must fill both views, including edges and seam.
                self.assertLessEqual(int(first.max()), 3)
            finally:
                cap.release()
