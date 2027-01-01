import unittest

import cv2
import numpy as np

from drs_core.seen_bounce import find_turn, solve
from drs_core.whole_flight import whole_flight
from tests.test_whole_flight import BALL, scene

LATE = np.array([.1, 15.5, .68, .4, 21., -6.8, .2, .86, 1., .8])


def seen_until(points, after, seconds):
    """Keep the approach and only the first balls after the bounce."""
    before = [p for p in points if p["frame"]/30 <= seconds]
    return before+[p for p in points if p["frame"]/30 > seconds][:after]


class SeenBounceTests(unittest.TestCase):
    def test_one_ball_after_the_bounce_places_it(self):
        points, cal, timing = scene(LATE)
        rng = np.random.default_rng(3)
        points = [dict(p, u=p["u"]+rng.normal(0, .7), v=p["v"]+rng.normal(0, .7)) for p in points]
        estimate, reason = whole_flight(seen_until(points, 1, LATE[2]), cal, timing)
        self.assertIsNone(reason)
        self.assertTrue(estimate["whole_flight"]["turn_refit"])
        self.assertFalse(estimate["whole_flight"]["bounce_seen"])
        self.assertLess(abs(estimate["r_bounce"][1]-LATE[1]), .5)
        # One ball is still too little to call the whole path measured.
        self.assertEqual(estimate["whole_flight"]["status"], "completed")

    def test_visible_turn_survives_a_small_camera_error(self):
        points, cal, timing = scene(LATE)
        cal["rvecs"] = cal["rvecs"].copy()
        R = cv2.Rodrigues(np.array([0., .004, .006]))[0] @ cv2.Rodrigues(cal["rvecs"][0])[0]
        cal["rvecs"][:] = cv2.Rodrigues(R)[0].ravel()
        estimate, _ = whole_flight(seen_until(points, 2, LATE[2]), cal, timing)
        self.assertLess(abs(estimate["t_bounce_abs"]-LATE[2]), .034)

    def test_two_balls_after_the_bounce_count_as_seen(self):
        points, cal, timing = scene(LATE)
        estimate, _ = whole_flight(seen_until(points, 2, LATE[2]), cal, timing)
        self.assertTrue(estimate["whole_flight"]["bounce_seen"])

    def test_repeated_frame_times_are_declined(self):
        t = np.r_[np.arange(7), 6, 8, 9]/30
        self.assertIsNone(solve(None, t, np.zeros((10, 2)), 20.1168)[0])

    def test_full_fit_is_left_alone(self):
        points, cal, timing = scene(BALL)
        estimate, _ = whole_flight(points, cal, timing)
        self.assertEqual(estimate["whole_flight"]["status"], "full")
        self.assertFalse(estimate["whole_flight"]["bounce_seen"])

    def test_no_turn_keeps_the_estimate(self):
        points, cal, timing = scene(BALL)
        estimate, _ = whole_flight(seen_until(points, 0, BALL[2]), cal, timing)
        self.assertFalse(estimate["whole_flight"]["bounce_seen"])
        self.assertIn("turn_note", estimate["whole_flight"])

    def test_turn_rules(self):
        t = np.arange(10)/30
        down = np.array([0, 10, 20, 30, 40, 50, 60, 70.])
        self.assertEqual(find_turn(t, np.r_[down, 58, 46]), 7)
        self.assertIsNone(find_turn(t, np.r_[down, 80, 90]))
        self.assertIsNone(find_turn(t, np.r_[down[:6], 44, 70, 80, 90]))   # one misplaced ball
        late = np.r_[t[:8], t[8:]+.2]
        self.assertIsNone(find_turn(late, np.r_[down, 58, 46]))            # turn not observed


if __name__ == "__main__":
    unittest.main()
