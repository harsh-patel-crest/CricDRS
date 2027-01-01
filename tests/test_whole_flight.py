import unittest

import cv2
import numpy as np

from drs_core.camera_repair import implausible_focal
from drs_core.whole_flight import flight, whole_flight
from drs_core.replay_review import replay_review


def scene(params, seconds=1.3, fps=30.):
    R = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
    tilt = cv2.Rodrigues(np.array([.08, 0, 0]))[0] @ R
    n = round(seconds*fps)
    eye = np.array([.1, -4.5, 1.6])
    cal = dict(K=np.array([[1280., 0, 360], [0, 1280., 640], [0, 0, 1]]), dist=np.zeros(5), W=720, H=1280,
               rvecs=np.repeat(cv2.Rodrigues(tilt)[0].reshape(1, 3), n, 0),
               tvecs=np.repeat((-tilt @ eye).reshape(1, 3), n, 0),
               valid_pose=np.ones(n, bool), motion_breaks=[], pitch_length_m=20.1168)
    times = np.arange(n)/fps
    world = flight(params, times)
    uv = cv2.projectPoints(world, cal["rvecs"][0], cal["tvecs"][0], cal["K"], None)[0][:, 0]
    points = [dict(frame=i, u=float(uv[i, 0]), v=float(uv[i, 1]), source="winA", confidence=.8)
              for i in range(n) if 1.5 < world[i, 1] < 19]
    return points, cal, dict(t_true=times, is_dup=np.zeros(n, bool), nominal_fps=fps, effective_fps=fps)


#        bounce x, y, time | velocity          | swing, kept, turn, restitution
BALL = np.array([.1, 13., .55, .3, 22., -6.6, .2, .86, 1., .56])


class WholeFlightTests(unittest.TestCase):
    def test_bridges_missing_frames_and_reaches_the_batter(self):
        points, cal, timing = scene(BALL)
        kept = [p for p in points if not 10 <= p["frame"] <= 14]
        estimate, reason = whole_flight(kept, cal, timing)
        self.assertIsNone(reason)
        self.assertEqual(estimate["whole_flight"]["status"], "full")
        self.assertLess(abs(estimate["r_bounce"][1]-13.), .4)
        self.assertGreater(estimate["curves_3d"]["post_bounce"][-1][1], 19.6)
        self.assertEqual(replay_review(estimate, cal, timing).video_frame, estimate["arrival_frame"])

    def test_unseen_departure_is_only_part_estimated(self):
        points, cal, timing = scene(BALL)
        estimate, _ = whole_flight([p for p in points if p["frame"]/30 < .55], cal, timing)
        self.assertEqual(estimate["whole_flight"]["status"], "completed")
        self.assertEqual(estimate["outgoing_count"], 0)
        self.assertFalse(estimate["whole_flight"]["arrival_clamped"])
        self.assertEqual(estimate["whole_flight"]["estimated_arrival_frame"], estimate["arrival_frame"])

    def test_early_camera_end_reports_arrival_clamped(self):
        points, cal, timing = scene(BALL)
        cutoff = 16
        cal["valid_pose"][cutoff+1:] = False
        estimate, _ = whole_flight([p for p in points if p["frame"] <= cutoff], cal, timing)
        self.assertEqual(estimate["whole_flight"]["status"], "completed")
        self.assertEqual(estimate["outgoing_count"], 0)
        self.assertEqual(estimate["arrival_frame"], cutoff)
        self.assertTrue(estimate["whole_flight"]["arrival_clamped"])
        self.assertGreater(estimate["whole_flight"]["estimated_arrival_frame"], cutoff)

    def test_short_ball_released_behind_popping_crease_is_accepted_via_turn(self):
        # Short-pitched ball observed from y~0.3 m at z~1.62 m that drops below
        # 1.5 m before reaching y=1.8 m, with a clean visible bounce.
        short = np.array([-.6, 7.0, .31, -.5, 20.5, -6.4, .5, .83, 0., .45])
        points, cal, timing = scene(short, seconds=.9, fps=60.)
        times = timing["t_true"]
        world = flight(short, times)
        uv = cv2.projectPoints(world, cal["rvecs"][0], cal["tvecs"][0], cal["K"], None)[0][:, 0]
        obs = [dict(frame=i, u=float(uv[i, 0]), v=float(uv[i, 1]), source="winA", confidence=.8)
               for i in range(len(times)) if .2 < world[i, 1] < 16.]
        estimate, reason = whole_flight(obs, cal, timing)
        self.assertIsNone(reason)
        self.assertIsNotNone(estimate)
        self.assertTrue(estimate["whole_flight"]["turn_refit"])
        self.assertGreaterEqual(estimate["outgoing_count"], 3)
        self.assertLess(abs(estimate["r_bounce"][1] - 7.0), .5)

    def test_ball_after_the_shot_is_ignored(self):
        points, cal, timing = scene(BALL)
        last = points[-1]
        extra = [dict(last, frame=last["frame"]+k, u=last["u"]+45*k, v=last["v"]-30*k) for k in range(1, 5)]
        estimate, _ = whole_flight(points+extra, cal, timing)
        self.assertLessEqual(estimate["last_observation_frame"], last["frame"])

    def test_rejects_motion_that_is_not_a_delivery(self):
        points, cal, timing = scene(BALL)
        walk = [dict(p, u=300.+2*i, v=620.+(i % 3)) for i, p in enumerate(points)]
        self.assertIsNone(whole_flight(walk, cal, timing)[0])
        self.assertIsNone(whole_flight(points[:5], cal, timing)[0])

    def test_never_claims_a_wicket_or_contact(self):
        points, cal, timing = scene(BALL)
        estimate, _ = whole_flight(points, cal, timing)
        review = replay_review(estimate, cal, timing)
        self.assertEqual(review.display_cards["wickets"], "UNKNOWN")
        self.assertEqual(review.display_cards["decision"], "NO DECISION")
        self.assertEqual(len(review.future), 0)

    def test_only_phone_zoom_outside_the_range_is_repaired(self):
        phone = dict(K=np.diag([3636., 3636., 1.]), W=720, H=1280)
        self.assertTrue(implausible_focal(phone))
        self.assertFalse(implausible_focal(dict(phone, K=np.diag([1290., 1290., 1.]))))
        self.assertFalse(implausible_focal(dict(phone, W=1920, H=1080)))


if __name__ == "__main__":
    unittest.main()
