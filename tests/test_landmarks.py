"""Mixed calibration regression tests without weights or recorded videos."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from drs_core.camera_recovery import calibrate
from drs_core.landmarks import (NAMES, Observation, observe, pool, recover, recover_popping_creases, robust_solve,
                                solve_observations, world_points)
from drs_core.metrology import DEFAULT_PITCH_LENGTH as LENGTH, StumpMetrology, TrackingUnavailable
from drs_core.partial_lines import popping_corners


class BroadcastCreaseTests(unittest.TestCase):
    def setUp(self):
        self.world = world_points(LENGTH)
        self.eye = np.array([0., -64., 7.2])
        K = np.array([[15200., 0., 960.], [0., 15200., 540.], [0., 0., 1.]])
        rotation = cv2.Rodrigues(np.array([np.pi/2+np.arctan2(7.2,79.), 0., 0.]))[0]
        self.xy = cv2.projectPoints(self.world, rotation, -rotation@self.eye,
                                    K, None)[0].reshape(-1, 2)

    def paint(self, returns=(12,13,16,17), transverse=True):
        frame = np.full((1080,1920,3), (65,120,135), np.uint8)
        for k in returns:
            a,b = np.rint(self.xy[[k,k+2]]).astype(int)
            cv2.line(frame, a, 2*b-a, (235,)*3, 5)
        if transverse:
            for k in (12,16):
                a,b = np.rint(self.xy[[k,k+1]]).astype(int)
                cv2.line(frame,a,b,(170,195,220),2)
        return frame

    def test_landscape_with_hidden_wickets_and_bowling_lines(self):
        frame = self.paint()
        corners = popping_corners(frame)
        self.assertEqual(set(corners), {12,13,16,17})
        for key,point in corners.items():
            np.testing.assert_allclose(point.xy, self.xy[key], atol=2)
        met = StumpMetrology.__new__(StumpMetrology)
        met.model_path = Path("unused/model")
        met.pitch_length_m = LENGTH
        met.world_pts = self.world[:12]
        met.detect_keypoints = lambda image: (self.xy[:12],np.zeros(12))
        frames = [frame]*4
        cache = {"motion": [None]+[np.eye(2,3)]*3}
        cal = met.calibrate_partial(frames,30.,None,"auto",cache)
        self.assertTrue(cal["valid_pose"].all())
        self.assertFalse(cal["alignment_only"])
        np.testing.assert_allclose(cal["median_cam_pos"],self.eye,atol=.6)
        np.testing.assert_allclose(cal["mid_kf"]["reproj_2d"],self.xy[:12],atol=3.)
        with self.assertRaises(TrackingUnavailable):
            met.calibrate_partial(frames,30.,None,"stumps",cache)

    def test_no_inference_from_return_tips_or_a_single_end(self):
        for frame in (self.paint(transverse=False), self.paint([12,13]),
                      self.paint([12,16,17])):
            self.assertFalse(popping_corners(frame))

    def test_isolated_or_conflicting_evidence_is_rejected(self):
        frame = self.paint()
        blank = np.zeros_like(frame)
        motion = [None]+[np.eye(2,3)]*2
        self.assertFalse(recover_popping_creases([frame,blank,frame],motion,LENGTH,30.))
        self.assertFalse(recover_popping_creases([frame]*3,[None]*3,LENGTH,30.))
        conflicting = [np.roll(frame,dx,axis=1) for dx in (-60,0,60)]
        self.assertFalse(recover_popping_creases(conflicting,motion,LENGTH,30.))


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.shape = (1280, 720, 3)
        self.eye = np.array([0., -64., 13.])
        self.K = np.array([[11900., 0., 360.], [0., 11900., 640.], [0., 0., 1.]])
        rotation = cv2.Rodrigues(np.array([np.pi/2+np.arctan2(13., 74.), 0., 0.]))[0]
        self.world = world_points(LENGTH)
        self.xy = cv2.projectPoints(self.world, rotation, -rotation@self.eye,
                                    self.K, None)[0].reshape(-1, 2)

    def observations(self, keys, index=0):
        return {k: Observation(self.xy[k], 1., "test", (index,)) for k in keys}

    def paint(self, returns, bowling=True):
        image = np.full(self.shape, (70, 120, 135), np.uint8)
        for k in returns:
            a, b = np.rint(self.xy[[k, k+2]]).astype(int)
            cv2.line(image, a, 2*b-a, (240,)*3, 5)
        for j in (12, 16):
            for k in ([j, j+2] if bowling else [j]):
                a, b = np.rint(self.xy[[k, k+1]]).astype(int)
                cv2.line(image, a, b, (170, 195, 220), 2)
        return image

    def test_partial_sets_preserve_model_order_and_telephoto_pose(self):
        self.assertEqual(len(set(NAMES)), 20)
        for keys in (range(12), range(8), [0, 1, 2, 3, 6, 7], [12, 13, 14, 16, 17],
                     [0, 1, 6, 7, 12, 17], [0, 1, 2, 3, 4, 5, 16, 17],
                     [6, 7, 8, 9, 10, 11, 12, 16]):
            with self.subTest(keys=keys):
                pose = solve_observations(self.shape, LENGTH, self.observations(keys))
                self.assertIsNotNone(pose)
                np.testing.assert_allclose(pose["cam_pos"], self.eye, atol=.05)
                self.assertEqual(pose["landmark_ids"], sorted(keys))

    def test_striker_wicket_and_one_corner_per_end(self):
        for near in (16, 17):
            frame = self.paint([12, near], bowling=False)
            detections = [(self.xy[:12], np.r_[np.ones(6), np.zeros(6)])]
            points = observe(frame, 0, detections)
            self.assertEqual(set(points), {*range(6), 12, near})
            pose = solve_observations(self.shape, LENGTH, points)
            self.assertIsNotNone(pose)
            self.assertEqual(pose["sources"], {"batter": "mixed", "bowler": "creases"})
            self.assertEqual(pose["alignment_only"], near == 16)

    def test_only_popping_corners_with_line_support(self):
        frame = self.paint([12, 13, 16, 17], bowling=False)
        points = observe(frame, 0, [])
        pose = solve_observations(self.shape, LENGTH, points)
        self.assertEqual(pose["landmark_ids"], [12, 13, 16, 17])
        np.testing.assert_allclose(pose["cam_pos"], self.eye, atol=.2)

    def test_missing_corner_pixels(self):
        frame = self.paint([12, 13, 16, 17])
        cv2.circle(frame, tuple(np.rint(self.xy[14]).astype(int)), 3, (70, 120, 135), -1)
        observed = observe(frame, 0, [])
        self.assertIn(14, observed)
        np.testing.assert_allclose(observed[14].xy, self.xy[14], atol=3)

    def test_insufficient_or_inconsistent_evidence(self):
        for keys in ([12, 16], [12, 14, 16, 18], range(6), [0, 1, 2, 3, 4, 5, 12, 13]):
            self.assertIsNone(solve_observations(self.shape, LENGTH, self.observations(keys)))
        bad = self.observations(range(12, 20))
        bad[17] = Observation(self.xy[17]+[45, 55], .9, "test", (0,))
        self.assertIsNone(solve_observations(self.shape, LENGTH, bad))
        pose = robust_solve(self.shape, LENGTH, bad)
        self.assertNotIn(17, pose["landmark_ids"])

    def test_pool_does_not_double_count_duplicate_ids(self):
        views = [self.observations([1, 2], i) for i in range(3)]
        points = pool(views, {i: np.eye(2, 3) for i in range(3)}, self.shape)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[1].frames, (0, 1, 2))

    def test_complementary_frames_require_unbroken_motion(self):
        frame = np.random.default_rng(42).integers(0, 256, self.shape, np.uint8)
        frames = [frame]*6
        observations = [self.observations(range(6) if i < 3 else range(6, 12), i)
                        for i in range(6)]
        motion = [None] + [np.eye(2, 3)]*5
        self.assertTrue(recover(frames, observations, motion, LENGTH, 30))
        for step in (None, np.eye(2, 3)*1.04):
            motion[3] = step
            self.assertFalse(recover(frames, observations, motion, LENGTH, 30))

    def test_command_calibration_with_complementary_stumps(self):
        met = StumpMetrology.__new__(StumpMetrology)
        met.model_path = Path("unused/model")
        met.pitch_length_m = LENGTH
        met.world_pts = self.world[:12]
        frame = np.random.default_rng(13).integers(0, 256, self.shape, np.uint8)
        frames = [frame.copy() for _ in range(6)]
        met.detect_keypoints = lambda f: (self.xy[:12], np.repeat(
            [1., 0.] if any(f is x for x in frames[:3]) else [0., 1.], 6))
        report = {}
        cal = calibrate(met, frames, 30., None, "auto", report, "stumps")
        self.assertTrue(cal["valid_pose"].all())
        self.assertEqual(cal["quality"]["grade"], "recovered")
        self.assertIn("partial_recovery", report)
        self.assertEqual(len(cal["mid_kf"]["landmarks"]), 12)


    def test_anchor_across_a_break_cannot_shorten_tracking(self):
        from drs_core.pose_tracking import extend_poses
        gray = np.random.default_rng(15).integers(0, 255, (480, 640, 3), np.uint8)
        frames = [gray]*9
        motion = [None] + [np.eye(2, 3)]*8
        motion[7] = None
        pose = solve_observations(self.shape, LENGTH, self.observations(range(12)))
        valid = np.zeros(9, bool)
        valid[[0, 8]] = True
        rv = np.zeros((9, 3))
        tracked = extend_poses(frames, motion, {0: pose, 8: pose}, self.world[:12],
                               valid, rv, rv.copy())
        self.assertEqual(tracked[6], 0)
        self.assertEqual(tracked[7], 8)

    def test_weak_geometry_cannot_override_a_supported_camera(self):
        from drs_core.camera_recovery import _prefer_partial
        baseline = dict(valid_pose=np.array([False, True]), median_rmse_px=2.,
                        W=720, H=1280, K=np.diag([1200., 1200., 1.]))
        partial = dict(alignment_only=True, valid_pose=np.ones(2, bool), median_rmse_px=1.,
                       W=720, H=1280, K=np.diag([1200., 1200., 1.]))
        self.assertFalse(_prefer_partial(baseline, partial))
        partial["alignment_only"] = False
        self.assertTrue(_prefer_partial(baseline, partial))
        # A physically plausible partial fit beats a wider-coverage implausible portrait focal.
        bad_base = dict(baseline, valid_pose=np.ones(10, bool), K=np.diag([2900., 2900., 1.]))
        good_partial = dict(partial, valid_pose=np.ones(3, bool), K=np.diag([1170., 1170., 1.]))
        self.assertTrue(_prefer_partial(bad_base, good_partial))
        self.assertFalse(_prefer_partial(baseline, dict(good_partial, K=np.diag([2900., 2900., 1.]))))

    def test_filter_impossible_stumps_drops_hallucinations_only(self):
        from drs_core.landmarks import filter_impossible_stumps
        pts = np.array([
            [352., 600.], [358., 565.],
            [359., 600.], [363., 565.],
            [400., 600.], [369., 566.],  # far right base split 31px from top
            [320., 888.], [320., 663.],
            [352., 888.], [352., 663.],
            [384., 888.], [384., 663.],
        ])
        conf = np.full(12, .9)
        orig_pts, orig_conf = pts.copy(), conf.copy()
        _, out_conf = filter_impossible_stumps(pts, conf, 1280, 720)
        np.testing.assert_array_equal(pts, orig_pts)
        np.testing.assert_array_equal(conf, orig_conf)
        self.assertEqual(out_conf[4], 0.0)
        self.assertGreater(out_conf[5], 0.0)
        self.assertTrue((out_conf[6:] > 0).all())

        # Inverted near base above top and far top pulled up to near height.
        pts2 = pts.copy()
        pts2[4] = [369., 600.]
        pts2[1] = [358., 665.]  # far height 65? make it tall (near height ~225)
        pts2[1] = [358., 350.]  # dy=250 > 0.85*225
        pts2[6] = [320., 635.]  # near base above top (663)
        _, out2 = filter_impossible_stumps(pts2, conf, 1280, 720)
        self.assertEqual(out2[1], 0.0)
        self.assertGreater(out2[0], 0.0)
        self.assertEqual(out2[6], 0.0)
        self.assertGreater(out2[7], 0.0)

        # Telephoto camera (>115m behind wicket, near stumps <8% of frame height):
        # a far stump at 0.88x near height is physically valid and must be kept.
        tele = np.array([
            [350., 600.], [350., 530.],
            [360., 600.], [360., 530.],
            [370., 600.], [370., 530.],
            [348., 660.], [348., 580.],
            [360., 660.], [360., 580.],
            [372., 660.], [372., 580.],
        ])
        _, out_tele = filter_impossible_stumps(tele, np.full(12, .9), 1280, 720)
        self.assertTrue((out_tele > 0).all())

