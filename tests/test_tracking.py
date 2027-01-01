"""Evidence, geometry, and bundle regression tests. No model downloads required."""
from pathlib import Path
import json
from unittest.mock import patch
import tempfile
import unittest

import cv2
import numpy as np

from drs_core.bundle import check_bundle, video_digest
from drs_core.gating import filter_static_candidates, trim_chain_tail
from drs_core.metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH
from drs_core.physics_drs import (RK4DragPhysicsDRS, compute_true_frame_timing,
                                  find_bounce_rk4, integrate_rk4_drag, tracking_issues)


class PhysicsTests(unittest.TestCase):
    def test_no_drag_matches_analytic_flight(self):
        times = np.array([.4, .1, 0., .23])
        r = np.array([0., 2., 2.])
        v = np.array([1., 24., -.5])
        x, vel = integrate_rk4_drag(r, v, times, k_d=0)
        t = times[:, None]
        gravity = np.array([0., 0., -9.81])
        np.testing.assert_allclose(x, r + t*v + t*t*gravity/2, atol=2e-5)
        np.testing.assert_allclose(vel, v + t*gravity, atol=1e-9)
        tb, rb, _ = find_bounce_rk4(r, v, k_d=0)
        self.assertAlmostEqual(rb[2], BALL_RADIUS_M)
        self.assertAlmostEqual(r[2] + tb*v[2] - 4.905*tb**2, BALL_RADIUS_M, places=4)

    def test_duplicate_timing(self):
        frames = [np.full((32, 32, 3), x, np.uint8) for x in [0, 10, 10, 20]]
        d = compute_true_frame_timing(frames, 30.)
        np.testing.assert_allclose(d["t_true"], [0., .05, .05, .10])
        self.assertEqual(d["n_duplicates"], 1)

    def test_handedness_shot_attempt_and_margins(self):
        for hand, off in [("RHB", -.30), ("LHB", .30)]:
            solve = RK4DragPhysicsDRS(batter_hand=hand)._evaluate_icc_lbw
            def call(b, i=0., s=0.):
                return solve([b, 14., .036], [i, 18., .3], [s, 20., .4])["decision"]
            self.assertEqual(call(off), "OUT")
            self.assertEqual(call(-off), "NOT OUT")
            self.assertEqual(call(0., off), "NOT OUT")
            self.assertEqual(call(0., 0., .13), "UMPIRE'S CALL")
            self.assertEqual(call(0., 0., .30), "NOT OUT")

    def test_motion(self):
        frames = [np.zeros((96, 96, 3), np.uint8) for _ in range(3)]
        cv2.circle(frames[1], (24, 24), 5, (255,)*3, -1)
        cands = {1: [dict(u=24, v=24), dict(u=74, v=74)]}
        kept, stats = filter_static_candidates(frames, cands, step=1)
        self.assertEqual(stats["n_dropped"], 1)
        self.assertEqual(kept[1][0]["v"], 24)
        self.assertNotIn("motion", cands[1][0])

    def test_chain_tail(self):
        chain = [dict(frame=i, u=2*i, v=10*i) for i in range(7)]
        chain[-1]["u"] = 160
        self.assertEqual(trim_chain_tail(chain, np.arange(7)/60), chain[:-1])


class GateTests(unittest.TestCase):
    def setUp(self):
        L = DEFAULT_PITCH_LENGTH
        self.cal = dict(rvecs=[[0,0,0]]*10, tvecs=[[0,0,1]]*10, valid_pose=[True]*10)
        self.track = dict(f0=0, impact_frame=8, t0_abs=0., t_bounce_abs=.09, t_impact_rel=.16,
                          r_bounce=[0, 15, BALL_RADIUS_M], r_impact=[0, L-1, .3], r_stumps=[0, L, .4],
                          impact_dist_from_stumps_m=1., release_speed_kmh=100., rmse_px=2.,
                          max_err_px=4., n_pre_inliers=5, n_post_inliers=3,
                          uncertainty=dict(stumps_sigma_x_m=.04, stumps_sigma_z_m=.05),
                          inliers=[dict(frame=i, t_true=i*.02, phase="pre" if i<5 else "post",
                                        source="winA", err_px=1.) for i in range(8)])

    def issues(self):
        return tracking_issues(self.track, self.cal)

    def test_continuous_track(self):
        self.assertEqual(self.issues(), [])

    def test_camera_break_inside_flight(self):
        self.cal["motion_breaks"] = [9]
        self.assertEqual(self.issues(), [])
        self.cal["motion_breaks"] = [4]
        self.assertIn("Unverified camera continuity during flight", self.issues())

    def test_sparse_post(self):
        self.track["inliers"].pop()
        self.assertTrue(self.issues())

    def test_duplicate_post(self):
        self.track["inliers"][-1]["t_true"] = .12
        self.assertTrue(self.issues())

    def test_motion_only_post(self):
        for obs in self.track["inliers"][5:]:
            obs["source"] = "pass2_motion"
        self.assertTrue(self.issues())

    def test_invalid_pose(self):
        self.cal["valid_pose"][3] = False
        self.assertTrue(self.issues())

    def test_excessive_error_speed_and_uncertainty(self):
        for key, val in [("release_speed_kmh", 190), ("rmse_px", 13), ("max_err_px", 40),
                         ("rmse_px", float("nan")), ("r_stumps", [0., 13., .2]),
                         ("r_bounce", [0., 15., 1.]), ("post_bounce_tracked", False)]:
            with self.subTest(key=key):
                self.assertTrue(tracking_issues({**self.track, key:val}, self.cal))
        self.track["uncertainty"]["stumps_sigma_z_m"] = .5
        self.assertTrue(self.issues())

    def test_wrong_video_and_review_bypass(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.mp4"
            p.write_bytes(b"first")
            data = dict(calibration=self.cal, drs=self.track, video_sha256=video_digest(p))
            check_bundle(data, p)
            p.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_bundle(data, p)
            data.pop("video_sha256")
            data["review"] = True
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                check_bundle(data, p)

    def test_modified_review_is_rejected_even_with_matching_video(self):
        import hashlib
        demo = dict(calibration=self.cal, drs=self.track, review=True, video_sha256="same-video")
        canonical = json.dumps(demo, sort_keys=True, separators=(",", ":")).encode()
        with patch("drs_core.bundle.DEMO_DIGESTS", {hashlib.sha256(canonical).hexdigest()}), \
                patch("drs_core.bundle.video_digest", return_value=demo["video_sha256"]):
            check_bundle(demo, None)
            demo["drs"]["impact_frame"] -= 1
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                check_bundle(demo, None)

    def test_only_original_demos_are_exempt(self):
        for i in (2, 3):
            p = Path(__file__).parent / "samples" / f"videoplayback-{i}.json"
            if not p.exists():
                self.skipTest("Original videoplayback demo bundles are not included in this checkout")
            demo = json.loads(p.read_text(encoding="utf8"))
            with patch("drs_core.bundle.video_digest", return_value=demo["video_sha256"]):
                check_bundle(demo, None)
                demo["drs"]["impact_frame"] -= 1
                with self.assertRaisesRegex(ValueError, "Unrecognized"):
                    check_bundle(demo, None)

    def test_failure_bundle(self):
        with self.assertRaisesRegex(ValueError, "unavailable"):
            check_bundle(dict(tracking_status="unavailable", drs=None), None)


if __name__ == "__main__":
    unittest.main()
