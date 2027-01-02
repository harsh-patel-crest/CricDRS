"""Regression cases from the merged pipeline, with no private footage required."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from drs_core.delivery_evidence import DeliveryEvidence, Passage, event_summary
from drs_core.elevated import fit_elevated
from drs_core.flight_recovery import recover_observations
from drs_core.lbw import calibration_error, validate_lbw
from drs_core.metrology import StumpMetrology, icc_stump_world_points
from drs_core.physics_drs import DEFAULT_KD_LEATHER, RK4DragPhysicsDRS, exposure_interval
from drs_core.recovery_video import fitted_overlay
from drs_core.reviews import ReviewFacts
from drs_core.wide import WideOptions, wide
from test_elevated import camera, generated_delivery


class DeliveryIntegrationTests(TestCase):
    def setUp(self):
        self.cal = camera(10)
        self.timing = dict(t_true=np.arange(10)/60, is_dup=np.zeros(10, bool))
        self.fit = dict(t_bounce_abs=.049, r_bounce=[0., 14., .036], v1=[1., 25., 3.],
                        t0_abs=0., t_stumps_rel=.28, impact_frame=6, impact_source="last_observation",
                        inliers=[dict(frame=i, u=316., v=562., err_px=1., source="winB")
                                 for i in (2, 4, 6, 7)])

    def test_overlay_marker_is_display_only_and_respects_camera_breaks(self):
        original = deepcopy(self.fit)
        path = fitted_overlay(self.fit, self.cal, self.timing)
        self.assertEqual(path["bounce_frame"], 3)
        self.assertEqual([p["frame"] for p in path["points"]], [2, 3, 4, 6])
        self.assertTrue(path["points"][1]["interpolated"])
        self.assertEqual(path["points"][0]["u"], 316.)
        self.assertEqual(self.fit, original)
        self.cal["motion_breaks"] = [3]
        self.assertIsNone(fitted_overlay(self.fit, self.cal, self.timing)["bounce_frame"])

    def test_recovery_requires_unique_real_observation_between_anchors(self):
        def run(choices, moving=True):
            def search(frames, cal, timing, perc, i, center, size, report):
                return [dict(frame=i, u=center[0]+j, v=center[1], source="recovery_yolo", conf=.7, moving=moving)
                        for j in range(choices)]
            with patch("drs_core.flight_recovery._search", search):
                return recover_observations(self.fit, [], self.cal, self.timing, None, {}, DEFAULT_KD_LEATHER)
        self.assertEqual([p["frame"] for p in run(1)], [3, 5])
        self.assertFalse(run(2))
        self.assertFalse(run(0))
        self.assertFalse(run(1, moving=False))
        self.timing["is_dup"][3] = True
        self.cal["valid_pose"][5] = False
        self.assertFalse(run(1))

    def test_endpoint_is_not_contact(self):
        facts = dict(first_contact="pad", frame=6)
        events = event_summary(self.fit, None, facts)
        self.assertEqual(events["last_observation_frame"], 6)
        self.assertIsNone(events["contact_frame"])
        self.fit["impact_source"] = "reviewed_frame"
        self.assertEqual(event_summary(self.fit, None, facts)["contact_frame"], 6)
        self.assertIsNone(event_summary(None, dict(last_observation_frame=85), facts)["contact_frame"])
        estimate = dict(points=[dict(frame=3, source="winA"), dict(frame=4, source="prediction")])
        self.assertEqual(event_summary(None, estimate, {})["last_observation_frame"], 3)

    def test_uncertainty_uses_local_exposure_gap(self):
        timing = dict(t_true=np.array([0., .02, .02, .09, .11]),
                      is_dup=np.array([False, False, True, False, False]), effective_fps=50.)
        self.assertAlmostEqual(exposure_interval(timing, 3), .07)
        self.assertAlmostEqual(exposure_interval(timing, 4), .02)

    def test_interpolation_checks_both_anchors_and_propagates_pixel_error(self):
        import cv2
        met = StumpMetrology.__new__(StumpMetrology)
        met.pitch_length_m = self.cal["pitch_length_m"]
        met.world_pts = icc_stump_world_points(met.pitch_length_m)
        met.batter_region = None
        rv, tv = self.cal["rvecs"][0], self.cal["tvecs"][0]
        K = self.cal["K"]
        xy = cv2.projectPoints(met.world_pts, rv, tv, K, None)[0][:, 0]
        pose = dict(K=K, dist=np.zeros(4), f=K[0,0], k1=0., rvec=rv, tvec=tv,
                    reproj_2d=xy, rmse_px=1., cam_pos=np.zeros(3))
        frames = [np.zeros((1280,720,3), np.uint8)]*3
        def assemble(error):
            anchors = {0: pose, 2: dict(pose, reproj_2d=xy+[error, 0])}
            with patch("drs_core.pose_tracking.extend_poses", return_value={}):
                return met._assemble(frames, [None, np.eye(2,3), np.eye(2,3)], anchors,
                                     30., 2, False, [0,2], [0,2])
        self.assertFalse(assemble(30.)["valid_pose"][1])
        cal = assemble(4.)
        cal["quality"] = dict(max_wicket_sigma_px=.5)
        track = dict(r_stumps=[0., met.pitch_length_m, .3])
        self.assertTrue(cal["valid_pose"][1])
        self.assertGreater(calibration_error(cal, track, 1), calibration_error(cal, track, 0))

    def test_reviewed_depth_constraint_and_wicket_plane_uncertainty(self):
        cal, timing, rows, _, _ = generated_delivery(30)
        cal["quality"] = dict(grade="measured", max_wicket_sigma_px=.5, max_focal_relative_sigma=.01)
        end = max(rows)
        with self.assertRaises(ValueError):
            RK4DragPhysicsDRS(contact_depth_m=1., contact_depth_sigma_m=.1)
        solver = RK4DragPhysicsDRS(contact_frame=end)
        seed = fit_elevated(rows, cal, timing, solver)
        free = solver.fit_joint_drs(seed, rows, cal, timing)
        depth = free["impact_dist_from_stumps_m"] + .05
        solver = RK4DragPhysicsDRS(contact_frame=end, contact_depth_m=depth, contact_depth_sigma_m=.02)
        fit = solver.fit_joint_drs(seed, rows, cal, timing)
        self.assertLess(abs(fit["measured_depth"]["residual_m"]), .05)
        self.assertGreater(fit["uncertainty"]["half_frame_y_m"], .1)
        self.assertGreaterEqual(fit["uncertainty"]["impact_sigma_z_m"], 0)
        fit["uncertainty"]["impact_sigma_y_m"] = 2.
        facts = dict(first_contact="pad", hand="RHB", delivery="legal", frame=end, shot="played")
        result = validate_lbw(fit, cal, facts, {})
        self.assertIsNone(result["decision"])
        self.assertIn("Contact uncertainty overlaps wicket plane or ground", result["reasons"])
        del fit["uncertainty"]["impact_sigma_z_m"]
        self.assertIsNone(validate_lbw(fit, cal, facts, {})["decision"])

    def test_airborne_height_is_only_a_screen(self):
        for height, waist, status in [(1.4, 1., "candidate"), (1., 1., "withheld"),
                                      (.7, 1., "below"), (1.4, None, "withheld")]:
            passage = Passage(3, .05, (1.2, 18.9, height), .03, (2, 4), .05)
            result = wide(DeliveryEvidence(passage=passage), ReviewFacts(), .89,
                          options=WideOptions(waist_height_m=waist), full_toss=True, provisional=True)
            self.assertEqual(result["high_full_toss"]["status"], status)
            self.assertIsNone(result["high_full_toss"]["decision"])
            self.assertIsNone(result["decision"])
