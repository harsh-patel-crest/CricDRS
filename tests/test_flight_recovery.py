"""Independent turn recovery and the boundary between review and DRS."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

import run_auto
from drs_core.bundle import check_bundle
from drs_core.elevated import fit_elevated
from drs_core.flight_recovery import (_search, bridge_pixels, departures, incoming_paths,
                                      recover_flight)
from drs_core.metrology import TrackingUnavailable
from drs_core.physics_drs import RK4DragPhysicsDRS, tracking_issues
from drs_core.portrait import PortraitReplay
from drs_core.recovery import analyze
from drs_core.short_flight import estimate_flight, incoming_review
from test_elevated import generated_delivery


class FlightRecoveryTests(TestCase):
    def setUp(self):
        self.cal, self.timing, self.first, self.hit, self.bounce = generated_delivery(30, pan=.0001)
        self.frames = [np.zeros((1280, 720, 3), np.uint8)]*30
        self.solver = RK4DragPhysicsDRS()
        self.last = int(self.hit*30)
        self.lead = [self.first[i][0] for i in range(self.last+1)]
        self.post = [self.first[i][0] for i in range(self.last+1, self.last+3)]

    def recover(self, count, estimated=True):
        points = {i: row for i, row in self.first.items() if i <= self.last+count}
        return recover_flight(self.frames, self.cal, self.timing, points,
                              None, self.solver, {}, estimated)

    def test_short_tracks_are_measurement_limited(self):
        for count in (1, 2):
            with self.subTest(count=count):
                fit, review = self.recover(count)
                self.assertIsNone(fit)
                self.assertEqual(review["outgoing_count"], count)
                self.assertEqual(review["last_observation_frame"], self.last+count)
                self.assertEqual(review["decision_basis"], "estimated_only")
                self.assertNotIn("projected_to_stumps", review["curves_3d"])
                self.assertNotIn("verdict", review)
                self.assertGreater(review["sensitivity"]["plausible_fits"], 0)
                with self.assertRaisesRegex(ValueError, "Estimated"):
                    check_bundle(dict(tracking_status="estimated", drs=None), None)
                replay = PortraitReplay(self.frames, self.cal, dict(nominal_fps=30), review, 360)
                self.assertEqual(len(replay.sprites), 4)
                self.assertEqual(replay.review.cards["decision"], "UMPIRE'S CALL")
                self.assertEqual(replay.draw(9.).shape, (640, 360, 3))

    def test_no_estimation_without_opt_in_or_evidence(self):
        self.assertEqual(self.recover(2, False), (None, None))
        self.assertEqual(self.recover(0), (None, None))
        for point in self.post:
            point["source"] = "recovery_motion"
        self.assertIsNone(estimate_flight(self.lead, self.post, self.hit, self.bounce,
                                          self.cal, self.timing, self.solver))

    def test_longer_run_must_pass_existing_drs_checks(self):
        fit, estimate = self.recover(5)
        self.assertIsNone(estimate)
        self.assertFalse(tracking_issues(fit, self.cal))
        self.assertLess(abs(fit["t_bounce_abs"]-self.hit), .02)

    def test_no_double_counting_and_no_cuts(self):
        def try_review():
            return estimate_flight(self.lead, self.post, self.hit, self.bounce,
                                   self.cal, self.timing, self.solver)
        self.timing["is_dup"][self.last+1] = True
        self.assertIsNone(try_review())
        self.timing["is_dup"][self.last+1] = False
        self.cal["motion_breaks"] = [self.last]
        self.assertIsNone(try_review())
        self.cal["motion_breaks"] = []
        self.cal["valid_pose"][self.last-1] = False
        self.assertIsNone(try_review())
        self.cal["valid_pose"][:] = True
        self.cal["alignment_only"] = True
        self.assertIsNone(try_review())

    def test_descending_endpoint_survives_deflection_and_clutter(self):
        for i in range(self.last+1, self.last+6):
            self.first[i] = [dict(self.first[i][0], u=50+i*8, v=420)]
        self.first[self.last].insert(0, dict(self.first[self.last][0], u=120, conf=.99))
        paths = incoming_paths(self.first, self.cal, self.timing)
        self.assertEqual(paths[0][1][-1], self.first[self.last][-1])
        self.assertEqual(paths[0][1][0]["frame"], 0)

    def test_incoming_only_stops_before_occlusion(self):
        pre = fit_elevated(self.first, self.cal, self.timing, self.solver)
        review = incoming_review(pre, self.cal, self.timing, self.solver)
        self.assertEqual(review["outgoing_count"], 0)
        self.assertEqual(review["curves_3d"]["post_bounce"], [])
        self.assertEqual(review["last_observation_frame"], pre["pre_inliers"][-1]["frame"])
        replay = PortraitReplay(self.frames, self.cal, dict(nominal_fps=30), review, 360)
        self.assertEqual(replay.draw(4.).shape, (640, 360, 3))

    def test_adaptive_scales_preserve_one_vote_per_exposure(self):
        def detector(perc, patch, rect, scale, size, index, diff):
            return [dict(frame=index, source="recovery_yolo", u=200., v=300.,
                         sigma=2., conf=.6, scale=scale)]
        report = {}
        with patch("drs_core.flight_recovery.detector_hits", side_effect=detector):
            for size in (6., 16.):
                hits = _search(self.frames, self.cal, self.timing, object(), 5,
                               [200., 300.], size, report)
                self.assertEqual(len(hits), 1)
        self.assertEqual([r["scales"] for r in report["turn_search"]], [[1, 4], [1, 2]])

    def test_tight_crop_must_agree_with_measured_motion(self):
        _, path, size = incoming_paths({i: row for i, row in self.first.items()
                                       if i <= self.last}, self.cal, self.timing)[0]
        motion = dict(self.post[0], source="recovery_motion")
        for offset in (0., size):
            def search(*args, refine=False):
                if args[4] != self.last+1:
                    return []
                if refine:
                    return [dict(motion, source="recovery_yolo", u=motion["u"]+offset)]
                return [motion]
            with patch("drs_core.flight_recovery._search", side_effect=search):
                branches = departures(self.frames, self.cal, self.timing,
                                      {self.last+2: [self.post[1]]}, object(), path, size, {})
            self.assertEqual(len(branches[0]), 2)
            hit = branches[0][0]
            self.assertEqual(hit.get("motion_confirmed", False), offset == 0.)
            self.assertEqual(hit["source"], "recovery_motion" if offset else "recovery_yolo")

    def test_auto_runner_reports_review_without_impact_or_validated_bundle(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("delivery.mp4", "best.pt", "calibration.tflite"):
                (folder/name).touch()
            def estimated(cmd):
                self.assertIn("--allow-estimated", cmd)
                (folder/"delivery_estimated_3d.mp4").touch()
                data = dict(tracking_result="ESTIMATED", drs=None,
                            recovery=dict(stage="incoming flight", failure="Short track",
                                          estimate=dict(curves_3d={}, incoming_count=12, outgoing_count=2)))
                (folder/"delivery_bundle.json").write_text(json.dumps(data))
            args = SimpleNamespace(model_dir=folder, batter_hand="RHB", pitch_length=20.12,
                                   lens="auto", check=False, width=720)
            with patch("run_drs_poc.main", side_effect=estimated), patch("run_zoom.run") as zoom:
                zoom.return_value = SimpleNamespace(partial_approach=True, frame=32, method="swing")
                result = run_auto.assess(folder/"delivery.mp4", folder, args)
                self.assertIsNone(zoom.call_args.args[0].bundle)
            self.assertEqual(result["drs"], "ESTIMATED")
            self.assertEqual(result["outgoing_count"], 2)
            self.assertEqual(result["estimated_3d"], str(folder/"delivery_estimated_3d.mp4"))
            self.assertNotIn("impact_frame", result)

    def test_flow_requires_actual_pixels_on_both_sides(self):
        frames = [np.full((100, 150, 3), 160, np.uint8) for _ in range(3)]
        cal = dict(H=100, W=150, valid_pose=[True]*3, frame_motion=[None]+[np.eye(2, 3)]*2,
                   K=np.eye(3), rvecs=np.zeros((3, 3)), tvecs=np.array([[0., 0., 1.]]*3))
        timing = dict(t_true=np.arange(3)/30, is_dup=np.zeros(3, bool))
        a = dict(frame=0, u=40, v=50, source="winA")
        b = dict(frame=2, u=100, v=50, source="winA")
        for image, x in zip(frames, [40, 72, 100]):
            cv2.circle(image, (x, 50), 5, (25, 35, 145), -1)
        def bridge():
            return bridge_pixels(frames, cal, timing, None, a, b, 10., {})
        hits = bridge()
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["flow_verified"])
        self.assertAlmostEqual(hits[0]["u"], 72., delta=.5)
        cal["motion_breaks"] = [1]
        self.assertEqual(bridge(), [])
        cal["motion_breaks"] = []
        frames[1].fill(160)
        self.assertEqual(bridge(), [])

    def test_recovery_modes_keep_valid_fits_and_respect_off(self):
        args = SimpleNamespace(recovery="off", allow_estimated=True)
        params = (args, None, self.frames, self.cal, 30, self.timing, None,
                  self.solver, self.first, None, {})
        with patch("drs_core.recovery._standard_analysis") as original, \
                patch("drs_core.flight_recovery.recover_flight") as retry:
            original.side_effect = TrackingUnavailable("lost")
            with self.assertRaises(TrackingUnavailable):
                analyze(*params)
            args.recovery = "auto"
            original.side_effect = None
            original.return_value = ({"success": True}, None)
            self.assertEqual(analyze(*params), original.return_value)
            retry.assert_not_called()

    def test_first_rebound_can_look_level_at_lower_frame_rates(self):
        for fps in (24, 25):
            with self.subTest(fps=fps):
                cal, timing, first, hit, _ = generated_delivery(fps, pan=.0001)
                first = {i: row for i, row in first.items() if i <= int(hit*fps)+2}
                fit, review = recover_flight(self.frames[:fps], cal, timing, first,
                                             None, self.solver, {}, True)
                self.assertIsNone(fit)
                self.assertEqual(review["outgoing_count"], 2)
                self.assertLess(abs(review["t_bounce_abs"]-hit), .5/fps)
