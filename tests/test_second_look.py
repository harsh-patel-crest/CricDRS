"""The whole-flight solver must not overwrite accepted evidence on a failed retry."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from drs_core.metrology import TrackingUnavailable
from drs_core.second_look import compare_bounce, second_look


class SecondLookTests(TestCase):
    def setUp(self):
        self.args = SimpleNamespace(reference_video=None)
        self.cal = dict(valid_pose=np.array([True, False]), valid_frame_span=[0, 0],
                        rvecs=np.zeros((2, 3)), tvecs=np.zeros((2, 3)), K=np.eye(3))
        self.report = dict(camera_profile="close", failure="No strict fit", estimate={"points": []})
        self.whole = dict(whole_flight=dict(status="full"), t_bounce_abs=.5,
                          r_bounce=[0., 13., .036], arrival_frame=1, image_turn_frame=0)
        self.perc = Mock()
        self.perc.detect_pass1_topk.return_value = {1: ["new"]}
        self.analyze = Mock(return_value=(None, None))

    def retry(self, error=None):
        return second_look(self.analyze, self.args, Mock(), [None, None], self.cal, 30, {},
                           self.perc, Mock(), {0: ["original"]}, None, self.report, error,
                           dict(camera_profile="close"))

    @staticmethod
    def extend(frames, cal, world, detect):
        cal["valid_pose"][1] = True
        cal["rvecs"][1, 0] = .1
        cal["tvecs"][1, 0] = .2
        return [1]

    def test_disagreement_flags_accepted_bounce_without_replacing_it(self):
        track = dict(r_bounce=[0., 15., .036], impact_frame=23)
        with patch("drs_core.second_look.whole_flight", return_value=(self.whole, None)):
            check = compare_bounce(track, {}, self.cal, {})
        self.assertTrue(check["review_required"])
        self.assertEqual(check["difference_m"], 2.)
        self.assertEqual(track, dict(r_bounce=[0., 15., .036], impact_frame=23))

    def test_failed_camera_trials_leave_original_estimate_and_pose_intact(self):
        def zoom(frames, cal, world, detect):
            cal["K"][0, 0] = 2.
            cal["median_rmse_px"] = 1.
            return dict(original_px=3., bounded_px=2.)

        estimate = self.report["estimate"]
        with patch("drs_core.camera_repair.bound_focal", side_effect=zoom), \
                patch("drs_core.camera_repair.extend_camera", side_effect=self.extend), \
                patch("drs_core.second_look.whole_flight", side_effect=[
                    (None, "too few observations"), (None, "bad zoom"), (None, "bad pose")]):
            fit, _, candidates = self.retry()
        self.assertIsNone(fit)
        self.assertEqual(candidates, {0: ["original"]})
        self.assertEqual(self.report["second_look"]["result"], "declined")
        self.assertIs(self.report["estimate"], estimate)
        np.testing.assert_array_equal(self.cal["valid_pose"], [True, False])
        np.testing.assert_array_equal(self.cal["K"], np.eye(3))
        self.assertFalse(self.cal["rvecs"].any() or self.cal["tvecs"].any())

    def test_camera_extension_commits_only_supported_pose_and_candidates(self):
        with patch("drs_core.camera_repair.bound_focal", return_value=None), \
                patch("drs_core.camera_repair.extend_camera", side_effect=self.extend), \
                patch("drs_core.second_look.whole_flight", side_effect=[
                    (None, "too few observations"), (self.whole, None)]):
            fit, _, candidates = self.retry()
        self.assertIsNone(fit)
        self.assertIs(self.report["estimate"], self.whole)
        self.assertEqual(self.report["valid_frames"], 2)
        self.assertEqual(self.cal["valid_frame_span"], [0, 1])
        self.assertEqual(self.cal["rvecs"][1, 0], .1)
        self.assertEqual(candidates, {0: ["original"], 1: ["new"]})
        search = self.perc.detect_pass1_topk.call_args.args[1]
        np.testing.assert_array_equal(search["valid_pose"], [False, True])

    def test_cutoff_retry_must_agree_in_distance_and_time(self):
        self.report["delivery_window"] = {"end": 1}
        self.analyze.return_value = (dict(r_bounce=self.whole["r_bounce"], t_bounce_abs=.7), None)
        with patch("drs_core.second_look.whole_flight", return_value=(self.whole, None)):
            fit, _, _ = self.retry()
        self.assertIsNone(fit)
        self.assertIs(self.report["estimate"], self.whole)
        self.assertTrue(self.analyze.call_args.args[0].no_delivery_window)
        self.assertFalse(hasattr(self.args, "no_delivery_window"))

    def test_rejected_path_does_not_produce_an_estimate(self):
        self.cal["valid_pose"][:] = True
        with patch("drs_core.camera_repair.bound_focal", return_value=None), \
                patch("drs_core.second_look.whole_flight", return_value=(None, "impossible speed")), \
                self.assertRaisesRegex(TrackingUnavailable, "impossible speed"):
            self.retry()
        self.assertNotIn("estimate", self.report)
