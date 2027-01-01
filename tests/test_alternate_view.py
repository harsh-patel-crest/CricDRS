import unittest
from unittest.mock import patch

import numpy as np

from drs_core.camera_recovery import alternate_view
from drs_core.landmarks import Observation
from drs_core.metrology import TrackingUnavailable


def _obs(frames):
    return Observation(np.zeros(2), 1., "stump", tuple(frames))


class AlternateViewTests(unittest.TestCase):
    def setUp(self):
        self.frames = list(range(100))
        self.original = dict(W=360, H=640, K=np.diag([540., 540., 1.]),
                             motion_breaks=[20, 21, 22, 85], valid_pose=np.arange(100) < 20,
                             frame_motion=[None] * 100)
        self.report = {}
        self.candidate = dict(W=360, H=640, K=np.diag([720., 720., 1.]),
                              keyframes={2: {"landmarks": [{"frames": [1, 2]}],
                                             "observations": {0: _obs((1, 2))}}, 40: {}},
                              valid_pose=np.ones(63, bool), rvecs=np.ones((63, 3)),
                              tvecs=np.ones((63, 3)), tracked_from={3: 2}, quality={},
                              fallback_frames=[2], rejected_frames=[0], valid_frame_span=[0, 62])

    def retry(self, *, report=None):
        return alternate_view(None, self.frames, 30, self.original, None, "auto",
                              self.report if report is None else report, "auto",
                              {("model", 26): "local", ("model", 7): "other"})

    @patch("drs_core.camera_recovery.calibrate")
    def test_local_measurements_original_timing(self, fit):
        fit.return_value = self.candidate
        result = self.retry()
        self.assertEqual(fit.call_args.args[1], list(range(22, 85)))
        cache = fit.call_args.kwargs["cache"]
        self.assertEqual(cache["model", 4], "local")
        self.assertNotIn(("model", 7), cache)
        self.assertEqual(result["valid_frame_span"], [22, 84])
        self.assertEqual(np.flatnonzero(result["valid_pose"]).tolist(), list(range(22, 85)))
        self.assertEqual(result["tracked_from"], {25: 24})
        self.assertEqual(result["keyframes"][24]["landmarks"][0]["frames"], [23, 24])
        self.assertEqual(result["keyframes"][24]["observations"][0].frames, (23, 24))
        self.assertEqual(result["rvecs"].shape, (100, 3))
        self.assertEqual(self.original["valid_pose"].sum(), 20)

    @patch("drs_core.camera_recovery.calibrate")
    def test_tries_next_span_and_preserves_initial_failure(self, fit):
        self.original["motion_breaks"] = [20, 45, 70]
        self.original["valid_pose"] = np.arange(100) < 20
        short = dict(self.candidate, keyframes={1: {}, 10: {}},
                     valid_pose=np.ones(25, bool), rvecs=np.ones((25, 3)),
                     tvecs=np.ones((25, 3)), tracked_from={}, fallback_frames=[],
                     rejected_frames=[], valid_frame_span=[0, 24])

        def fake_calibrate(_met, seg, *_args, **kwargs):
            report = kwargs["cache"]
            del report
            if len(seg) == 30:
                raise TrackingUnavailable("cut")
            return short

        report = {"initial_failure": "original"}
        fit.side_effect = fake_calibrate
        result = self.retry(report=report)
        self.assertEqual(fit.call_count, 2)
        self.assertEqual(fit.call_args_list[0].args[1], list(range(70, 100)))
        self.assertEqual(fit.call_args_list[1].args[1], list(range(20, 45)))
        self.assertEqual(result["valid_frame_span"], [20, 44])
        self.assertEqual(report["initial_failure"], "original")
        self.assertEqual(report["independent_view"], [20, 44])

    @patch("drs_core.active_pitch.batter_region", return_value=(10, 20, 30, 40))
    @patch("drs_core.camera_recovery.calibrate")
    def test_changed_batter_region_skips_stale_cache_and_updates_met(self, fit, region):
        from types import SimpleNamespace
        frames = [np.zeros((640, 360, 3), np.uint8)] * 100
        met = SimpleNamespace(batter_region=(1, 2, 3, 4))
        fit.return_value = self.candidate
        result = alternate_view(met, frames, 30, self.original, None, "auto",
                                self.report, "auto", {("model", 26): "stale"}, pose=object())
        self.assertIsNotNone(result)
        self.assertEqual(region.call_count, 1)
        self.assertNotIn(("model", 4), fit.call_args.kwargs["cache"])
        self.assertEqual(met.batter_region, (10, 20, 30, 40))
        self.assertEqual(self.report["batter_region"], (10, 20, 30, 40))

    @patch("drs_core.camera_recovery.calibrate")
    def test_never_replaces_supported_view(self, fit):
        self.original["valid_pose"][30] = True
        self.assertIsNone(self.retry())
        self.original["motion_breaks"] = []
        self.assertIsNone(self.retry())
        fit.assert_not_called()

    @patch("drs_core.camera_recovery.calibrate")
    def test_rejects_weak_or_missing_measurements(self, fit):
        fit.return_value = dict(self.candidate, K=np.diag([2000., 2000., 1.]))
        self.assertIsNone(self.retry())
        fit.return_value = dict(self.candidate, alignment_only=True)
        self.assertIsNone(self.retry())
        fit.return_value = dict(self.candidate, keyframes={0: {}})
        self.assertIsNone(self.retry())
        fit.side_effect = TrackingUnavailable("no wickets")
        self.assertIsNone(self.retry())
