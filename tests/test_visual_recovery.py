import json
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from drs_core.visual_recovery import record_visual, zoom_turn
from drs_core.flight_recovery import recover_flight
from drs_core.physics_drs import RK4DragPhysicsDRS
from test_elevated import generated_delivery


class VisualRecoveryTests(TestCase):
    def test_short_rebounds_are_review_only(self):
        cal, timing, first, bounce, _ = generated_delivery(30)
        k = int(bounce*30)
        frames = [np.zeros((1280, 720, 3), np.uint8)]*30
        for count in (0, 1, 2):
            track = dict(incoming=[first[i][0] for i in range(k+1)],
                         outgoing=[first[i][0] for i in range(k+1, k+count+1)],
                         bounce_frame=k if count else None)
            report = {}
            record_visual(track, report)
            self.assertEqual(report["visual"]["outgoing"], count)
            json.dumps(report, allow_nan=False)
            with patch("drs_core.flight_recovery.incoming_paths", return_value=[]), \
                 patch("drs_core.flight_recovery.departures", return_value=[]):
                fit, review = recover_flight(frames, cal, timing, {}, None, RK4DragPhysicsDRS(),
                                             report, True, visual=track)
            self.assertIsNone(fit)
            if count:
                self.assertEqual(review["decision_basis"], "estimated_only")
                self.assertNotIn("verdict", review)
            else:
                self.assertIsNone(review)

    def test_zoom_does_not_fabricate_points_or_mutate_pass_one(self):
        cal, timing, first, bounce, _ = generated_delivery(30)
        k = int(bounce*30)
        timing["is_dup"][k+1] = True
        track = dict(incoming=[first[i][0] for i in range(k+1)], outgoing=[], bounce_frame=None)
        report = {}
        candidates = {i:first[i] for i in range(k+1)}
        with patch("drs_core.visual_recovery._search", return_value=[]) as search, \
             patch("drs_core.visual_recovery.visual_flight", return_value=track):
            result = zoom_turn([None]*30, cal, timing, candidates, object(), track, report, (0,k+5))
        self.assertIs(result,track)
        self.assertEqual(len(candidates), k+1)
        self.assertTrue(search.called)
        self.assertTrue(all(k+2 <= call.args[4] <= k+5 for call in search.call_args_list))
        self.assertEqual(report["visual_zoom_frames"],4)

