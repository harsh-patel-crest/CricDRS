import json
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from drs_core.visual_recovery import needs_zoom, record_visual, zoom_turn
from drs_core.ball_input import ball_crop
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

    def test_needs_zoom_triggers_on_early_post_bounce_dropoff(self):
        cal, timing, first, bounce, _ = generated_delivery(30)
        k = int(bounce * 30)
        # 3 consecutive outgoing points span only ~0.10s while camera poses continue.
        track = dict(
            incoming=[first[i][0] for i in range(k + 1)],
            outgoing=[first[i][0] for i in range(k + 1, k + 4)],
            bounce_frame=k,
        )
        self.assertFalse(needs_zoom(track, timing))
        self.assertTrue(needs_zoom(track, timing, cal=cal, window=(0, k + 12)))

    def test_zoom_prioritizes_missing_gap_over_existing_outgoing(self):
        cal, timing, first, bounce, _ = generated_delivery(30)
        k = int(bounce * 30)
        # Existing outgoing hits at k+1 and k+4 -> k+2, k+3 are the missing gap.
        out = [first[k + 1][0], first[k + 4][0]]
        track = dict(incoming=[first[i][0] for i in range(k + 1)], outgoing=out, bounce_frame=k)
        report = {}
        candidates = {i: first[i] for i in range(k + 1)}
        candidates[k + 1] = first[k + 1]
        candidates[k + 4] = first[k + 4]
        with patch("drs_core.visual_recovery._search", return_value=[]) as search, \
             patch("drs_core.visual_recovery.visual_flight", return_value=track):
            zoom_turn([None] * 30, cal, timing, candidates, object(), track, report, (0, k + 8))
        searched_frames = [call.args[4] for call in search.call_args_list]
        self.assertEqual(searched_frames[:2], [k + 2, k + 3])
        self.assertNotIn(k + 1, searched_frames)
        self.assertNotIn(k + 4, searched_frames)
        self.assertTrue(all(call.kwargs.get("refine") is False for call in search.call_args_list))

    def test_ball_crop_3frame_skips_duplicate_and_warps_motion(self):
        frames = [np.zeros((64, 64, 3), np.uint8) for _ in range(5)]
        # Distinct intensities on real exposures 0, 2, 4; frames 1 and 3 are duplicates of 2.
        frames[0][:] = 40
        frames[1][:] = 120
        frames[2][:] = 120
        frames[3][:] = 120
        frames[4][:] = 210
        timing = dict(t_true=np.array([0.0, 1.0, 1.0, 1.0, 2.0]), is_dup=np.array([False, True, False, True, False]))
        cal = dict(frame_motion=[None, np.array([[1, 0, 0], [0, 1, 0]], np.float32)] * 5)
        crop = ball_crop(frames, 2, (16, 16, 48, 48), mode="3frame", cal=cal, timing=timing)
        self.assertEqual(int(crop[0, 0, 0]), 40)
        self.assertEqual(int(crop[0, 0, 1]), 120)
        self.assertEqual(int(crop[0, 0, 2]), 210)

    def test_incoming_gap_triggers_needs_zoom_and_searches_gap_first(self):
        cal, timing, first, bounce, _ = generated_delivery(30)
        k = int(bounce * 30)
        # Drop 3 consecutive incoming frames to create a > 0.10s gap before lead[-1].
        gap_frames = [k - 3, k - 2, k - 1]
        lead = [first[i][0] for i in range(k + 1) if i not in gap_frames]
        out = [first[i][0] for i in range(k + 1, k + 5)]
        track = dict(incoming=lead, outgoing=out, bounce_frame=k)
        self.assertTrue(needs_zoom(track, timing))
        self.assertTrue(needs_zoom(track, timing, cal=cal, window=(0, k + 8)))
        report = {}
        candidates = {p["frame"]: [p] for p in lead + out}
        with patch("drs_core.visual_recovery._search", return_value=[]) as search, \
             patch("drs_core.visual_recovery.visual_flight", return_value=track):
            zoom_turn([None] * 30, cal, timing, candidates, object(), track, report, (0, k + 8))
        searched_frames = [call.args[4] for call in search.call_args_list]
        self.assertEqual(searched_frames[:3], gap_frames)
        self.assertTrue(all(k - 3 <= f <= k - 1 for f in searched_frames[:3]))

    def test_turns_rejections_log_without_changing_results(self):
        from drs_core.elevated import turns
        cal, timing, first, bounce, _ = generated_delivery(30)
        k = int(bounce * 30)
        chain = [first[i][0] for i in range(k + 4) if i not in (k - 3, k - 2, k - 1)]
        base = list(turns(chain, cal, timing, RK4DragPhysicsDRS().pitch_length_m))
        rejects = []
        logged = list(turns(chain, cal, timing, RK4DragPhysicsDRS().pitch_length_m, rejections=rejects))
        self.assertEqual(len(base), len(logged))
        self.assertTrue(any("max_gap" in r["reason"] for r in rejects))
        json.dumps(rejects, allow_nan=False)

