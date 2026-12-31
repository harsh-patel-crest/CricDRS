"""End-to-end guardrails for display paths versus physics input."""
from copy import deepcopy
import json
from unittest import TestCase

import numpy as np

from drs_core.recovery_video import draw_trajectory, GOLD
from drs_core.visual_recovery import needs_zoom, record_visual


class TrajectoryPipelineTests(TestCase):
    def test_zoom_checks_elapsed_gap_even_with_three_detections(self):
        for fps in (25, 60, 120):
            timing = {"t_true": np.arange(fps)/fps}
            track = dict(incoming=[dict(frame=0)], outgoing=[dict(frame=k) for k in (1,2,3)])
            self.assertFalse(needs_zoom(track, timing))
            track["outgoing"][-1] = dict(frame=2+round(.15*fps))
            self.assertTrue(needs_zoom(track, timing))

    def test_interpolation_is_not_detector_evidence(self):
        times = np.arange(20)/30
        timing = dict(t_true=times, is_dup=np.zeros(20,bool), effective_fps=30.)
        track = dict(incoming=[dict(frame=i, u=30+i*5, v=60+i*6+.2*i*i,
                                    conf=.9, source="winA") for i in range(14) if i != 6],
                     outgoing=[], bounce_frame=None)
        original = deepcopy(track)
        report = {}
        record_visual(track, report, timing, dict(W=400, H=300))
        self.assertEqual(track, original)
        self.assertNotIn(6, [p["frame"] for p in report["visual"]["points"]])
        path = report["trajectory_2d"]
        self.assertEqual(path["status"], "incoming")
        self.assertEqual([p["frame"] for p in path["points"] if p["interpolated"]], [6])
        self.assertIsNone(path["bounce_frame"])
        json.dumps(report, allow_nan=False)

    def test_overlay_leaves_long_gaps_and_unseen_future_blank(self):
        points = {i:dict(u=20+20*i, v=40, interpolated=i==1) for i in (0,1,2,6,7)}
        img = np.zeros((90,200,3),np.uint8)
        draw_trajectory(img, 6, points, 1, None)
        self.assertTrue(np.array_equal(img[40,25], GOLD))
        self.assertFalse(img[40,100].any())
        self.assertFalse(img[40,160].any())

    def test_unrelated_early_bend_cannot_replace_a_short_departure(self):
        from drs_core.trajectory_2d import build_trajectory
        t = np.arange(18)/30
        timing = dict(t_true=t, is_dup=np.zeros(len(t),bool), effective_fps=30.)
        pts = [dict(frame=i,u=60+5*i,v=160-10*abs(i-6),confidence=.95)
               for i in range(len(t))]
        visual = dict(points=pts, incoming=16, outgoing=2, status="tentative rebound", bounce_frame=15)
        path = build_trajectory(visual, timing, 480, 320)
        self.assertIsNone(path["bounce_frame"])
        self.assertTrue(all(p["frame"] <= 15 for p in path["points"]))
        visual.update(incoming=14, outgoing=4, status="observed rebound", bounce_frame=13)
        path = build_trajectory(visual, timing, 480, 320)
        self.assertIsNone(path["bounce_frame"])
