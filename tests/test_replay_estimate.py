import json
import math
from unittest import TestCase

from drs_core.replay_estimate import estimate_replay


def _pt(frame, u, v, conf=0.65, source="yolo"):
    return {
        "frame": frame,
        "u": float(u),
        "v": float(v),
        "confidence": float(conf),
        "source": source,
    }


def _assert_json_safe_schema(tc, result, measured_frames, frame_count):
    encoded = json.dumps(result, allow_nan=False)
    decoded = json.loads(encoded)
    tc.assertEqual(set(decoded.keys()), {"mode", "reason", "estimated", "bounce_frame"})
    tc.assertIn(decoded["mode"], {"rebound", "no_bounce_candidate", "insufficient_evidence"})
    tc.assertIsInstance(decoded["reason"], str)
    tc.assertTrue(decoded["reason"])
    bf = decoded["bounce_frame"]
    if decoded["mode"] == "rebound":
        tc.assertIsInstance(bf, int)
        tc.assertGreaterEqual(bf, 0)
        tc.assertLess(bf, frame_count)
    else:
        tc.assertIsNone(bf)

    est = decoded["estimated"]
    tc.assertIsInstance(est, list)
    prev_f = -1
    for p in est:
        tc.assertEqual(set(p.keys()), {"frame", "u", "v"})
        tc.assertIsInstance(p["frame"], int)
        tc.assertGreaterEqual(p["frame"], 0)
        tc.assertLess(p["frame"], frame_count)
        tc.assertGreater(p["frame"], prev_f)
        tc.assertNotIn(p["frame"], measured_frames)
        tc.assertTrue(math.isfinite(p["u"]))
        tc.assertTrue(math.isfinite(p["v"]))
        prev_f = p["frame"]


class ReplayEstimateTests(TestCase):
    def test_empty_and_invalid_inputs_return_insufficient_evidence(self):
        for pts, fps, fc in [
            ([], 30.0, 30),
            (None, 30.0, 30),
            ([_pt(1, 100, 100)], 0.0, 30),
            ([_pt(1, 100, 100)], -30.0, 30),
            ([_pt(1, 100, 100)], float("nan"), 30),
            ([_pt(1, 100, 100)], 30.0, 0),
            (
                [
                    _pt(0, float("nan"), 100),
                    _pt(1, 100, float("inf")),
                    _pt(-1, 100, 120),
                    _pt(50, 100, 140),
                ],
                30.0,
                30,
            ),
        ]:
            res = estimate_replay(pts, fps, fc)
            self.assertEqual(res["mode"], "insufficient_evidence")
            self.assertIsNone(res["bounce_frame"])
            self.assertEqual(res["estimated"], [])
            json.dumps(res, allow_nan=False)

    def test_short_descending_track_is_insufficient_evidence(self):
        fps = 30.0
        pts = [_pt(f, 300 + 2 * f, 150 + 10 * f) for f in range(5)]
        res = estimate_replay(pts, fps, 20)
        self.assertEqual(res["mode"], "insufficient_evidence")
        self.assertIsNone(res["bounce_frame"])
        self.assertEqual(res["estimated"], [])
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 20)

    def test_supported_rebound_with_gaps_and_bounded_continuation(self):
        fps = 30.0
        # Descending frames 0..6 (gap at 3), bounce near 6.5, rising frames 7..10 (gap at 8)
        in_pts = []
        for f in (0, 1, 2, 4, 5, 6):
            t = f / fps
            u = 320.0 + 90.0 * t
            v = 200.0 + 500.0 * t + 300.0 * t * t
            in_pts.append(_pt(f, u, v, conf=0.75))
        t_b = 6.4 / fps
        u_b = 320.0 + 90.0 * t_b
        v_b = 200.0 + 500.0 * t_b + 300.0 * t_b * t_b
        out_pts = []
        for f in (7, 9, 10, 11):
            dt = f / fps - t_b
            u = u_b + 85.0 * dt
            v = v_b - 420.0 * dt + 280.0 * dt * dt
            out_pts.append(_pt(f, u, v, conf=0.7))

        pts = out_pts + in_pts  # unsorted input should still work
        frame_count = 30
        res = estimate_replay(pts, fps, frame_count)
        measured = {p["frame"] for p in pts}
        _assert_json_safe_schema(self, res, measured, frame_count)

        self.assertEqual(res["mode"], "rebound")
        self.assertIn(res["bounce_frame"], (6, 7))
        est_frames = [p["frame"] for p in res["estimated"]]
        self.assertIn(3, est_frames)  # incoming gap fill
        self.assertIn(8, est_frames)  # outgoing gap fill
        # Short bounded continuation after frame 11 (<= 3 frames for rebound)
        cont = [f for f in est_frames if f > 11]
        self.assertTrue(1 <= len(cont) <= 3)

    def test_smooth_full_toss_is_no_bounce_candidate_not_forced_rebound(self):
        fps = 30.0
        # Frames 0..9 with gap at 4, smooth gravity-accelerating curve
        pts = []
        for f in (0, 1, 2, 3, 5, 6, 7, 8, 9):
            t = f / fps
            u = 360.0 + 55.0 * t + 20.0 * t * t
            v = 180.0 + 380.0 * t + 450.0 * t * t
            pts.append(_pt(f, u, v, conf=0.6))

        frame_count = 12  # only 2 frames left for continuation
        res = estimate_replay(pts, fps, frame_count)
        measured = {p["frame"] for p in pts}
        _assert_json_safe_schema(self, res, measured, frame_count)

        self.assertEqual(res["mode"], "no_bounce_candidate")
        self.assertIsNone(res["bounce_frame"])
        self.assertIn("candidate", res["reason"].lower())
        est_frames = [p["frame"] for p in res["estimated"]]
        self.assertEqual(est_frames, [4, 10, 11])
        # Gap fill should stay smoothly between frames 3 and 5
        gap_pt = res["estimated"][0]
        self.assertGreater(gap_pt["v"], pts[3]["v"])
        self.assertLess(gap_pt["v"], pts[4]["v"])

    def test_arched_no_bounce_full_toss_with_convex_gravity_arc(self):
        fps = 30.0
        # Released slightly upward, curves smoothly downward under gravity (v'' > 0)
        pts = []
        for f in range(12):
            t = f / fps
            u = 340.0 + 60.0 * t
            v = 260.0 - 150.0 * t + 950.0 * t * t
            pts.append(_pt(f, u, v, conf=0.7))

        res = estimate_replay(pts, fps, 30)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 30)
        self.assertEqual(res["mode"], "no_bounce_candidate")
        self.assertIsNone(res["bounce_frame"])

    def test_single_trailing_rising_point_is_never_forced_into_bounce_or_full_toss(self):
        fps = 30.0
        pts = [_pt(f, 320 + 2 * f, 200 + 14 * f, conf=0.8) for f in range(8)]
        pts.append(_pt(8, 336, 200 + 14 * 7 - 12, conf=0.85))
        res = estimate_replay(pts, fps, 25)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 25)
        self.assertEqual(res["mode"], "insufficient_evidence")
        self.assertIsNone(res["bounce_frame"])
        self.assertEqual(res["estimated"], [])

    def test_weak_low_confidence_two_point_turn_is_insufficient_evidence(self):
        fps = 30.0
        pts = [_pt(f, 320 + 2 * f, 200 + 15 * f, conf=0.7) for f in range(7)]
        pts.append(_pt(7, 334, 290 - 12, conf=0.10))
        pts.append(_pt(8, 336, 290 - 25, conf=0.12))
        res = estimate_replay(pts, fps, 25)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 25)
        self.assertEqual(res["mode"], "insufficient_evidence")
        self.assertIsNone(res["bounce_frame"])

    def test_strong_high_confidence_two_point_rebound_accepted_without_continuation(self):
        fps = 30.0
        in_pts = [_pt(f, 320 + 2.5 * f, 200 + 18 * f, conf=0.85) for f in range(7)]
        base_u, base_v = in_pts[-1]["u"], in_pts[-1]["v"]
        out_pts = [
            _pt(7, base_u + 2.5, base_v - 14.0, conf=0.82),
            _pt(8, base_u + 5.0, base_v - 27.0, conf=0.80),
        ]
        pts = in_pts + out_pts
        res = estimate_replay(pts, fps, 25)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 25)
        self.assertEqual(res["mode"], "rebound")
        self.assertEqual(res["bounce_frame"], 6)
        # No extrapolation past a 2-point tentative turn when there are no internal gaps
        self.assertEqual(res["estimated"], [])

    def test_large_internal_gap_prevents_no_bounce_claim(self):
        fps = 30.0
        # Gap between frame 4 and frame 10 is 0.20s > 0.14s
        pts = [_pt(f, 300 + 2 * f, 160 + 12 * f, conf=0.75) for f in (0, 1, 2, 3, 4, 10, 11, 12, 13)]
        res = estimate_replay(pts, fps, 25)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 25)
        self.assertEqual(res["mode"], "insufficient_evidence")
        self.assertIsNone(res["bounce_frame"])

    def test_end_deceleration_is_insufficient_evidence(self):
        fps = 30.0
        # Drops fast then abruptly slows/flattens
        vs = [180, 200, 222, 246, 270, 294, 296, 297]
        pts = [_pt(f, 320 + 2 * f, v, conf=0.75) for f, v in enumerate(vs)]
        res = estimate_replay(pts, fps, 25)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 25)
        self.assertEqual(res["mode"], "insufficient_evidence")
        self.assertIsNone(res["bounce_frame"])

    def test_duplicate_frames_keep_highest_confidence_and_no_duplicates_in_estimated(self):
        fps = 30.0
        pts = [_pt(f, 350 + 2 * f, 180 + 16 * f, conf=0.7) for f in range(9)]
        # Add bogus low-confidence duplicate on frame 4
        pts.append(_pt(4, 10.0, 10.0, conf=0.05))
        res = estimate_replay(pts, fps, 20)
        measured = {p["frame"] for p in pts}
        _assert_json_safe_schema(self, res, measured, 20)
        self.assertEqual(res["mode"], "no_bounce_candidate")
        # Bounded continuation capped at 4 frames (at 30 fps round(0.10*30)=3)
        self.assertEqual([p["frame"] for p in res["estimated"]], [9, 10, 11])

    def test_static_points_and_noisy_jitter_return_insufficient_evidence(self):
        fps = 30.0
        static_pts = [_pt(f, 300 + (f % 2), 300, conf=0.8) for f in range(10)]
        self.assertEqual(estimate_replay(static_pts, fps, 20)["mode"], "insufficient_evidence")

        noisy_pts = [
            _pt(f, 300 + 2 * f + (18 if f % 2 else -18), 200 + 14 * f + (16 if f % 2 else -16), conf=0.6)
            for f in range(10)
        ]
        res = estimate_replay(noisy_pts, fps, 20)
        _assert_json_safe_schema(self, res, {p["frame"] for p in noisy_pts}, 20)
        self.assertEqual(res["mode"], "insufficient_evidence")

    def test_high_fps_bounds_continuation_and_fills_physical_gap(self):
        fps = 60.0
        frames = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14]  # 0.067s gap (frames 5,6,7)
        pts = []
        for f in frames:
            t = f / fps
            pts.append(_pt(f, 340 + 80 * t, 180 + 420 * t + 500 * t * t, conf=0.7))
        res = estimate_replay(pts, fps, 40)
        _assert_json_safe_schema(self, res, set(frames), 40)
        self.assertEqual(res["mode"], "no_bounce_candidate")
        est_frames = [p["frame"] for p in res["estimated"]]
        self.assertTrue({5, 6, 7}.issubset(est_frames))
        cont = [f for f in est_frames if f > 14]
        self.assertTrue(1 <= len(cont) <= 4)

    def test_rebound_with_gap_at_bounce_fills_hinge_frame(self):
        fps = 30.0
        # Bounce falls inside missing frame 6 between incoming 0..5 and outgoing 7..10
        t_b = 6.0 / fps
        u_b, v_b = 340.0, 320.0
        in_pts = [
            _pt(f, u_b - 90.0 * (t_b - f / fps), v_b - 480.0 * (t_b - f / fps), conf=0.8)
            for f in range(6)
        ]
        out_pts = [
            _pt(f, u_b + 85.0 * (f / fps - t_b), v_b - 390.0 * (f / fps - t_b), conf=0.78)
            for f in (7, 8, 9, 10)
        ]
        pts = in_pts + out_pts
        res = estimate_replay(pts, fps, 25)
        _assert_json_safe_schema(self, res, {p["frame"] for p in pts}, 25)
        self.assertEqual(res["mode"], "rebound")
        est_by_f = {p["frame"]: p for p in res["estimated"]}
        self.assertIn(6, est_by_f)
        self.assertAlmostEqual(est_by_f[6]["v"], v_b, delta=6.0)

