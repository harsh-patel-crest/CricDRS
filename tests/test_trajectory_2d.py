import json
import math
from unittest import TestCase

import numpy as np

from drs_core.trajectory_2d import build_trajectory


def _make_timing(times, is_dup=None, fps=None):
    t = np.asarray(times, dtype=np.float64)
    if is_dup is None:
        dup = np.zeros(len(t), dtype=bool)
    else:
        dup = np.asarray(is_dup, dtype=bool)
    if fps is None:
        real_t = t[~dup]
        dts = np.diff(real_t)
        fps = float(1.0 / np.median(dts)) if len(dts) else 30.0
    return {"t_true": t, "is_dup": dup, "effective_fps": float(fps)}


def _make_visual(points, status="observed rebound", bounce_frame=None, incoming=None, outgoing=None):
    return {
        "basis": "2D only",
        "status": status,
        "incoming": incoming if incoming is not None else len(points),
        "outgoing": outgoing if outgoing is not None else 0,
        "bounce_frame": bounce_frame,
        "points": [
            {
                "frame": int(f),
                "u": float(u),
                "v": float(v),
                "source": "detector",
                "confidence": float(c),
            }
            for f, u, v, c in points
        ],
    }


def _rebound_curve(t, t_bounce, p0=(200.0, 120.0), v_in=(520.0, 920.0), v_out=(440.0, -560.0), g=420.0):
    """Exact piecewise-parabolic trajectory with sharp velocity flip at t_bounce."""
    t = np.asarray(t, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    v_in = np.asarray(v_in, dtype=np.float64)
    v_out = np.asarray(v_out, dtype=np.float64)
    acc = np.array([0.0, g], dtype=np.float64)
    p_b = p0 + v_in * t_bounce + 0.5 * acc * (t_bounce ** 2)
    out = np.empty((len(t), 2), dtype=np.float64)
    pre = t <= t_bounce
    dt_pre = t[pre]
    out[pre] = p0 + v_in * dt_pre[:, None] + 0.5 * acc * (dt_pre[:, None] ** 2)
    dt_post = t[~pre] - t_bounce
    out[~pre] = p_b + v_out * dt_post[:, None] + 0.5 * acc * (dt_post[:, None] ** 2)
    return out


def _assert_schema(tc, res):
    tc.assertEqual(set(res.keys()), {"status", "bounce_frame", "points"})
    tc.assertIn(res["status"], ("rebound", "incoming", "insufficient"))
    if res["status"] == "rebound":
        tc.assertIs(type(res["bounce_frame"]), int)
    else:
        tc.assertIsNone(res["bounce_frame"])
    encoded = json.dumps(res, allow_nan=False)
    tc.assertIsInstance(encoded, str)
    prev_f = -1
    for pt in res["points"]:
        tc.assertEqual(set(pt.keys()), {"frame", "u", "v", "interpolated"})
        tc.assertIs(type(pt["frame"]), int)
        tc.assertIs(type(pt["u"]), float)
        tc.assertIs(type(pt["v"]), float)
        tc.assertIs(type(pt["interpolated"]), bool)
        tc.assertTrue(math.isfinite(pt["u"]) and math.isfinite(pt["v"]))
        tc.assertGreater(pt["frame"], prev_f)
        prev_f = pt["frame"]


class Trajectory2DTests(TestCase):
    def test_clean_rebound_preserves_sharp_corner(self):
        fps = 30.0
        n = 20
        t = np.arange(n) / fps
        k = 10
        xy = _rebound_curve(t, t[k])
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n)]
        res = build_trajectory(_make_visual(pts, bounce_frame=k), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        self.assertEqual(res["bounce_frame"], k)
        self.assertEqual(len(res["points"]), n)
        for p in res["points"]:
            self.assertFalse(p["interpolated"])
            err = math.hypot(p["u"] - xy[p["frame"], 0], p["v"] - xy[p["frame"], 1])
            self.assertLess(err, 0.5)

    def test_rebound_between_frames_preserves_corner_without_hint(self):
        fps = 30.0
        n = 20
        t = np.arange(n) / fps
        t_bounce = (10.5) / fps
        xy = _rebound_curve(t, t_bounce)
        pts = [(i, xy[i, 0], xy[i, 1], 0.85) for i in range(n)]
        res = build_trajectory(_make_visual(pts, bounce_frame=None), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        self.assertEqual(res["bounce_frame"], 10)
        for p in res["points"]:
            err = math.hypot(p["u"] - xy[p["frame"], 0], p["v"] - xy[p["frame"], 1])
            self.assertLess(err, 0.8)

    def test_subframe_turn_selects_either_side_across_frame_rates(self):
        for fps in (24, 30, 50, 60, 120):
            for fraction in (.2, .8):
                with self.subTest(fps=fps, fraction=fraction):
                    times = np.arange(20)/fps
                    turn = (9 + fraction)/fps
                    xy = _rebound_curve(times, turn)
                    pts = [(i, x, y, .9) for i, (x, y) in enumerate(xy)]
                    path = build_trajectory(_make_visual(pts), _make_timing(times), 1280, 720)
                    self.assertEqual(path["bounce_frame"], int(np.argmin(abs(times-turn))))

    def test_smooth_parabolic_arc_is_not_misclassified_as_rebound(self):
        fps = 30.0
        n = 24
        t = np.arange(n) / fps
        # High smooth arc rising up, turning smoothly at apex, coming back down.
        u = 180.0 + 900.0 * t
        v = 560.0 - 1100.0 * t + 1400.0 * (t ** 2)
        pts = [(i, u[i], v[i], 0.9) for i in range(n)]
        res = build_trajectory(
            _make_visual(pts, status="observed rebound", bounce_frame=12),
            _make_timing(t, fps=fps),
            1280,
            720,
        )
        _assert_schema(self, res)
        self.assertEqual(res["status"], "incoming")
        self.assertIsNone(res["bounce_frame"])

    def test_unverified_short_rebounds_never_report_bounce(self):
        fps = 30.0
        t = np.arange(16) / fps
        k = 10
        xy = _rebound_curve(t, t[k])
        for post_count in (0, 1, 2):
            pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(k + 1 + post_count)]
            res = build_trajectory(
                _make_visual(pts, status="tentative rebound", bounce_frame=k, incoming=k + 1, outgoing=post_count),
                _make_timing(t, fps=fps),
                1280,
                720,
            )
            _assert_schema(self, res)
            self.assertEqual(res["status"], "incoming")
            self.assertIsNone(res["bounce_frame"])

        # Exact 3 valid post-bounce observations -> accepted.
        pts3 = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(k + 4)]
        res3 = build_trajectory(_make_visual(pts3, bounce_frame=k), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res3)
        self.assertEqual(res3["status"], "rebound")
        self.assertEqual(res3["bounce_frame"], k)

    def test_three_post_points_with_one_outlier_rejected_as_rebound(self):
        fps = 30.0
        t = np.arange(15) / fps
        k = 10
        xy = _rebound_curve(t, t[k])
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(k + 3)]
        pts.append((k + 3, xy[k + 3, 0] + 140.0, xy[k + 3, 1] - 110.0, 0.4))
        res = build_trajectory(
            _make_visual(pts, status="observed rebound", bounce_frame=k),
            _make_timing(t, fps=fps),
            1280,
            720,
        )
        _assert_schema(self, res)
        self.assertEqual(res["status"], "incoming")
        self.assertIsNone(res["bounce_frame"])
        self.assertNotIn(k + 3, [p["frame"] for p in res["points"]])

    def test_noisy_rebound_smoothing_beats_raw_observations(self):
        rng = np.random.default_rng(7)
        fps = 60.0
        n = 36
        t = np.arange(n) / fps
        k = 18
        xy = _rebound_curve(t, t[k])
        noisy = xy + rng.normal(0.0, 4.0, size=xy.shape)
        pts = [(i, noisy[i, 0], noisy[i, 1], 0.8) for i in range(n)]
        res = build_trajectory(_make_visual(pts, bounce_frame=k), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        self.assertLessEqual(abs(res["bounce_frame"] - k), 1)
        fit_errs = [math.hypot(p["u"] - xy[p["frame"], 0], p["v"] - xy[p["frame"], 1]) for p in res["points"]]
        raw_errs = [math.hypot(noisy[i, 0] - xy[i, 0], noisy[i, 1] - xy[i, 1]) for i in range(n)]
        self.assertLess(np.mean(fit_errs), 0.55 * np.mean(raw_errs))

    def test_rejects_spurious_internal_and_boundary_outliers_no_extrapolation(self):
        fps = 30.0
        n = 20
        t = np.arange(n) / fps
        k = 10
        xy = _rebound_curve(t, t[k])
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n)]
        # Corrupt start, middle incoming, middle outgoing, and end.
        pts[0] = (0, xy[0, 0] + 180.0, xy[0, 1] + 210.0, 0.25)
        pts[4] = (4, xy[4, 0] - 120.0, xy[4, 1] - 90.0, 0.25)
        pts[14] = (14, xy[14, 0] + 150.0, xy[14, 1] + 130.0, 0.25)
        pts[19] = (19, xy[19, 0] - 200.0, xy[19, 1] - 160.0, 0.25)
        res = build_trajectory(_make_visual(pts, bounce_frame=k), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        self.assertEqual(res["bounce_frame"], k)
        by_f = {p["frame"]: p for p in res["points"]}
        # Boundary outliers dropped with NO extrapolation.
        self.assertNotIn(0, by_f)
        self.assertNotIn(19, by_f)
        self.assertEqual(res["points"][0]["frame"], 1)
        self.assertEqual(res["points"][-1]["frame"], 18)
        # Internal outliers replaced by interpolated points on the true curve.
        for bad_f in (4, 14):
            self.assertIn(bad_f, by_f)
            self.assertTrue(by_f[bad_f]["interpolated"])
            err = math.hypot(by_f[bad_f]["u"] - xy[bad_f, 0], by_f[bad_f]["v"] - xy[bad_f, 1])
            self.assertLess(err, 2.0)

    def test_short_internal_gap_filled_long_gap_and_bounce_gap_not_filled(self):
        fps = 30.0
        n = 30
        t = np.arange(n) / fps
        k = 18
        xy = _rebound_curve(t, t[k], v_in=(300.0, 620.0), v_out=(260.0, -450.0), g=120.0)
        # Long gap: frames 3..11 missing (~0.30s); short gap: frames 22, 23 missing (~0.10s);
        # bounce gap: frame 18 occluded.
        dropped = set(range(3, 12)) | {18, 22, 23}
        # Give enough pre-bounce points after long gap.
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n) if i not in dropped]
        res = build_trajectory(_make_visual(pts, bounce_frame=17), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        by_f = {p["frame"]: p for p in res["points"]}
        for f in range(3, 12):
            self.assertNotIn(f, by_f)
        self.assertNotIn(18, by_f)
        for f in (22, 23):
            self.assertIn(f, by_f)
            self.assertTrue(by_f[f]["interpolated"])
            err = math.hypot(by_f[f]["u"] - xy[f, 0], by_f[f]["v"] - xy[f, 1])
            self.assertLess(err, 2.0)

    def test_weak_evidence_gap_is_not_interpolated(self):
        rng = np.random.default_rng(19)
        fps = 30.0
        n = 14
        t = np.arange(n) / fps
        u = np.linspace(150.0, 700.0, n)
        v = np.linspace(120.0, 500.0, n) + rng.normal(0.0, 18.0, size=n)
        # Drop frames 6, 7.
        pts = [(i, u[i], v[i], 0.6) for i in range(n) if i not in (6, 7)]
        res = build_trajectory(_make_visual(pts, status="incoming only"), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        by_f = {p["frame"]: p for p in res["points"]}
        self.assertNotIn(6, by_f)
        self.assertNotIn(7, by_f)

    def test_real_exposure_cadence_and_duplicate_frames(self):
        # Repeating 1:2 exposure cadence with duplicate frames inserted.
        base_dt = 1.0 / 60.0
        times = [0.0]
        is_dup = [False]
        step_pattern = [1, 2, 1, 2]
        for idx in range(28):
            step = step_pattern[idx % len(step_pattern)]
            if step == 2:
                times.append(times[-1])
                is_dup.append(True)
            times.append(times[-1] + step * base_dt)
            is_dup.append(False)
        t = np.asarray(times)
        dup = np.asarray(is_dup)
        t_bounce = 0.34
        xy = _rebound_curve(t, t_bounce)
        # Include a real non-dup occlusion frame to verify interpolation uses t_true.
        real_indices = [i for i in range(len(t)) if not dup[i]]
        drop_real = real_indices[4]
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(len(t)) if i != drop_real]
        # Corrupt duplicate frame positions to verify they are completely ignored.
        for i in range(len(t)):
            if dup[i]:
                pts = [(f, u + (400.0 if f == i else 0.0), v, c) for f, u, v, c in pts]
        res = build_trajectory(_make_visual(pts), _make_timing(t, dup, fps=40.0), 1280, 720)
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        by_f = {p["frame"]: p for p in res["points"]}
        for i in range(len(t)):
            if dup[i]:
                self.assertNotIn(i, by_f)
        self.assertIn(drop_real, by_f)
        self.assertTrue(by_f[drop_real]["interpolated"])
        err = math.hypot(by_f[drop_real]["u"] - xy[drop_real, 0], by_f[drop_real]["v"] - xy[drop_real, 1])
        self.assertLess(err, 1.0)

    def test_translation_and_scale_invariance(self):
        fps = 30.0
        n = 20
        t = np.arange(n) / fps
        k = 10
        xy = _rebound_curve(t, t[k])
        pts = [(i, xy[i, 0], xy[i, 1], 0.85) for i in range(n) if i != 5]
        base = build_trajectory(_make_visual(pts), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, base)
        self.assertEqual(base["status"], "rebound")

        dx, dy = 210.0, -75.0
        pts_t = [(f, u + dx, v + dy, c) for f, u, v, c in pts]
        trans = build_trajectory(_make_visual(pts_t), _make_timing(t, fps=fps), 1280, 720)
        self.assertEqual(trans["status"], base["status"])
        self.assertEqual(trans["bounce_frame"], base["bounce_frame"])
        self.assertEqual(len(trans["points"]), len(base["points"]))
        for a, b in zip(base["points"], trans["points"]):
            self.assertEqual(a["frame"], b["frame"])
            self.assertEqual(a["interpolated"], b["interpolated"])
            self.assertAlmostEqual(a["u"] + dx, b["u"], places=6)
            self.assertAlmostEqual(a["v"] + dy, b["v"], places=6)

        for s in (0.5, 2.5):
            pts_s = [(f, u * s, v * s, c) for f, u, v, c in pts]
            scaled = build_trajectory(_make_visual(pts_s), _make_timing(t, fps=fps), 1280 * s, 720 * s)
            self.assertEqual(scaled["status"], base["status"])
            self.assertEqual(scaled["bounce_frame"], base["bounce_frame"])
            self.assertEqual(len(scaled["points"]), len(base["points"]))
            for a, b in zip(base["points"], scaled["points"]):
                self.assertEqual(a["frame"], b["frame"])
                self.assertEqual(a["interpolated"], b["interpolated"])
                self.assertAlmostEqual(a["u"] * s, b["u"], places=6)
                self.assertAlmostEqual(a["v"] * s, b["v"], places=6)

    def test_viewpoint_rotation_invariance(self):
        fps = 30.0
        n = 20
        t = np.arange(n) / fps
        k = 10
        base_xy = _rebound_curve(t, t[k], p0=(0.0, 0.0), v_in=(420.0, 700.0), v_out=(360.0, -520.0), g=250.0)
        center = np.array([640.0, 360.0])
        for angle_deg in (0.0, 60.0, 135.0, 180.0, -90.0):
            rad = math.radians(angle_deg)
            rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
            xy = (base_xy - base_xy[k]) @ rot.T + center
            pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n)]
            res = build_trajectory(_make_visual(pts), _make_timing(t, fps=fps), 1280, 720)
            _assert_schema(self, res)
            self.assertEqual(res["status"], "rebound", f"failed at angle {angle_deg}")
            self.assertEqual(res["bounce_frame"], k, f"failed at angle {angle_deg}")

    def test_fps_invariance_including_short_occlusion(self):
        t_bounce = 0.32
        duration = 0.64
        gap_lo, gap_hi = 0.14, 0.21  # 0.07s real occlusion
        for fps in (30.0, 60.0, 120.0):
            n = int(round(duration * fps)) + 1
            t = np.arange(n) / fps
            xy = _rebound_curve(t, t_bounce)
            dropped = {i for i in range(n) if gap_lo < t[i] < gap_hi}
            self.assertTrue(dropped)
            pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n) if i not in dropped]
            res = build_trajectory(_make_visual(pts), _make_timing(t, fps=fps), 1280, 720)
            _assert_schema(self, res)
            self.assertEqual(res["status"], "rebound", f"failed at fps={fps}")
            self.assertLessEqual(abs(t[res["bounce_frame"]] - t_bounce), 1.01 / fps)
            by_f = {p["frame"]: p for p in res["points"]}
            for f in dropped:
                self.assertIn(f, by_f, f"missing gap frame {f} at fps={fps}")
                self.assertTrue(by_f[f]["interpolated"])
                err = math.hypot(by_f[f]["u"] - xy[f, 0], by_f[f]["v"] - xy[f, 1])
                self.assertLess(err, 1.0)

    def test_unrelated_post_segment_does_not_create_fake_rebound(self):
        fps = 30.0
        t = np.arange(16) / fps
        pts = [(i, 150.0 + 30.0 * i, 100.0 + 40.0 * i, 0.9) for i in range(10)]
        # Unrelated distant moving object after frame 10.
        for i in range(10, 15):
            pts.append((i, 950.0 - 20.0 * (i - 10), 120.0 - 15.0 * (i - 10), 0.9))
        res = build_trajectory(_make_visual(pts), _make_timing(t, fps=fps), 1280, 720)
        _assert_schema(self, res)
        self.assertNotEqual(res["status"], "rebound")
        self.assertIsNone(res["bounce_frame"])

    def test_degenerate_and_invalid_inputs_return_insufficient(self):
        t = np.arange(15) / 30.0
        timing = _make_timing(t, fps=30.0)
        for bad_visual in (
            None,
            {},
            {"points": []},
            _make_visual([(0, 100.0, 100.0, 0.9), (1, 120.0, 140.0, 0.9)]),
            _make_visual([(i, float("nan"), 100.0, 0.9) for i in range(6)]),
            _make_visual([(i, 500.0 + (i % 2) * 0.5, 300.0, 0.9) for i in range(8)]),
            _make_visual([(-1, 100.0, 100.0, 0.9), (99, 200.0, 200.0, 0.9)]),
        ):
            res = build_trajectory(bad_visual, timing, 1280, 720)
            _assert_schema(self, res)
            self.assertEqual(res["status"], "insufficient")
            self.assertEqual(res["points"], [])

        # Pure random scatter.
        rng = np.random.default_rng(42)
        scatter = [(i, float(rng.uniform(0, 1280)), float(rng.uniform(0, 720)), 0.7) for i in range(12)]
        res_s = build_trajectory(_make_visual(scatter), timing, 1280, 720)
        _assert_schema(self, res_s)
        self.assertEqual(res_s["status"], "insufficient")

        # Invalid width/height/timing.
        valid = _make_visual([(i, 100.0 + 30 * i, 100.0 + 40 * i, 0.9) for i in range(6)])
        self.assertEqual(build_trajectory(valid, timing, 0, 720)["status"], "insufficient")
        self.assertEqual(build_trajectory(valid, {}, 1280, 720)["status"], "insufficient")
        self.assertEqual(
            build_trajectory(valid, {"t_true": t, "is_dup": np.zeros(15, bool), "effective_fps": 0}, 1280, 720)["status"],
            "insufficient",
        )

    def test_curved_approach_does_not_swallow_post_bounce_points(self):
        # Perspective-curved incoming leg whose quadratic residual inflates
        # left MAD/RMSE, followed by a clean 4-point rebound.
        fps = 30.0
        n = 18
        t = np.arange(n) / fps
        k = 13
        xy = np.zeros((n, 2), dtype=float)
        for i in range(k + 1):
            frac = i / k
            xy[i, 0] = 360.0 + 18.0 * frac
            xy[i, 1] = 430.0 + 230.0 * (frac ** 1.7)
        for i in range(k + 1, n):
            dt = i - k
            xy[i, 0] = xy[k, 0] + 4.0 * dt
            xy[i, 1] = xy[k, 1] - 32.0 * dt + 2.0 * dt * dt
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n)]
        res = build_trajectory(
            _make_visual(pts, status="observed rebound", bounce_frame=k),
            _make_timing(t, fps=fps),
            720,
            1280,
        )
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        self.assertLessEqual(abs(res["bounce_frame"] - k), 1)

    def test_missing_hint_frame_still_recovers_occluded_bounce(self):
        fps = 30.0
        n = 20
        t = np.arange(n) / fps
        k = 12
        xy = _rebound_curve(t, t[k])
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n) if i != k]
        res = build_trajectory(
            _make_visual(pts, status="observed rebound", bounce_frame=k),
            _make_timing(t, fps=fps),
            1280,
            720,
        )
        _assert_schema(self, res)
        self.assertEqual(res["status"], "rebound")
        self.assertLessEqual(abs(res["bounce_frame"] - k), 1)

    def test_incoming_only_with_sharp_bend_never_reports_rebound(self):
        fps = 30.0
        n = 16
        t = np.arange(n) / fps
        k = 10
        xy = _rebound_curve(t, t[k])
        pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n)]
        res = build_trajectory(
            _make_visual(pts, status="incoming only", bounce_frame=None),
            _make_timing(t, fps=fps),
            1280,
            720,
        )
        _assert_schema(self, res)
        self.assertNotEqual(res["status"], "rebound")
        self.assertIsNone(res["bounce_frame"])

    def test_fps_invariance_with_hint_frame(self):
        t_bounce = 0.40
        for fps in (25.0, 30.0, 60.0):
            n = int(round(0.80 * fps))
            t = np.arange(n) / fps
            k = int(np.argmin(np.abs(t - t_bounce)))
            xy = _rebound_curve(t, t[k])
            pts = [(i, xy[i, 0], xy[i, 1], 0.9) for i in range(n)]
            res = build_trajectory(
                _make_visual(pts, status="observed rebound", bounce_frame=k),
                _make_timing(t, fps=fps),
                1280,
                720,
            )
            _assert_schema(self, res)
            self.assertEqual(res["status"], "rebound", f"failed at fps={fps}")
            self.assertLessEqual(abs(t[res["bounce_frame"]] - t_bounce), 1.01 / fps)
