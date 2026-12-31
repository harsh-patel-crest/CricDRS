"""Synthetic multi-geometry tests for observed outgoing 3D velocity recovery."""
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.elevated import anchored_fit, turns
from drs_core.flight_recovery import recover_flight
from drs_core.metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH
from drs_core.observed_velocity import infer_outgoing_velocity, retry_visual_fit
from drs_core.physics_drs import (RK4DragPhysicsDRS, find_bounce_rk4,
                                  integrate_rk4_drag, project_per_frame,
                                  tracking_issues)


def _look_at_camera(n, eye, target, focal_px, size=(720, 1280), pan_rate=0.0, dist=None):
    width, height = size
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rvecs = np.zeros((n, 3), dtype=np.float64)
    tvecs = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        look = target + np.array([pan_rate * i, 0.0, 0.0])
        fwd = look - eye
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        rv, _ = cv2.Rodrigues(R)
        rvecs[i] = rv.ravel()
        tvecs[i] = -R @ eye
    K = np.array([[focal_px, 0.0, width / 2.0],
                  [0.0, focal_px, height / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.zeros(4, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64)
    return dict(
        K=K, dist=d, W=width, H=height, rvecs=rvecs, tvecs=tvecs,
        valid_pose=np.ones(n, dtype=bool),
        pitch_length_m=DEFAULT_PITCH_LENGTH,
        frame_motion=[np.eye(2, 3) for _ in range(n)],
    )


def _make_delivery(
    fps=30,
    eye=(0.0, -60.0, 11.0),
    target=(0.0, 10.0, 0.6),
    focal_px=9300.0,
    pan_rate=0.0,
    dist=None,
    r0=(-0.55, 2.0, 2.1),
    v0=(1.1, 31.0, -3.6),
    fric=0.86,
    ez=0.56,
    dvx=0.0,
    drop_frames=(),
    dup_frames=(),
    noise_px=0.0,
    seed=0,
    max_y=19.2,
    n_frames=None,
    irreg_jitter=0.0,
):
    rng = np.random.default_rng(seed)
    r0 = np.asarray(r0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    tb, rb, vb = find_bounce_rk4(r0, v0)
    v1_true = np.array([vb[0] * 0.90 + dvx, vb[1] * fric, -vb[2] * ez], dtype=np.float64)

    n = n_frames if n_frames is not None else int(round(fps * 0.95))
    times = np.arange(n, dtype=np.float64) / fps
    is_dup = np.zeros(n, dtype=bool)
    for f in dup_frames:
        if 0 < f < n:
            is_dup[f] = True
    if irreg_jitter > 0.0:
        offsets = rng.uniform(-irreg_jitter, irreg_jitter, size=n) / fps
        offsets[0] = 0.0
        times = np.maximum.accumulate(np.maximum(0.0, times + offsets))
        for f in range(1, n):
            if times[f] <= times[f - 1]:
                times[f] = times[f - 1] + 0.002
    for f in dup_frames:
        if 0 < f < n:
            times[f] = times[f - 1]

    cal = _look_at_camera(n, eye, target, focal_px, pan_rate=pan_rate, dist=dist)
    timing = dict(effective_fps=float(fps), t_true=times, is_dup=is_dup)

    pre_mask = times <= tb
    pos = np.zeros((n, 3), dtype=np.float64)
    if np.any(pre_mask):
        pos[pre_mask] = integrate_rk4_drag(r0, v0, times[pre_mask])[0]
    if np.any(~pre_mask):
        pos[~pre_mask] = integrate_rk4_drag(rb, v1_true, times[~pre_mask] - tb)[0]
    uv = project_per_frame(pos, np.arange(n), cal)
    if noise_px > 0.0:
        uv = uv + rng.normal(0.0, noise_px, size=uv.shape)

    drop_set = set(drop_frames)
    chain = []
    for i in range(n):
        if i in drop_set or is_dup[i]:
            continue
        if pos[i, 1] > max_y or pos[i, 2] < 0.0:
            continue
        chain.append(dict(
            frame=int(i), u=float(uv[i, 0]), v=float(uv[i, 1]),
            conf=0.80, sigma=1.5, source="winA",
        ))
    split = sum(1 for p in chain if times[p["frame"]] <= tb)
    return dict(
        cal=cal, timing=timing, chain=chain, split=split,
        tb=float(tb), rb=rb, vb=vb, v1_true=v1_true,
    )


def _assert_only_real_observations(test, fit, chain):
    allowed = {(int(p["frame"]), float(p["u"]), float(p["v"])) for p in chain}
    for obs in fit["inliers"]:
        key = (int(obs["frame"]), float(obs["u"]), float(obs["v"]))
        test.assertIn(key, allowed)


class ObservedVelocityTests(TestCase):
    def setUp(self):
        self.solver = RK4DragPhysicsDRS()

    def test_recovers_large_deflections_across_geometries(self):
        geometries = [
            dict(name="close_mid", eye=(0.0, -24.0, 3.6), focal_px=3600.0, fps=30,
                 fric=0.72, ez=0.40, dvx=3.2),
            dict(name="elevated_pan", eye=(0.0, -60.0, 11.0), focal_px=9300.0, fps=30,
                 pan_rate=0.015, fric=0.60, ez=0.36, dvx=-2.8),
            dict(name="far_elevated_60", eye=(0.0, -75.0, 16.0), focal_px=11200.0, fps=60,
                 pan_rate=-0.01, fric=0.95, ez=0.82, dvx=3.5),
            dict(name="oblique_side", eye=(18.0, -32.0, 9.0), focal_px=5200.0, fps=50,
                 pan_rate=0.01, fric=0.58, ez=0.84, dvx=-3.4),
            dict(name="distorted_lens", eye=(-4.0, -38.0, 6.5), focal_px=5600.0, fps=30,
                 dist=[-0.18, 0.06, 0.0, 0.0], fric=0.65, ez=0.78, dvx=2.6),
            dict(name="irregular_25fps_drop_dup", eye=(0.0, -52.0, 9.5), focal_px=8000.0, fps=25,
                 irreg_jitter=0.20, dup_frames=(4, 15), fric=0.62, ez=0.42, dvx=-2.5),
        ]
        for cfg in geometries:
            name = cfg.pop("name")
            with self.subTest(geometry=name):
                data = _make_delivery(**cfg)
                t0 = perf_counter()
                fit = retry_visual_fit(
                    data["chain"], data["split"], data["tb"], data["rb"],
                    data["cal"], data["timing"], self.solver,
                )
                elapsed = perf_counter() - t0
                self.assertIsNotNone(fit, f"{name} failed to recover")
                self.assertLess(elapsed, 8.0, f"{name} runtime too high: {elapsed:.3f}s")
                self.assertFalse(tracking_issues(fit, data["cal"]))
                _assert_only_real_observations(self, fit, data["chain"])
                self.assertLess(abs(fit["t_bounce_abs"] - data["tb"]), 0.75 / data["timing"]["effective_fps"])
                self.assertLess(np.linalg.norm(np.array(fit["r_bounce"]) - data["rb"]), 0.40)
                self.assertLess(fit["rmse_px"], 2.5)
                self.assertGreaterEqual(fit["n_post_inliers"], 3)

    def test_infer_outgoing_velocity_robust_to_post_outlier(self):
        data = _make_delivery(
            fps=30, eye=(10.0, -40.0, 7.5), focal_px=6200.0,
            fric=0.65, ez=0.76, dvx=2.8, noise_px=0.5, seed=11,
        )
        post = list(data["chain"][data["split"]:])
        self.assertGreaterEqual(len(post), 5)
        for idx in (0, 2, len(post) - 1):
            with self.subTest(outlier_at=idx):
                corrupted = [dict(p) for p in post]
                corrupted[idx]["u"] += 45.0
                corrupted[idx]["v"] -= 35.0
                t0 = perf_counter()
                v1 = infer_outgoing_velocity(
                    corrupted, data["tb"], data["rb"], data["vb"],
                    data["cal"], data["timing"], self.solver,
                )
                self.assertLess(perf_counter() - t0, 1.5)
                self.assertIsNotNone(v1)
                self.assertLess(np.linalg.norm(v1 - data["v1_true"]), 1.8)

    def test_handles_leading_outliers_conservatively(self):
        for n_out in (1, 2):
            with self.subTest(leading_outliers=n_out):
                data = _make_delivery(
                    fps=30, eye=(0.0, -55.0, 10.0), focal_px=8600.0,
                    fric=0.70, ez=0.44, dvx=-2.2,
                )
                chain = [dict(p) for p in data["chain"]]
                for k in range(n_out):
                    chain[k]["u"] += 50.0 * (1 if k % 2 == 0 else -1)
                    chain[k]["v"] -= 35.0
                # Default anchored_fit on the full incoming seed rejects leading outliers.
                self.assertIsNone(anchored_fit(
                    chain[:data["split"]], data["tb"], data["rb"],
                    data["cal"], data["timing"], self.solver,
                ))
                fit = retry_visual_fit(
                    chain, data["split"], data["tb"], data["rb"],
                    data["cal"], data["timing"], self.solver,
                )
                self.assertIsNotNone(fit)
                self.assertFalse(tracking_issues(fit, data["cal"]))
                _assert_only_real_observations(self, fit, chain[n_out:])

    def test_preserves_clean_prefix_without_trimming(self):
        data = _make_delivery(fps=30, eye=(0.0, -45.0, 8.0), focal_px=7000.0)
        fit = retry_visual_fit(
            data["chain"], data["split"], data["tb"], data["rb"],
            data["cal"], data["timing"], self.solver,
        )
        self.assertIsNotNone(fit)
        self.assertEqual(fit["f0"], data["chain"][0]["frame"])
        self.assertFalse(tracking_issues(fit, data["cal"]))

    def test_rejects_unphysical_and_insufficient_inputs(self):
        data = _make_delivery(fps=30, eye=(0.0, -50.0, 9.0), focal_px=7800.0)
        chain, split, tb, rb = data["chain"], data["split"], data["tb"], data["rb"]
        cal, timing = data["cal"], data["timing"]

        # Too few post-bounce detections
        self.assertIsNone(retry_visual_fit(chain[:split + 2], split, tb, rb, cal, timing, self.solver))

        # Motion-only post-bounce observations
        motion_chain = [dict(p) for p in chain]
        for p in motion_chain[split:]:
            p["source"] = "recovery_motion"
        self.assertIsNone(retry_visual_fit(motion_chain, split, tb, rb, cal, timing, self.solver))

        # alignment_only calibration
        align_cal = dict(cal, alignment_only=True)
        self.assertIsNone(retry_visual_fit(chain, split, tb, rb, align_cal, timing, self.solver))

        # Unphysical airborne bounce anchor
        bad_rb = np.array([rb[0], rb[1], BALL_RADIUS_M + 0.5])
        self.assertIsNone(retry_visual_fit(chain, split, tb, bad_rb, cal, timing, self.solver))

        # Motion break during flight
        break_cal = dict(cal, motion_breaks=[chain[split]["frame"]])
        self.assertIsNone(retry_visual_fit(chain, split, tb, rb, break_cal, timing, self.solver))

        # Invalid pose during post-bounce
        bad_pose = cal["valid_pose"].copy()
        bad_pose[chain[split + 1]["frame"]] = False
        pose_cal = dict(cal, valid_pose=bad_pose)
        self.assertIsNone(retry_visual_fit(chain, split, tb, rb, pose_cal, timing, self.solver))

        # Wildly unphysical post-bounce detections (no consistent velocity)
        wild_chain = [dict(p) for p in chain]
        for k, p in enumerate(wild_chain[split:]):
            p["u"] += (1 if k % 2 == 0 else -1) * 180.0
            p["v"] -= (1 if k % 2 == 0 else -1) * 140.0
        self.assertIsNone(retry_visual_fit(wild_chain, split, tb, rb, cal, timing, self.solver))

        # Too many leading outliers to conservatively retain >= 5 clean incoming points
        short_pre = [dict(p) for p in chain[:6]] + [dict(p) for p in chain[split:]]
        short_pre[0]["u"] += 80.0
        short_pre[1]["u"] -= 80.0
        self.assertIsNone(retry_visual_fit(short_pre, 6, tb, rb, cal, timing, self.solver))

    def test_recover_flight_integrates_retry_after_default_failure(self):
        # Sharp seam + dead pitch where turns() verifies the bounce, default
        # fit_joint_drs fails, and retry_visual_fit recovers a valid DRS fit.
        data = _make_delivery(
            fps=30, eye=(0.0, -60.0, 11.0), focal_px=9300.0,
            fric=0.58, ez=0.36, dvx=2.5,
        )
        cal, timing, chain, split = data["cal"], data["timing"], data["chain"], data["split"]
        frames = [np.zeros((cal["H"], cal["W"], 3), np.uint8)] * len(timing["t_true"])
        visual = dict(incoming=chain[:split], outgoing=chain[split:])
        # Confirm turns verifies the visual turn.
        verified = [t for t in turns(chain, cal, timing, self.solver.pitch_length_m)
                    if abs(t[0] - split) <= 1]
        self.assertTrue(verified)

        report = {}
        with patch("drs_core.flight_recovery.incoming_paths", return_value=[]), \
             patch("drs_core.flight_recovery.departures", return_value=[]):
            fit, review = recover_flight(
                frames, cal, timing, {}, None, self.solver, report, True, visual=visual,
            )
        self.assertIsNotNone(fit)
        self.assertIsNone(review)
        self.assertNotIn("turn_fit_failure", report)
        self.assertTrue(report.get("visual_joint_recovery"))
        self.assertTrue(report.get("observed_velocity_recovery"))
        self.assertFalse(tracking_issues(fit, cal))
        _assert_only_real_observations(self, fit, chain)

    def test_rejects_out_of_bounds_camera_frame_indices(self):
        data = _make_delivery(fps=30, eye=(0.0, -55.0, 10.0), focal_px=8600.0)
        cal, timing, chain, split = data["cal"], data["timing"], data["chain"], data["split"]
        short_cal = dict(cal, rvecs=cal["rvecs"][:chain[-1]["frame"]], tvecs=cal["tvecs"][:chain[-1]["frame"]])
        self.assertIsNone(
            retry_visual_fit(chain, split, data["tb"], data["rb"], short_cal, timing, self.solver)
        )

    def test_recover_flight_recovers_visual_seed_with_leading_outlier(self):
        data = _make_delivery(
            fps=30, eye=(0.0, -60.0, 11.0), focal_px=9300.0,
            fric=0.64, ez=0.40, dvx=-2.6,
        )
        cal, timing, split = data["cal"], data["timing"], data["split"]
        chain = [dict(p) for p in data["chain"]]
        chain[0]["u"] += 55.0
        chain[0]["v"] -= 40.0
        frames = [np.zeros((cal["H"], cal["W"], 3), np.uint8)] * len(timing["t_true"])
        visual = dict(incoming=chain[:split], outgoing=chain[split:])
        report = {}
        with patch("drs_core.flight_recovery.incoming_paths", return_value=[]), \
             patch("drs_core.flight_recovery.departures", return_value=[]):
            fit, review = recover_flight(
                frames, cal, timing, {}, None, self.solver, report, True, visual=visual,
            )
        self.assertIsNotNone(fit)
        self.assertIsNone(review)
        self.assertTrue(report.get("visual_joint_recovery"))
        self.assertTrue(report.get("observed_velocity_recovery"))
        self.assertFalse(tracking_issues(fit, cal))
        _assert_only_real_observations(self, fit, chain[1:])

    def test_default_fit_success_does_not_invoke_observed_velocity_retry(self):
        data = _make_delivery(fps=30, eye=(0.0, -60.0, 11.0), focal_px=9300.0)
        cal, timing, chain, split = data["cal"], data["timing"], data["chain"], data["split"]
        frames = [np.zeros((cal["H"], cal["W"], 3), np.uint8)] * len(timing["t_true"])
        visual = dict(incoming=chain[:split], outgoing=chain[split:])
        report = {}
        with patch("drs_core.flight_recovery.incoming_paths", return_value=[]), \
             patch("drs_core.flight_recovery.departures", return_value=[]), \
             patch("drs_core.flight_recovery.retry_visual_fit") as retry_mock:
            fit, review = recover_flight(
                frames, cal, timing, {}, None, self.solver, report, True, visual=visual,
            )
        self.assertIsNotNone(fit)
        self.assertIsNone(review)
        retry_mock.assert_not_called()
        self.assertNotIn("observed_velocity_recovery", report)
