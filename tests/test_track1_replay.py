"""Unit tests for Track 1 estimated 3D replay improvements."""
from unittest import TestCase
import numpy as np

from drs_core.portrait import (
    MAX_ESTIMATED_BOUNCE_MARGIN_M,
    PortraitReplay,
    estimated_bounce_margin_too_high,
    gap_label_position,
    side_view_framing,
    view_at,
)
from drs_core.replay_review import replay_review


def _make_estimated_bundle(post_end_y=13.2, margin_y=1.5, n_frames=120, invalid_after=None):
    pre = np.column_stack([
        np.linspace(-0.5, -0.1, 40),
        np.linspace(2.2, 10.4, 40),
        np.linspace(2.1, 0.04, 40),
    ])
    post = np.column_stack([
        np.linspace(-0.1, 0.15, 20),
        np.linspace(10.4, post_end_y, 20),
        np.linspace(0.04, 0.72, 20),
    ])
    drs = {
        "decision_basis": "estimated_only",
        "last_observation_frame": 75,
        "t_bounce_abs": 71 / 30.0,
        "r_bounce": [-0.1, 10.4, 0.04],
        "v1": [1.5, 20.0, 5.5],
        "batter_hand": "RHB",
        "curves_3d": {"pre_bounce": pre.tolist(), "post_bounce": post.tolist()},
        "bounce_review": {"line": "UNCERTAIN", "margin_xy_m": [0.18, margin_y]},
        "sensitivity": {},
        "contact": {},
    }
    valid = np.ones(n_frames, dtype=bool)
    if invalid_after is not None:
        valid[invalid_after:] = False
    cal = {
        "K": np.array([[1200.0, 0.0, 360.0], [0.0, 1200.0, 640.0], [0.0, 0.0, 1.0]]),
        "rvecs": np.zeros((n_frames, 3)),
        "tvecs": np.tile(np.array([0.0, 1.7, 4.5]), (n_frames, 1)),
        "valid_pose": valid,
        "motion_breaks": [],
        "pitch_length_m": 20.12,
    }
    timing = {
        "nominal_fps": 30.0,
        "effective_fps": 30.0,
        "t_true": np.arange(n_frames) / 30.0,
        "is_dup": np.zeros(n_frames, dtype=bool),
    }
    return drs, cal, timing


class Track1ReplayTests(TestCase):
    def test_video_frame_advances_to_estimated_crease_without_extending_curve(self):
        drs, cal, timing = _make_estimated_bundle(post_end_y=13.17)
        rev = replay_review(drs, cal, timing)
        self.assertEqual(rev.frame, 75)
        self.assertIsNotNone(rev.video_frame)
        self.assertGreater(rev.video_frame, rev.frame)
        self.assertAlmostEqual(float(rev.post[-1, 1]), 13.17, places=2)
        self.assertEqual(len(rev.future), 0)
        self.assertEqual(rev.display_cards["decision"], "NO DECISION")

    def test_video_frame_steps_back_from_invalid_pose(self):
        drs, cal, timing = _make_estimated_bundle(post_end_y=13.17, invalid_after=80)
        rev = replay_review(drs, cal, timing)
        self.assertLessEqual(rev.video_frame, 79)
        self.assertGreaterEqual(rev.video_frame, 75)

    def test_side_view_framing_contains_entire_path_and_stumps(self):
        drs, cal, _ = _make_estimated_bundle(post_end_y=13.17)
        pre = np.asarray(drs["curves_3d"]["pre_bounce"], float)
        post = np.asarray(drs["curves_3d"]["post_bounce"], float)
        target, radius = side_view_framing([pre, post], np.empty((0, 3)), 20.12, 720, 1280)
        self.assertLess(target[1], 14.0)
        self.assertGreater(radius, 20.0)

    def test_default_side_view_focuses_on_strikers_wicket(self):
        drs, cal, timing = _make_estimated_bundle()
        frames = [np.zeros((640, 360, 3), np.uint8)] * 120
        shot = PortraitReplay(frames, cal, timing, drs, width=360)
        distance = shot.length - drs["r_bounce"][1]
        cam = view_at(9, shot.camera, shot.length, shot.w, shot.h, distance,
                      shot.side_target, shot.side_radius)
        target = np.array([0., shot.length, .28])
        np.testing.assert_allclose(cam.project(target)[0], [.74 * shot.w, .53 * shot.h])
        self.assertAlmostEqual(np.linalg.norm((cam.eye - target)[:2]), 1.76 * distance)
        self.assertEqual(shot.draw(9).shape, (640, 360, 3))

    def test_full_pitch_side_view_fits_the_source_orientation(self):
        for w, h in [(360, 640), (640, 360), (480, 360)]:
            with self.subTest(size=(w, h)):
                drs, cal, timing = _make_estimated_bundle()
                cal["K"][:2, 2] = (w / 2, h / 2)
                frames = [np.zeros((h, w, 3), np.uint8)] * 120
                shot = PortraitReplay(frames, cal, timing, drs, width=360, full_pitch=True)
                self.assertEqual(shot.draw(9).shape, (h, w, 3))
                self.assertIsNotNone(shot.gap_label)
                cam = view_at(9, shot.camera, shot.length, w, h,
                              shot.length - drs["r_bounce"][1], shot.side_target, shot.side_radius)
                points = np.vstack([*shot.curves, [0, 0, 0], [0, shot.length, 0]])
                xy, z = cam.project(points)
                self.assertTrue((z > 0).all())
                self.assertTrue(((xy >= 0) & (xy < [w, h])).all())
                self.assertGreater(np.ptp(xy[:, 0]), .65 * w)

    def test_gap_label_created_only_for_short_estimated_tracks(self):
        drs, cal, timing = _make_estimated_bundle(post_end_y=13.17)
        frames = [np.zeros((1280, 720, 3), dtype=np.uint8) for _ in range(120)]
        replay = PortraitReplay(frames, cal, timing, drs, width=360)
        self.assertIsNotNone(replay.gap_label)
        self.assertGreater(replay.impact, 75)
        self.assertAlmostEqual(replay.fps, 30.0)

        # Full-length track has no gap label.
        drs_full, cal_f, timing_f = _make_estimated_bundle(post_end_y=19.9)
        replay_full = PortraitReplay(frames, cal_f, timing_f, drs_full, width=360)
        self.assertIsNone(replay_full.gap_label)

    def test_gap_label_avoids_strokes_and_keeps_padding(self):
        background = np.zeros((90, 360, 3), np.uint8)
        drawn = background.copy()
        shape = (17, 122, 3)
        x, y = gap_label_position(background, drawn, shape, 5)
        # A stroke even just outside the label must trigger another position.
        drawn[y, x - 2, 2] = 255
        nx, ny = gap_label_position(background, drawn, shape, 5)
        self.assertNotEqual((x, y), (nx, ny))
        self.assertFalse(drawn[ny-5:ny+22, nx-5:nx+127].any())
        drawn[:] = 255
        self.assertIsNone(gap_label_position(background, drawn, shape, 5))

    def test_gap_warning_is_visible_between_cards_and_footer(self):
        for w, h in [(360, 640), (640, 360), (360, 362)]:
            with self.subTest(size=(w, h)):
                drs, cal, timing = _make_estimated_bundle()
                cal["K"][:2, 2] = (w / 2, h / 2)
                frames = [np.zeros((h, w, 3), np.uint8)] * 120
                shot = PortraitReplay(frames, cal, timing, drs, width=360)
                labeled = shot.draw(9)
                shot.gap_label = None
                changed = np.any(labeled != shot.draw(9), axis=2)
                self.assertTrue(changed.any())
                self.assertFalse(changed[:round(.66 * h)].any())
                self.assertFalse(changed[round(.91 * h):].any())

    def test_bounce_margin_guard_uses_named_constant(self):
        self.assertEqual(MAX_ESTIMATED_BOUNCE_MARGIN_M, 2.5)
        self.assertFalse(estimated_bounce_margin_too_high({"bounce_review": {"margin_xy_m": [0.2, 2.5]}}))
        self.assertTrue(estimated_bounce_margin_too_high({"bounce_review": {"margin_xy_m": [0.2, 2.51]}}))
        self.assertTrue(estimated_bounce_margin_too_high({
            "whole_flight": {"status": "completed"}, "bounce_review": {"margin_xy_m": [1.06, 10.93]}}))
        self.assertFalse(estimated_bounce_margin_too_high({}))
