"""Single-camera review integration without checkpoints or network access."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import run_auto
import review_bundle
from drs_core.bundle import video_digest
from drs_core.delivery_evidence import collect_evidence
from drs_core.elevated import fit_elevated
from drs_core.lbw import add_review_args, review_delivery
from drs_core.metrology import DEFAULT_PITCH_LENGTH as LENGTH
from drs_core.physics_drs import (RK4DragPhysicsDRS, find_bounce_rk4, integrate_rk4_drag,
                                  project_per_frame)
from drs_core.review_images import save_review_images
from drs_core.reviews import ReviewFacts, add_delivery_args, additional_reviews, bowled, wide
from test_elevated import camera


def delivery(x):
    points = [dict(frame=i, t_true=i/30, phase="pre" if i <= 5 else "post",
                   source="winA", err_px=1.) for i in range(1, 12)]
    return dict(f0=1, t0_abs=1/30, t_bounce_abs=5/30, t_impact_rel=10/30,
                t_stumps_rel=10.1/30, impact_frame=11, impact_source="last_observation",
                r_bounce=[x, 14., .036], r_impact=[x, 20., .4], r_stumps=[x, LENGTH, .4],
                n_pre_inliers=5, inliers=points, max_err_px=2., rmse_px=1.,
                release_speed_kmh=115., impact_dist_from_stumps_m=LENGTH-20,
                uncertainty=dict(stumps_sigma_x_m=.025, stumps_sigma_z_m=.05,
                                 impact_sigma_x_m=.01, half_frame_x_m=.003),
                curves_3d=dict(post_to_impact=[[x, 14., .036], [x, 20., .4]]),
                verdict={}, batter_hand="RHB")


class DeliveryReviews(unittest.TestCase):
    def setUp(self):
        self.cal = camera(16)
        self.cal["quality"] = dict(grade="measured", max_wicket_sigma_px=.5,
                                   max_focal_relative_sigma=.01)
        self.timing = dict(t_true=np.arange(16)/30, is_dup=np.zeros(16, bool), effective_fps=30.)
        self.facts = ReviewFacts("legal", "none", "RHB", "beyond")
        self.parser = ArgumentParser()
        add_review_args(self.parser)
        add_delivery_args(self.parser)
        self.parser.add_argument("--batter-hand")

    def evidence(self, x, **changes):
        return collect_evidence(dict(delivery(x), **changes), self.cal, self.timing)

    def test_wide_from_projected_detections_through_full_solver(self):
        cal = camera(60)
        cal["quality"] = self.cal["quality"]
        times = np.arange(60)/60
        timing = dict(t_true=times, is_dup=np.zeros(60, bool), effective_fps=60)
        r0, v0 = np.array([-.25, 2., 2.1]), np.array([-1.85, 32., -3.3])
        tb, rb, vb = find_bounce_rk4(r0, v0)
        v1 = np.array([-1.6, vb[1]*.86, -vb[2]*.56])
        pos = np.vstack([integrate_rk4_drag(r0, v0, times[times <= tb])[0],
                         integrate_rk4_drag(rb, v1, times[times > tb]-tb)[0]])
        pixels = project_per_frame(pos, np.arange(60), cal)
        points = {i: [dict(frame=i, u=u, v=v, conf=.75, sigma=1.5, source="winA")]
                  for i, (u, v) in enumerate(pixels) if pos[i, 1] < LENGTH}
        solver = RK4DragPhysicsDRS()
        pre = fit_elevated(points, cal, timing, solver)
        track = solver.fit_joint_drs(pre, points, cal, timing)
        ev = collect_evidence(track, cal, timing)
        self.assertAlmostEqual(ev.passage.xyz_m[0], -1.25, delta=.04)
        self.assertEqual(wide(ev, ReviewFacts(), .89)["status"], "candidate")
        self.assertEqual(wide(ev, self.facts, .89)["decision"], "WIDE")

    def test_guide_and_assisted_reach(self):
        ev = self.evidence(-1.12)
        self.assertAlmostEqual(ev.passage.xyz_m[1], LENGTH-1.2192)
        self.assertEqual(ev.passage.bracket, (9, 10))
        self.assertEqual(wide(ev, self.facts, .89)["decision"], "WIDE")
        for hand, side in (("RHB", "off"), ("LHB", "leg"), (None, "unknown")):
            result = wide(ev, ReviewFacts(hand=hand), .89)
            self.assertEqual(result["side"], side)
            self.assertEqual(result["status"], "candidate")
            self.assertIsNone(result["decision"])
        self.assertEqual(wide(ev, ReviewFacts(wide_reach="within"), .89)["decision"], "NOT WIDE")
        self.assertEqual(wide(ev, ReviewFacts(), 1.12)["line"], "overlap")
        self.assertEqual(wide(ev, ReviewFacts(), 1.35)["line"], "inside")
        for facts in (ReviewFacts("unknown", "none", "RHB", "beyond"),
                      ReviewFacts("legal", "unknown", "RHB", "beyond")):
            self.assertIsNone(wide(ev, facts, .89)["decision"])

    def test_no_projection_guesses_or_conflicting_contact(self):
        for ev in (self.evidence(1.2, curves_3d=dict(post_to_impact=[[1.2,14,.036],[1.2,18,.4]])),
                   self.evidence(1.2, impact_source="trajectory_change"),
                   self.evidence(1.2, contact=dict(classification="bat_candidate")),
                   self.evidence(1.2, decision_basis="estimated_only"),
                   self.evidence(1.2, rmse_px=15.), self.evidence(.01)):
            self.assertIsNone(wide(ev, self.facts, .89)["decision"])
        self.timing["is_dup"][9:11] = True
        self.assertIsNone(self.evidence(1.2).passage)
        self.timing["is_dup"][:] = False
        self.cal["quality"] = {}
        self.assertIsNone(self.evidence(1.2).passage)

    def test_overrides(self):
        no_ball = ReviewFacts("no-ball", wicket_event="delivered-ball")
        ev = self.evidence(1.23)
        self.assertEqual(wide(ev, no_ball, .89)["decision"], "NOT WIDE")
        self.assertEqual(bowled(ev, no_ball)["decision"], "NOT BOWLED")
        for contact in ("bat", "pad", "simultaneous"):
            self.assertEqual(wide(ev, ReviewFacts(first_contact=contact), .89)["decision"], "NOT WIDE")
        for event in ("intact", "other"):
            self.assertEqual(bowled(ev, ReviewFacts(wicket_event=event))["decision"], "NOT BOWLED")

    def test_motion_and_legality_required_even_for_projected_hit(self):
        confirmed = ReviewFacts("legal", "bat", wicket_event="delivered-ball")
        self.assertIsNone(bowled(self.evidence(0.), confirmed)["decision"])
        motion = dict(frame=11, changes=[dict(rod=1, frames=[11,12])], detector_frames=[9,10,11])
        ev = self.evidence(.01, contact=dict(classification="wicket_candidate", wicket_motion=motion))
        self.assertEqual(bowled(ev, ReviewFacts())["status"], "candidate")
        self.assertIsNone(bowled(ev, ReviewFacts("legal"))["decision"])
        self.assertIsNone(bowled(ev, ReviewFacts(wicket_event="delivered-ball"))["decision"])
        self.assertEqual(bowled(ev, confirmed)["decision"], "BOWLED")
        self.assertIsNone(wide(ev, self.facts, .89)["decision"])

    def test_bowled_rechecks_saved_support(self):
        facts = ReviewFacts("legal", "none", wicket_event="delivered-ball")
        motion = dict(frame=11, changes=[dict(rod=1, frames=[11, 12])], detector_frames=[8, 8])
        def call():
            ev = self.evidence(.01, contact=dict(classification="wicket_candidate", wicket_motion=motion))
            return bowled(ev, facts)["decision"]
        self.assertIsNone(call())
        motion["detector_frames"] = [9, 10, 11]
        self.timing["is_dup"][12] = True
        self.assertIsNone(call())
        self.timing["is_dup"][12] = False
        self.assertEqual(call(), "BOWLED")
        motion["changes"][0]["frames"] = [13, 14]
        self.assertIsNone(call())
        motion["frame"] = 13
        self.assertIsNone(call())

    def test_lbw_snapshot_and_separate_images(self):
        track = delivery(0.)
        frames = [np.zeros((1280,720,3), np.uint8)] * 16
        motion = dict(frame=11, changes=[dict(rod=1, frames=[11,12])], detector_frames=[9,10,11])
        with patch("drs_core.wicket.wicket_motion", return_value=motion):
            review_delivery(track, None, frames, {}, self.cal, self.timing, RK4DragPhysicsDRS(),
                            None, dict(delivery="legal", first_contact="none"))
        before = deepcopy(track)
        self.assertEqual(additional_reviews(self.parser.parse_args([]), track), {})
        args = self.parser.parse_args(["--review", "auto", "--delivery", "legal",
                                      "--first-contact", "none", "--wicket-event", "delivered-ball"])
        extra = additional_reviews(args, track, self.cal, self.timing)
        self.assertEqual(extra["reviews"]["bowled"]["decision"], "BOWLED")
        self.assertEqual(extra["reviews"]["wide"]["decision"], "NOT WIDE")
        args.wicket_event = "unknown"
        extra = additional_reviews(args, track, self.cal, self.timing)
        with TemporaryDirectory() as folder:
            save_review_images(extra, frames, self.cal, Path(folder), "clip")
            for name in ("wide", "bowled"):
                self.assertIsNotNone(cv2.imread(extra["reviews"][name]["image"]))
        json.dumps(extra, allow_nan=False)
        self.assertEqual(track, before)
        self.assertFalse(frames[0].any())

    def test_batch_guard_and_unavailable(self):
        for name in ("wide", "bowled"):
            extra = additional_reviews(self.parser.parse_args(["--review", name]), failure="No fit")
            self.assertEqual(list(extra["reviews"]), [name])
            self.assertEqual(extra["reviews"][name]["status"], "unavailable")
        with TemporaryDirectory() as folder:
            for clip in ("a.mp4", "b.mp4"):
                (Path(folder)/clip).touch()
            with self.assertRaises(SystemExit):
                run_auto.main([folder, "--review", "auto", "--wicket-event", "intact"])

    def test_saved_review_preserves_video_and_lbw_inputs(self):
        # Off-side for RHB. The separate leg-side path needs leg positions,
        # which cannot be observed on this solid-colour clip.
        track = delivery(-1.16)
        frames = [np.full((1280,720,3), i*10, np.uint8) for i in range(16)]
        result = review_delivery(track, None, frames, {}, self.cal, self.timing,
                                 RK4DragPhysicsDRS(), None, dict(delivery="unknown",
                                 first_contact="unknown", hand="RHB"))
        with TemporaryDirectory() as folder:
            clip = Path(folder)/"source.avi"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (720,1280))
            for frame in frames:
                writer.write(frame)
            writer.release()
            data = dict(video_sha256=video_digest(clip), calibration=self.cal, drs=track,
                        lbw=result, timing=dict(nominal_fps=30., capture_fps=30.))
            bundle = Path(folder)/"source_bundle.json"
            before = json.dumps(data, default=lambda a: a.tolist(), allow_nan=False)
            bundle.write_text(before, encoding="utf8")
            args = ["--bundle", str(bundle), "--video", str(clip), "--out-dir", folder,
                    "--review", "wide", "--wide-reach", "beyond", "--delivery", "legal",
                    "--first-contact", "none"]
            review_bundle.main(args)
            report = next(Path(folder).glob("review-*/reviews.json"))
            saved = json.loads(report.read_text(encoding="utf8"))
            self.assertEqual(saved["reviews"]["wide"]["decision"], "WIDE")
            self.assertEqual(saved["review_inputs"]["hand"], "RHB")
            self.assertEqual(bundle.read_text(encoding="utf8"), before)
            with self.assertRaises(SystemExit):
                review_bundle.main(args + ["--batter-hand", "LHB"])
            clip.write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                review_bundle.main(args)
