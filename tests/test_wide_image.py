"""Regression tests for Wide-only tracking and automatic guard estimation."""
import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.batter_reference import observe_guard
from drs_core.bundle import video_digest, check_estimated_review
from drs_core.creases import OFFSET
from drs_core.lbw import add_review_args
from drs_core.reviews import add_delivery_args, additional_reviews
from drs_core.wide_image import _observed_window, recover_image_track
from review_bundle import _image_review
from test_elevated import camera


def options(*args):
    parser = argparse.ArgumentParser()
    add_review_args(parser)
    add_delivery_args(parser)
    parser.add_argument("--batter-hand")
    return parser.parse_args(list(args))


class WideImageTests(unittest.TestCase):
    def setUp(self):
        self.n = 48
        self.timing = dict(effective_fps=60, t_true=np.arange(self.n)/60,
                           is_dup=np.zeros(self.n, bool))
        self.cal = camera(self.n, distance=12, height=1.6)
        self.cal["quality"] = dict(grade="measured")
        self.blank = [None]*self.n

    def test_guard_before_tracking_failure_and_isolation(self):
        pose = ((-.15,.15), None, "LHB")
        with patch("drs_core.batter_reference.detect_pose", return_value=pose) as detect:
            args = options("--review","auto")
            data = additional_reviews(args, None, self.cal, self.timing, "No fit",
                                      frames=self.blank, pose=object())
            review = data["reviews"]["wide"]
            self.assertEqual(review["status"], "unavailable")
            self.assertEqual(review["hand_source"], "estimated")
            self.assertEqual(review["batter"]["hand_estimate"], "LHB")
            self.assertIsNone(data["review_inputs"]["hand"])
            self.assertIsNone(review["decision"])
            detect.reset_mock()
            for mode in ("bowled","lbw"):
                row = additional_reviews(options("--review",mode), None, self.cal,
                                         self.timing, "No fit", frames=self.blank, pose=object())
                if mode == "lbw":
                    self.assertEqual(row,{})
                else:
                    self.assertEqual(row["reviews"]["bowled"], data["reviews"]["bowled"])
            detect.assert_not_called()

    def test_guard_consensus_uses_distinct_pre_release_frames_after_last_cut(self):
        self.cal["motion_breaks"] = [10]
        self.timing["is_dup"][12] = True
        def check(stop):
            return observe_guard(self.blank, self.cal, self.timing, object(), stop)
        with patch("drs_core.batter_reference.detect_pose", return_value=((),None,"RHB")):
            self.assertIsNone(check(12).hand_estimate)
            self.assertEqual(check(13).hand_estimate,"RHB")
            self.assertEqual(check(13).hand_frames,(10,11,13))
        with patch("drs_core.batter_reference.detect_pose",
                   side_effect=[((),None,h) for h in ("LHB","LHB","LHB","RHB")]):
            self.assertIsNone(check(14).hand_estimate)

    def scene(self, x=-1.45, hidden=()):
        cal = self.cal
        # A stationary textured background provides landmarks for registration.
        background = np.random.default_rng(239).integers(35, 100, (420,640,3),dtype=np.uint8)
        cal["H"],cal["W"] = background.shape[:2]
        cal["K"][:2,2] = (320.,210.)
        images, points = [], []
        for i in range(self.n):
            dt = (i-10)/60
            pos = np.array([x, 13.9 + dt*20, .036 + dt*4.5 - 4.905*dt**2])
            if dt < 0:
                pos[2] = .036 - dt*6
            p = cv2.projectPoints(pos,cal["rvecs"][i],cal["tvecs"][i],cal["K"],cal["dist"])[0].ravel()
            frame = background.copy()
            if i not in hidden:
                cv2.circle(frame, tuple(np.rint(p).astype(int)), 2, (253,253,253), -1)
            images.append(frame)
            if 4 <= i <= 14:
                points.append(dict(frame=i,u=float(p[0]),v=float(p[1]),source="winA"))
        est = dict(points=points, t_bounce_abs=10/60, r_bounce=[x,13.9,.036],
                   v_at_bounce=[0.,23.,-6.], decision_basis="estimated_only")
        return est, images

    def test_missing_exposures_are_never_filled_or_scored(self):
        est, frames = self.scene(hidden=(17,18,19,20))
        before = deepcopy(est)
        self.timing["is_dup"][24] = True
        data = additional_reviews(options("--review","auto","--delivery","legal","--first-contact",
                                          "none","--wide-reach","beyond","--batter-hand","RHB"),
                                  None,self.cal,self.timing,frames=frames,estimate=est)
        wide = data["reviews"]["wide"]
        self.assertEqual(wide["status"],"candidate",wide)
        self.assertTrue(wide["provisional"])
        self.assertIsNone(wide["decision"])
        self.assertEqual(wide["side"],"off")
        self.assertTrue({17,18,19,20,24}.isdisjoint(wide["image_track"]["frames"]))
        self.assertEqual(data["reviews"]["bowled"]["status"],"unavailable")
        self.assertIsNone(data["delivery_evidence"]["passage"])
        self.assertEqual(est,before)

    def test_image_track_inside_guide_is_not_a_candidate(self):
        est, frames = self.scene(x=-.45)
        data = additional_reviews(options("--review","wide","--batter-hand","RHB"),
                                  None,self.cal,self.timing,frames=frames,estimate=est)
        wide = data["reviews"]["wide"]
        self.assertEqual(wide["status"],"withheld",wide)
        self.assertEqual(wide["line"],"inside")

    def test_camera_cut_missing_crossing_and_static_target(self):
        est, frames = self.scene()
        self.cal["motion_breaks"] = [19]
        self.assertIsNone(recover_image_track(est,frames,self.cal,self.timing,{}))
        self.cal["motion_breaks"] = []
        self.assertIsNone(recover_image_track(est,[frames[25]]*self.n,self.cal,self.timing,{}))
        est, frames = self.scene(hidden=range(21,31))
        self.assertIsNone(recover_image_track(est,frames,self.cal,self.timing,{}))

    def test_prediction_tail_is_discarded_only_in_wide_reader(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"clip"
            path.write_bytes(b"fingerprint")
            est, _ = self.scene()
            est = dict(decision_basis="estimated_only", predicted_frames=1,
                       points=est["points"]+[dict(frame=16,u=123,v=124,source="prediction")])
            data = dict(video_sha256=video_digest(path),drs=None,lbw=dict(decision=None),
                        recovery=dict(estimate=est),tracking_status="estimated",calibration=self.cal)
            self.assertEqual(_image_review(data,path)["points"],est["points"][:-1])
            with self.assertRaises(ValueError):
                check_estimated_review(data,path)
            est["predicted_frames"]=0
            with self.assertRaises(ValueError):
                _image_review(data,path)
            est["predicted_frames"]=1
            path.write_bytes(b"different")
            with self.assertRaises(ValueError):
                _image_review(data,path)

    def test_observed_rise_requires_stable_speed_and_distinct_samples(self):
        cal = self.cal
        times = self.timing["t_true"]
        seconds = times[:25]
        bounce_depth = cal["pitch_length_m"] - OFFSET - 6.
        xyz = np.column_stack((.3+seconds,bounce_depth+20*seconds,.036+4*seconds-4.905*seconds**2))
        pixels = cv2.projectPoints(xyz,cal["rvecs"][0],cal["tvecs"][0],
                                   cal["K"],cal["dist"])[0][:,0]
        track = dict(enumerate(pixels[1:],1))
        def estimate():
            return _observed_window(track,times,0,pixels[0],cal,6.)
        early,nominal,late = estimate()
        self.assertLess(early,.30)
        self.assertAlmostEqual(nominal,.30,places=4)
        self.assertGreater(late,.30)
        track[22] = track[22]+[0.,40.]
        self.assertIsNone(estimate())
        for j in range(10,19):
            del track[j]
        self.assertIsNone(estimate())

    def test_image_turn_cannot_use_predicted_pixels_or_a_camera_cut(self):
        est, frames = self.scene()
        points = [dict(p,source="prediction") if p["frame"] >= 10 else p for p in est["points"]]
        only = dict(points=points,decision_basis="estimated_only",predicted_frames=5)
        empty = [frames[0]]*len(frames)
        self.assertIsNone(recover_image_track(only,empty,self.cal,self.timing,{}))
        self.cal["motion_breaks"] = [10]
        self.assertIsNone(recover_image_track(only,frames,self.cal,self.timing,{}))

    def test_reviewed_hand_has_priority_even_if_no_flight(self):
        with patch("drs_core.batter_reference.detect_pose") as detect:
            result = additional_reviews(options("--review","wide","--batter-hand","LHB"),
                                        None,self.cal,self.timing,frames=self.blank,pose=object())
            detect.assert_not_called()
        self.assertEqual(result["review_inputs"]["hand"], "LHB")
        self.assertEqual(result["reviews"]["wide"]["hand_source"], "reviewed")
        self.assertIsNone(result["reviews"]["wide"]["decision"])
