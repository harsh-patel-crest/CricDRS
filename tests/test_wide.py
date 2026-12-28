"""Wide-specific checks use real projection math and independent reviewed facts."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import cv2
import numpy as np

from drs_core.batter_reference import Batter, measure_pose, observe_batter, stance_hand
from drs_core.delivery_evidence import DeliveryEvidence, Passage
from drs_core.reviews import ReviewFacts
from drs_core.wide import WideOptions, wide
from drs_core.wide_recovery import recover_crossing
from test_elevated import camera
import run_auto


class WideTests(TestCase):
    facts = ReviewFacts("legal", "none", "RHB", "beyond")
    def call(self, x, z=.55, facts=None, person=Batter(), provisional=False, **options):
        point = Passage(18, .6, (x, 18.8976, z), .025, (17,18), .045)
        result = wide(DeliveryEvidence(passage=point), facts or self.facts, .89,
                      person, WideOptions(**options), provisional=provisional)
        json.dumps(result, allow_nan=False)
        return result

    def test_off_side_movement_and_mirror(self):
        for sign, hand in ((1, "RHB"), (-1, "LHB")):
            facts = replace(self.facts, hand=hand)
            home = (-.08,.08)
            shifted = tuple(sorted(sign*x for x in (-.44,-.29)))
            for first,last in ((home, shifted),(shifted,home)):
                row = self.call(-1.10*sign, facts=facts, release_legs_m=first, crossing_legs_m=last)
                self.assertIsNone(row["decision"])
                self.assertEqual(row["side"], "off")
                self.assertEqual(row["reach_line"], "inside")
                self.assertAlmostEqual(abs(row["movement_x_m"]), .365)
            away = self.call(-.64*sign, facts=ReviewFacts(hand=hand), release_legs_m=home,
                             crossing_legs_m=tuple(-x for x in reversed(shifted)))
            self.assertEqual(away["status"], "withheld")
            self.assertEqual(away["effective_guide_m"], .89)

    def test_leg_marker_and_delivery_position(self):
        for sign, hand in ((1, "RHB"), (-1, "LHB")):
            facts = replace(self.facts, hand=hand)
            home = (-.12,.12)
            shifted = tuple(sorted(sign*x for x in (.29,.56)))
            def review(x, first=home, last=home):
                return self.call(sign*x, facts=facts, release_legs_m=first, crossing_legs_m=last)
            self.assertEqual(review(.23)["line"], "inside")
            self.assertEqual(review(.3048)["line"], "overlap")
            self.assertIsNone(review(.23)["decision"])
            self.assertIsNone(review(.3048)["decision"])
            self.assertEqual(review(.45)["decision"], "WIDE")
            self.assertEqual(review(.45, shifted)["behind_legs"], "inside")
            self.assertIsNone(review(.45, shifted)["decision"])
            self.assertIsNone(review(.45, last=shifted)["decision"])
            self.assertEqual(review(.67, shifted)["decision"], "WIDE")
            self.assertIsNone(self.call(.6*sign, facts=facts)["decision"])
            self.assertEqual(self.call(.23*sign, facts=facts, batter_height_m=1.75)["decision"],"NOT WIDE")
            self.assertEqual(self.call(.23*sign, 2.1, facts=facts, batter_height_m=1.75,
                                       short_balls_before=0)["type"], "height")

    def test_profile_selection(self):
        self.assertIsNone(self.call(.5,wide_profile="odi")["decision"])
        self.assertIsNone(self.call(.5,wide_profile="test")["protected_m"])
        self.assertIsNone(self.call(.5,wide_profile="mcc")["protected_m"])
        self.assertEqual(self.call(.5,wide_profile="test",test_strict_leg=True)["protected_m"],.3048)
        person = Batter(release_frame=3, samples=((1,-.5,-.3),))
        self.assertEqual(self.call(-1.15,person=person)["decision"], "WIDE")
        self.assertIsNone(self.call(-1.15,wide_profile="mcc",person=person)["decision"])

    def test_height_over_middle_and_quota(self):
        options = dict(batter_height_m=1.76, short_balls_before=0, wide_passed=True)
        facts = ReviewFacts("legal","none")
        row = self.call(.0,2.0,facts,**options)
        self.assertEqual(row["type"],"height")
        self.assertEqual(row["decision"],"WIDE")
        self.assertFalse(row["scoring"]["counts_in_over"])
        self.assertTrue(row["height"]["short_ball"])
        self.assertIsNone(self.call(0,1.78,facts,**options)["decision"])
        self.assertIsNone(self.call(0,2.,facts,batter_height_m=1.76)["decision"])
        options["short_balls_before"] = 1
        self.assertEqual(self.call(0,2.,facts,**options)["decision"],"NOT WIDE")
        self.assertEqual(self.call(0,2.,facts,wide_profile="odi",**options)["decision"],"WIDE")
        self.assertEqual(self.call(0,2.,facts,short_ball_limit=2,**options)["decision"],"WIDE")
        self.assertTrue(self.call(-1.2,1.62,shoulder_height_m=1.45,**options)["height"]["over_limit"])

    def test_contact_no_ball_and_provisional(self):
        for opts in (dict(wide_body_contact=True), dict(facts=ReviewFacts("no-ball")),
                     dict(facts=ReviewFacts("legal","bat"))):
            self.assertEqual(self.call(0.,2.,batter_height_m=1.72,**opts)["decision"], "NOT WIDE")
        for x,z in ((-1.3,.4),(0,2.15)):
            row = self.call(x,z,provisional=True,batter_height_m=1.70,short_balls_before=0)
            self.assertEqual(row["status"],"candidate")
            self.assertIsNone(row["decision"])
        self.assertEqual(self.call(0,2.2,person=Batter(height_m=1.8))["status"],"candidate")

    def test_pose_geometry_rejects_keeper_crouch_and_missing_feet(self):
        cal = camera(20)
        def pose(depth, hip=.93):
            points = np.array([[.0,depth,1.66]]*17)
            for pair,h in ((5,1.48),(11,hip),(13,.5),(15,.1)):
                points[pair:pair+2,0] = [-.14,.14]
                points[pair:pair+2,2] = h
            pixels = cv2.projectPoints(points,cal["rvecs"][0],cal["tvecs"][0],cal["K"],cal["dist"])[0]
            return np.column_stack((pixels[:,0],np.ones(17)))
        full = pose(18.88)
        legs, heights = measure_pose(full,cal,0)
        self.assertAlmostEqual(heights[0],1.80,places=3)
        self.assertAlmostEqual(legs[0],-.195,places=3)
        self.assertIsNone(measure_pose(pose(20.8),cal,0))
        self.assertIsNone(measure_pose(pose(18.88,.63),cal,0)[1])
        full[15,2]=.2
        self.assertIsNone(measure_pose(full,cal,0))

    def test_handedness_suggestion_never_confirms_decision(self):
        person = np.ones((17,3),float)
        person[15:,1] = 100
        person[[0,5,6,9,10],0] = -16
        self.assertEqual(stance_hand(person),"RHB")
        person[:,0] *= -1
        self.assertEqual(stance_hand(person),"LHB")
        person[10,2] = .2
        self.assertIsNone(stance_hand(person))
        row = self.call(-1.21, facts=replace(self.facts, hand=None), person=Batter(hand_estimate="RHB"))
        self.assertEqual(row["side"], "off")
        self.assertIsNone(row["decision"])

    def test_estimated_release_and_distinct_pose_samples(self):
        cal = camera(20)
        timing = dict(t_true=np.arange(20)/30,is_dup=np.zeros(20,bool))
        point = Passage(18,.6,(-1.25,18.8976,.6),.04,(17,18),.06)
        tr = dict(f0=6,t0_abs=.2,r0=(0.,2.2192,1.7),v0=(0.,30.,0.))
        def fake(model,frame,c,i):
            x = -.4*i/18
            return (x-.1,x+.1),(1.8,1.5),"RHB"
        with patch("drs_core.batter_reference.detect_pose",side_effect=fake):
            person = observe_batter(tr,point,[None]*20,cal,timing,object())
            self.assertEqual(person.release_frame,5)
            self.assertEqual(person.hand_estimate, "RHB")
            self.assertLess(person.crossing[0],person.release[0])
            self.assertEqual(person.height_m,1.8)
            timing["is_dup"][5] = True
            with self.assertRaises(ValueError):
                observe_batter(tr,point,[None]*20,cal,timing,object(),5)

    def test_static_background_cannot_extend_short_track(self):
        cal = camera(60)
        timing = dict(t_true=np.arange(60)/60,is_dup=np.zeros(60,bool),effective_fps=60)
        est = dict(t_bounce_abs=.4, incoming_count=5, outgoing_count=1, predicted_frames=0,
                   points=[dict(frame=i) for i in range(19,24)]+[
                       dict(frame=26,source="winA",u=260,v=600)],
                   v_at_bounce=[0,22,-6],r_bounce=[-1.,15.,.036])
        images = [np.zeros((1280,720,3),np.uint8)]*60
        self.assertIsNone(recover_crossing(est,images,cal,timing))

    def test_candidate_aims_approximate_zoom_without_a_full_track(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("delivery.mp4", "best.pt", "calibration.tflite"):
                (root/name).touch()
            def short_track(argv):
                self.assertEqual(argv[argv.index("--wide-profile")+1],"odi")
                self.assertIn("--wide-passed",argv)
                directory = Path(argv[argv.index("--out-dir")+1])
                wide_result = dict(status="candidate",frame=19,image_track=dict(pixel=[70.,100.]))
                data = dict(tracking_result="ESTIMATED",drs=None,reviews=dict(wide=wide_result),
                            recovery=dict(stage="post-bounce",width=320,height=480,failure="Short track"))
                (directory/"delivery_bundle.json").write_text(json.dumps(data))
            with patch("run_drs_poc.main",side_effect=short_track),patch("run_zoom.run") as zoom:
                zoom.return_value.frame = 19
                code = run_auto.main([tmp,"--review","wide","--wide-profile","odi","--wide-passed",
                                      "--model-dir",tmp,"--out-dir",tmp,"--check"])
                self.assertEqual(code,2)
                args = zoom.call_args.args[0]
                self.assertEqual(args.impact_frame,19)
                self.assertEqual(args.center,[70.,100.])
                self.assertIsNone(args.bundle)
                clip = json.loads(next(root.glob("review-*/results.json")).read_text())["clips"][0]
                self.assertEqual(clip["zoom"],"APPROXIMATE")
                self.assertEqual(clip["drs"],"ESTIMATED")
