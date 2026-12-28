"""Phase 12-16 regressions with known physical trajectories and independent annotations."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from drs_core.bundle import check_bundle, check_estimated_review, video_digest
from drs_core.reference import locate
from drs_core.contact import anatomy, assess_contact, deflection, position
from drs_core.elevated import fit_elevated
from drs_core.lbw import review_delivery, validate_lbw
from drs_core.metrology import TrackingUnavailable
from drs_core.physics_drs import RK4DragPhysicsDRS, project_per_frame
from drs_core.portrait import PortraitReplay
from drs_core.short_flight import estimate_flight
from test_elevated import generated_delivery


class ContactTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal, cls.timing, cls.first, cls.hit, cls.rb = generated_delivery(30)
        cls.cal["quality"] = dict(grade="measured", max_wicket_sigma_px=.4,
                                  max_focal_relative_sigma=.02)
        cls.frames = [np.zeros((1280,720,3),np.uint8)]*30
        cls.end = max(cls.first)
        cls.solver = RK4DragPhysicsDRS(contact_frame=cls.end)
        cls.pre = fit_elevated(cls.first,cls.cal,cls.timing,cls.solver)
        cls.track = cls.solver.fit_joint_drs(cls.pre,cls.first,cls.cal,cls.timing)
        cls.facts = dict(delivery="legal",first_contact="pad",frame=cls.end,hand="RHB",shot="played")

    def test_person_overlap_does_not_cut_the_track(self):
        solver = RK4DragPhysicsDRS()
        fit = solver.fit_joint_drs(self.pre,self.first,self.cal,self.timing,
                                   batter_pad_info={"pad_box":[0,0,720,1280]})
        self.assertNotEqual(fit["impact_source"],"pad_region")
        self.assertEqual(fit["verdict"]["decision"],"NO CALL")
        self.assertEqual(fit["n_post_inliers"],self.track["n_post_inliers"])

    def test_reviewed_frame_rejects_duplicates_and_early_contact(self):
        for index in (2,30,self.end):
            timing = deepcopy(self.timing)
            timing["is_dup"][self.end] = True
            with self.assertRaises(TrackingUnavailable):
                RK4DragPhysicsDRS(contact_frame=index).fit_joint_drs(self.pre,self.first,self.cal,timing)

    def test_shin_and_blade_have_independent_measurements(self):
        image = np.zeros((300,300,3),np.uint8)
        kp = np.zeros((17,2))
        kp[[9,10]] = [140,80]
        kp[13],kp[15] = [160,130],[160,200]
        pose = dict(keypoints=kp,keypoint_conf=[.99]*17,batter_box=[70,30,210,260])
        cv2.rectangle(image,(132,100),(148,190),(240,240,240),-1)
        cues = anatomy(image,pose,np.array([145,140]),12)
        self.assertTrue(cues["pad_near"])
        self.assertTrue(cues["bat_near"])
        pose["keypoint_conf"] = [0.]*17
        self.assertEqual(anatomy(image,pose,np.array([145,140]),12),{})

    def test_continuous_subframe_change_and_duplicate_rejection(self):
        end = self.end
        times = self.timing["t_true"]
        turn = times[end]+.012
        anchor = project_per_frame(position(self.track,[turn],self.solver),np.array([end]),self.cal)[0]
        first = {}
        for i in range(end+1,end+5):
            u,v = anchor+np.array([-800.,-120.])*(times[i]-turn)
            first[i] = [dict(u=u,v=v,frame=i,source="winA",conf=.5)]
        result = assess_contact(self.track,first,self.frames,self.cal,self.timing,self.solver)
        self.assertEqual(result["status"],"deflection")
        self.assertFalse(result["verified"])
        self.assertAlmostEqual(result["deflection"]["time_s"],turn,delta=.002)
        self.assertEqual(len(result["deflection"]["frames"]),4)
        cut = dict(self.cal,motion_breaks=[end+2])
        self.assertIsNone(deflection(self.track,first,cut,self.timing,self.solver,end))
        timing = deepcopy(self.timing)
        timing["is_dup"][end+2:end+4] = True
        self.assertIsNone(deflection(self.track,first,self.cal,timing,self.solver,end))
        for i in first:
            u,v = project_per_frame(position(self.track,[times[i]],self.solver),np.array([i]),self.cal)[0]
            first[i][0].update(u=u,v=v)
        self.assertIsNone(deflection(self.track,first,self.cal,self.timing,self.solver,end))

    def test_projected_review_stays_outside_the_decision(self):
        k = int(self.hit*30)
        lead = [self.first[i][0] for i in range(k+1)]
        post = [self.first[i][0] for i in (k+1,k+2)]
        review = estimate_flight(lead,post,self.hit,self.rb,self.cal,self.timing,self.solver)
        args = (self.frames,self.first,self.cal,self.timing,self.solver,None,self.facts)
        original = deepcopy(review)
        result = review_delivery(None,review,*args,project=True)
        self.assertIsNone(result["decision"])
        self.assertNotIn("verdict",review)
        projection = review["projection_review"]
        self.assertEqual(len(review["sensitivity"]["pixel_test_targets_m"]),4)
        self.assertEqual(review["sensitivity"]["pixel_test_offset_px"],3.)
        self.assertFalse(projection["eligible_for_lbw"])
        self.assertNotIn("projected_to_stumps",review["curves_3d"])
        np.testing.assert_allclose(projection["path"][0],review["curves_3d"]["post_bounce"][-1],atol=1e-4)
        self.assertAlmostEqual(projection["path"][-1][1],self.solver.pitch_length_m)
        self.assertAlmostEqual(review["t_bounce_abs"],self.hit,delta=.01)
        replay = PortraitReplay(self.frames,self.cal,dict(nominal_fps=30),review,360)
        self.assertEqual(replay.draw(9.).shape,(640,360,3))
        self.assertEqual(len(replay.sprites),4)
        self.assertEqual(replay.review.cards["decision"],"UMPIRE'S CALL")
        review_delivery(None,original,*args)
        self.assertNotIn("projection_review",original)
        one = estimate_flight(lead,post[:1],self.hit,self.rb,self.cal,self.timing,self.solver)
        review_delivery(None,one,*args,project=True)
        self.assertNotIn("projection_review",one)

    def test_saved_estimate_has_separate_reader(self):
        k = int(self.hit*30)
        lead = [self.first[i][0] for i in range(k+1)]
        post = [self.first[i][0] for i in (k+1,k+2)]
        est = estimate_flight(lead,post,self.hit,self.rb,self.cal,self.timing,self.solver)
        review_delivery(None,est,self.frames,self.first,self.cal,self.timing,self.solver,
                        None,self.facts,project=True)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"source.mp4"
            path.write_bytes(b"test")
            data = dict(tracking_status="estimated",drs=None,recovery=dict(estimate=est),
                        calibration=self.cal,video_sha256=video_digest(path))
            self.assertIs(check_estimated_review(data,path),est)
            with self.assertRaises(ValueError):
                check_bundle(data,path)
            data["lbw"] = dict(decision="OUT")
            with self.assertRaises(ValueError):
                check_estimated_review(data,path)
            del data["lbw"]
            est["projection_review"]["path"][0][1] += .1
            with self.assertRaises(ValueError):
                check_estimated_review(data,path)

    def test_reference_identifies_unique_trim_and_rejects_edits(self):
        rng = np.random.default_rng(17)
        source = rng.integers(0,250,(20,160,90,3),dtype=np.uint8)
        short = source[7:17]+1
        self.assertEqual(locate(short,source),(7,1.))
        short[3] = source[0]
        with self.assertRaises(TrackingUnavailable):
            locate(short,source)
        with self.assertRaises(TrackingUnavailable):
            locate(source[:7],np.concatenate((source,source)))

    def test_bundle_rechecks_call_and_missing_inputs(self):
        fit = deepcopy(self.track)
        result = review_delivery(fit,None,self.frames,self.first,self.cal,self.timing,self.solver,
                                 None,dict(self.facts,delivery="unknown"))
        self.assertIsNone(result["decision"])
        self.assertEqual(fit["verdict"]["decision"],"NO CALL")
        data = dict(calibration=self.cal,drs=fit,lbw=result,tracking_status="available")
        data = json.loads(json.dumps(data,default=lambda v:v.tolist(),allow_nan=False))
        check_bundle(data,None)
        data["drs"]["verdict"]["decision"]="OUT"
        with self.assertRaisesRegex(ValueError,"LBW"):
            check_bundle(data,None)

    def test_lbw_requires_support_and_considers_both_hands(self):
        fit = deepcopy(self.track)
        fit["r_stumps"][0],fit["r_stumps"][2] = 0.,.4
        fit["r_bounce"][0] = fit["r_impact"][0] = 0.
        fit["uncertainty"].update(stumps_sigma_x_m=.025,stumps_sigma_z_m=.03)

        def call(**facts):
            return validate_lbw(fit,self.cal,dict(self.facts,**facts),{})["decision"]
        self.assertEqual(call(),"OUT")
        self.assertIsNone(call(hand=None))
        self.assertIsNone(call(first_contact="unknown"))
        self.assertIsNone(call(frame=None))
        self.assertIsNone(call(delivery="unknown"))
        self.assertEqual(call(delivery="no-ball"),"NOT OUT")
        for kind in ("bat","simultaneous","none"):
            self.assertEqual(call(first_contact=kind),"NOT OUT")
        for hand,off in (("RHB",-.32),("LHB",.32)):
            fit["batter_hand"] = hand
            fit["r_impact"][0] = off
            self.assertEqual(call(hand=hand),"NOT OUT")
            self.assertIsNone(call(hand=hand,shot="unknown"))
            self.assertEqual(call(hand=hand,shot="no-shot"),"OUT")
            fit["r_impact"][0] = -off
            self.assertEqual(call(hand=hand,shot="no-shot"),"NOT OUT")
            fit["r_impact"][0] = 0.
            fit["r_bounce"][0] = -off
            self.assertEqual(call(hand=hand),"NOT OUT")
            fit["r_bounce"][0] = 0.
        fit["batter_hand"] = "RHB"
        fit["r_stumps"][0] = .1
        self.assertIsNone(call())
        fit["r_stumps"][0] = .4
        self.assertEqual(call(),"NOT OUT")
        fit["r_stumps"][0] = 0.
        missing = dict(self.cal,quality={})
        self.assertIsNone(validate_lbw(fit,missing,self.facts,{})["decision"])
        self.assertIsNone(validate_lbw(fit,self.cal,self.facts,dict(status="bat_candidate"))["decision"])
