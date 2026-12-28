"""Synthetic motion and independent evidence for a missing bounce."""
import unittest

import cv2
import numpy as np

from drs_core.bounce_recovery import between, image_arc, recover_turn
from drs_core.physics_drs import RK4DragPhysicsDRS, tracking_issues
from test_elevated import camera, generated_delivery


class RecoveryTests(unittest.TestCase):
    def test_long_gap_only_produces_measured_image_points(self):
        frames = [np.full((1280,720,3),155,np.uint8) for _ in range(19)]
        cal = camera(len(frames))
        timing = dict(t_true=np.arange(len(frames))/30,is_dup=np.zeros(len(frames),bool))
        first = {}
        for i in range(17):
            u = 280+6*i
            v = round(450+1.5*(i-2)**2) if i <= 14 else 666-22*(i-14)
            if i <= 5 or 12 <= i <= 15:
                first[i] = [dict(frame=i,u=u,v=v,conf=.9,source="winA")]
            cv2.circle(frames[i],(u,v),4,(20,30,160),-1)
        def review():
            return image_arc(frames,cal,timing,first,cal["pitch_length_m"])
        result = review()
        self.assertIsNotNone(result)
        self.assertEqual(result["detector_gap"],[5,12])
        self.assertEqual(result["image_turn_frame"],14)
        self.assertEqual(result["decision_basis"],"estimated_only")
        self.assertEqual(result["predicted_frames"],0)
        self.assertNotIn("verdict",result)
        self.assertTrue(any(p["source"]=="arc_motion" for p in result["points"]))
        cal["motion_breaks"] = [8]
        self.assertIsNone(review())
        cal["motion_breaks"] = []
        for i in range(6,12):
            frames[i].fill(155)
        self.assertIsNone(review())

    def test_measure_pixels_never_fill_from_interpolation(self):
        frames = [np.full((100,150,3),165,np.uint8) for _ in range(4)]
        cal = dict(valid_pose=[True]*4,frame_motion=[None]+[np.eye(2,3)]*3,W=150,H=100)
        timing = dict(t_true=np.arange(4)/30,is_dup=np.zeros(4,bool))
        a = dict(frame=0,u=25,v=50,source="winA")
        b = dict(frame=3,u=100,v=50,source="winB")
        def locate():
            return between(frames,cal,timing,a,b,10.)
        self.assertEqual(locate(),[])
        cv2.circle(frames[1],(48,52),5,(25,35,145),-1)
        cv2.circle(frames[2],(77,49),5,(25,35,145),-1)
        hits = locate()
        self.assertEqual([(p["frame"],p["u"],p["v"]) for p in hits],[(1,48.,52.),(2,77.,49.)])
        self.assertTrue(all(p["bracket"] == [0,3] for p in hits))
        cal["motion_breaks"] = [2]
        self.assertFalse(locate())
        cal["motion_breaks"] = []
        cal["valid_pose"][2] = False
        self.assertFalse(locate())
        cal["valid_pose"][2] = True
        timing["is_dup"][3] = True
        self.assertFalse(locate())
        timing["is_dup"][3] = False
        b["source"] = "pass2_motion"
        self.assertFalse(locate())

    def test_bracketed_reversal_and_independent_observations(self):
        cal,timing,points,tb,_ = generated_delivery(30,pan=.0001)
        last = int(tb*30)
        del points[last]
        frames = [np.zeros((1280,720,3),np.uint8)]*30
        solver = RK4DragPhysicsDRS()
        report = {}
        fit = recover_turn(frames,cal,timing,points,solver,report)
        self.assertIsNotNone(fit)
        self.assertLess(abs(fit["t_bounce_abs"]-tb),.02)
        result = solver.fit_joint_drs(fit,points,cal,timing)
        self.assertFalse(tracking_issues(result,cal))
        right = result["recovered_bracket"][1]
        next(p for p in result["inliers"] if p["frame"] == right)["source"] = "pass2_motion"
        self.assertIn("Recovered bounce lacks detector support on both sides",tracking_issues(result,cal))
        cal["motion_breaks"] = [last]
        self.assertIsNone(recover_turn(frames,cal,timing,points,solver,{}))
        cal["motion_breaks"] = []
        self.assertIsNone(recover_turn(frames,cal,timing,{i:r for i,r in points.items() if i<=last+2},solver,{}))

    def test_no_downward_only_or_motion_only_fit(self):
        cal,timing,points,tb,_ = generated_delivery(30)
        for i,rows in points.items():
            rows[0]["source"] = "incoming_motion"
        self.assertIsNone(recover_turn([],cal,timing,points,RK4DragPhysicsDRS(),{}))
        for i,rows in points.items():
            rows[0].update(source="winA",u=320+i*3,v=450+10*i)
        self.assertIsNone(recover_turn([],cal,timing,points,RK4DragPhysicsDRS(),{}))

