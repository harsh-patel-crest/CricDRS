"""Synthetic two-wicket camera with a known ground plane and delivery stride."""
import json
import unittest

import cv2 as cv
import numpy as np

from drs_core.creases import OFFSET
from drs_core.noball import analyze, Pose
from drs_core.noball_contact import observed_shoe
from drs_core.noball_camera import camera_track, ground_margin, resolve_line, virtual_line
from drs_core.noball_geometry import rear_shoe
from drs_core.stance import camera_rays


def camera(y=250, move=0):
    # Optical axis passes through the popping crease.
    c,s = .8,.6
    rot = np.array([[1.,0,0],[0,-s,-c],[0,c,-s]])
    eye = np.array([0.,OFFSET-6*c,6*s])
    keyframes = {i:dict(observations={},rmse_px=1.,
                        uncertainty=dict(focal_relative_sigma=.04,wicket_sigma_px=1.))
                 for i in (0,3,6)}
    return dict(W=480,H=420,pitch_length_m=20.1168,keyframes=keyframes,
                K=np.array([[840.,0,240],[0,840.,y],[0,0,1.]]),dist=np.zeros(5),
                rvecs=[cv.Rodrigues(rot)[0]]*7,valid_pose=np.ones(7,bool),
                tvecs=[-rot@eye+[0.,move*i/140.,0.] for i in range(7)])


def simulate(cal, stripe=None, swap=False, overlap=False, late_ankle=False,
             crouch=False, heel_shift=None):
    rows, frames = {}, []
    for i in range(7):
        k = np.zeros((17,3))
        k[:,2] = .95
        k[11:13,:2] = 200,210-6*i
        k[5:7,:2] = 200,130-6*i
        if crouch:
            k[5:7,1] = 130+2*i
            k[11:13,1] = 210+2*i
        k[10,:2] = 280,10 if i==4 else 135
        k[9,:2] = 150,200
        k[15,:2] = [(250,213),(220,230),(188,248),(160,265),(156,266),
                      (156,266),(156,266)][i]
        if crouch and i==2:
            k[15,:2] = 170,248
        k[16,:2] = 323,200 if i>=5 else 272
        if late_ankle and i==2:
            k[15,:2] = 152,255
        if overlap and i in (3,4):
            k[16,:2] = k[15,:2]+[3,3]
        if swap:
            k[[15,16,9,10]] = k[[16,15,10,9]]
        frame = np.full((420,480,3),80,np.uint8)
        if stripe:
            cv.line(frame,(0,stripe),(479,stripe),(235,235,235),3)
        x,y = k[16 if swap else 15,:2].astype(int)
        if late_ankle and i==2:
            x,y = 160,265
        y += (heel_shift or {}).get(i,0)
        cv.rectangle(frame,(x-10,y+2),(x+10,y+20),(240,240,240),-1)
        rows[i] = [k]
        frames.append(frame)
    result = analyze(frames,list(rows),rows,camera_track(cal,30),30)
    json.dumps(result,allow_nan=False)
    return result


class UmpireCameraTests(unittest.TestCase):
    def test_airborne_pause_before_actual_plant(self):
        cal = camera()
        cal["valid_pose"] = np.ones(12,bool)
        for key in ("rvecs","tvecs"):
            cal[key] = [cal[key][0]]*12
        frames,rows = [],{}
        for i,y in enumerate([260,257,253,250,250,250,253,265,265,265,265,265]):
            k = np.ones((17,3))
            k[5:7,:2],k[11:13,:2] = (200,120),(200,200)
            k[9,:2],k[10,:2] = (150,190),(280,10 if i==8 else 160)
            x = max(160,220-25*i)
            k[15,:2],k[16,:2] = (x,y),(325,200 if i>=9 else 285)
            frame = np.full((420,480,3),80,np.uint8)
            cv.rectangle(frame,(x-10,y+2),(x+10,y+20),(240,240,240),-1)
            frames.append(frame)
            rows[i] = [k]
        result = analyze(frames,list(rows),rows,camera_track(cal,45),45)
        self.assertEqual(result["landing_window"],[7,8])
        self.assertEqual(result["decision"],"FAIR FRONT FOOT")

    def test_crouched_delivery_needs_approach_and_sustained_sole(self):
        for swap in (False,True):
            result = simulate(camera(),crouch=True,swap=swap)
            self.assertEqual(result.get("plant_method"),"stationary_sole",result["reasons"])
            self.assertEqual(result["landing_window"],[3,4])
            self.assertEqual(result["decision"],"FAIR FRONT FOOT")
            self.assertTrue(result["heel_contact"]["following_frame_support"])
            self.assertFalse(result["heel_contact"]["heel_height_resolved"])
            # Remove the supporting third picture. A later stable pair must
            # not qualify as the initial impact.
            bad = simulate(camera(),crouch=True,swap=swap,heel_shift={5:10})
            self.assertIsNone(bad["decision"])

    def test_ankle_freeze_does_not_imply_a_stable_sole(self):
        for shift in ({4:9},{5:9}):
            review = simulate(camera(),heel_shift=shift)
            self.assertIsNone(review["decision"])
            self.assertFalse(review["heel_contact"]["stable"])

    def test_stationary_overlay_and_coloured_shoe(self):
        frame = np.full((300,320,3),(61,151,94),np.uint8)
        k = np.ones((17,3))
        k[15,:2],k[16,:2] = [151,142],[220,136]
        p = Pose(10,k,np.array([180,70]),90.)
        line = dict(centre=185.,base=150.,width=0.,slope=0.)
        for colour in [(240,240,240),(49,48,199)]:
            shoe = frame.copy()
            shoe[145:165,140:165] = colour
            # A compact piece of a logo can pass every spatial check.
            mask = observed_shoe(p,15,[frame]*10+[shoe],{},list(range(11)),30,line)
            self.assertIsNotNone(mask)
            self.assertEqual(mask[:,1].max(),164)
            self.assertIsNone(observed_shoe(p,15,[shoe]*11,{},list(range(11)),30,line))

    def test_stationary_heel_precedes_ankle_stop(self):
        review = simulate(camera(),late_ankle=True)
        self.assertEqual(review["ankle_stop_frame"],3)
        self.assertEqual(review["landing_window"],[2,3])
        self.assertEqual(review["decision"],"FAIR FRONT FOOT")

    def test_absent_paint_both_bowling_arms(self):
        for swap in (False,True):
            for y,expected in ((250,"FAIR FRONT FOOT"),(310,None),(330,"NO BALL")):
                with self.subTest(y=y,swap=swap):
                    result = simulate(camera(y),swap=swap)
                    self.assertEqual(result["decision"],expected,result["reasons"])
                    self.assertEqual(result["crease_source"],"projected")
                    self.assertEqual(result["front_foot"],"right" if swap else "left")
                    self.assertEqual(result["bowling_arm"],"left" if swap else "right")
                    self.assertEqual(result["landing_window"],[3,4])
                    lo,hi = result["margin_range_cm"]
                    if expected is None:
                        self.assertLess(lo,0)
                        self.assertGreater(hi,0)

    def test_agreement_and_conflict_with_back_edge(self):
        confirmed = simulate(camera(),stripe=248)
        self.assertEqual(confirmed["crease_source"],"paint_confirmed")
        conflict = simulate(camera(),stripe=230)
        self.assertIsNone(conflict["decision"])
        self.assertIn("disagrees",conflict["reasons"][0])

    def test_motion_and_missing_support(self):
        cal = camera(move=2)
        result = simulate(cal)
        self.assertAlmostEqual(result["projected_crease"]["4"]["centre"],258)
        self.assertAlmostEqual(result["camera_shift_px"][1],2)
        cal["valid_pose"][4] = False
        self.assertIsNone(simulate(cal)["decision"])
        cal = camera()
        cal["alignment_only"] = True
        self.assertIsNone(simulate(cal)["decision"])
        cal = camera()
        cal["motion_breaks"] = [4]
        self.assertIsNone(simulate(cal)["decision"])
        self.assertIsNone(resolve_line(dict(reliable=False),None,100))

    def test_known_ground_depth_and_elevation(self):
        cal = camera()
        ref = camera_track(cal,30)["by_frame"][3]
        project,_ = camera_rays(cal,3)
        for height in (0.,.08,.16):
            point = project([[-.5,OFFSET+.2,height]])[0]
            obs = dict(shoe_point=point,line=virtual_line(ref),margin_px=0.,
                       range_px=[-1.,1.],mask_allowance_px=0.)
            measurement = ground_margin(cal,3,ref,obs)
            lo,hi = measurement["margin_range_cm"]
            self.assertLess(lo,-20)
            self.assertGreater(hi,-20)
            if height==0:
                np.testing.assert_allclose(measurement["ground_point_m"],[-.5,OFFSET+.2])
            else:
                self.assertGreater(measurement["ground_point_m"][1],OFFSET+.2)

    def test_overlap_and_dark_heel(self):
        result = simulate(camera(),overlap=True)
        self.assertTrue(result["ambiguous_feet"])
        self.assertIsNone(result["decision"])
        img = np.full((300,300,3),160,np.uint8)
        img[130:154,100:126] = 42
        line = virtual_line(camera_track(camera(),30)["by_frame"][0])
        ankle = np.array([113.,129.])
        self.assertIsNotNone(rear_shoe(img,ankle,np.array([180.,150.]),90,line))
        self.assertIsNone(rear_shoe(img,ankle,np.array([120.,133.]),90,line))
