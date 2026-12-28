"""P1 checks on synthetic footage, calibrated geometry and competing evidence."""
from unittest import TestCase

import cv2
import numpy as np

from drs_core.contact import classify_contact, swept_gear
from drs_core.metrology import icc_stump_world_points
from drs_core.uncertainty import bounce_review, screen_projection
from drs_core.wicket import wicket_motion
from test_elevated import camera


class EvidenceTests(TestCase):
    def setUp(self):
        self.cal = camera(12,pan=.00012)
        self.cal["quality"] = dict(grade="measured",max_wicket_sigma_px=.5)
        self.clock = dict(t_true=np.arange(12)/30,effective_fps=30.,is_dup=np.zeros(12,bool))
        self.track = dict(t0_abs=0.,t_stumps_rel=.2,r_stumps=[0.,20.1168,.45],
                          r_bounce=[.112,12.,.036],t_bounce_abs=.08,impact_frame=6,
                          inliers=[dict(phase="post",frame=i,source="winA",err_px=1.) for i in (4,5,6)])

    def scene(self,tilts):
        frames = []
        for i in range(12):
            image = np.full((1280,720,3),35,np.uint8)
            rods = icc_stump_world_points()[:6].copy()
            rods[5,0] += tilts.get(i,0.)
            pts = cv2.projectPoints(rods,self.cal["rvecs"][i],self.cal["tvecs"][i],
                                    self.cal["K"],self.cal["dist"])[0].reshape(-1,2)
            for a,b in np.rint(pts).astype(int).reshape(3,2,2):
                cv2.line(image,a,b,(190,205,220),4)
            frames.append(image)
        return frames

    def test_displaced_stump_needs_measured_arrival(self):
        frames = self.scene({6:.08,7:.105,8:.12})
        motion = wicket_motion(self.track,frames,self.cal,self.clock)
        self.assertEqual(motion["frame"],6)
        self.assertFalse(motion["verified"])
        contact = classify_contact(dict(status="unresolved",verified=False,first_contact="unknown"),motion)
        self.assertEqual(contact["classification"],"wicket_candidate")
        self.assertEqual(contact["first_contact"],"unknown")
        for change in (dict(inliers=[]),dict(r_stumps=[.3,20.1168,.3]),dict(impact_frame=3)):
            self.assertIsNone(wicket_motion(dict(self.track,**change),frames,self.cal,self.clock))
        self.cal["motion_breaks"] = [6]
        self.assertIsNone(wicket_motion(self.track,frames,self.cal,self.clock))

    def test_static_stumps_and_single_exposure_do_not_qualify(self):
        for tilts in ({},{6:.08},{7:.08,8:.1}):
            self.clock["is_dup"][8] = True
            self.assertIsNone(wicket_motion(self.track,self.scene(tilts),self.cal,self.clock))

    def test_gear_order_and_competing_wicket(self):
        for order in ("bat_candidate","pad_candidate","ambiguous"):
            row = dict(status="ambiguous",nearest_frame=5,interception=dict(status="supported",order=order))
            self.assertEqual(classify_contact(row)["classification"],order)
            self.assertEqual(classify_contact(row,dict(frame=6))["classification"],"ambiguous")
        row = dict(status="bat_candidate",interception=dict(status="conflict"))
        self.assertEqual(classify_contact(row)["classification"],"unresolved")

    def test_crossing_blade_and_leg_identity(self):
        rows = [dict(frame=i,projected_pixel=[100.,100.],blade=[[x,55],[x,145]],
                     bat_reach_px=8.,shin=[[100,45],[100,155]],pad_reach_px=12.,shin_id=i)
                for i,x in enumerate((75,125))]
        sweep = swept_gear(rows,.02,np.array([0.,.04]))
        self.assertEqual(sweep,dict(bat=True))
        self.assertEqual(classify_contact(dict(status="deflection",sweep=sweep))["classification"],
                         "bat_candidate")
        self.assertEqual(classify_contact(dict(status="pad_candidate",sweep=sweep))["classification"],
                         "ambiguous")
        rows[1]["shin_id"] = 0
        self.assertTrue(swept_gear(rows,.02,np.array([0.,.04]))["pad"])
        self.assertFalse(swept_gear(rows,.02,np.array([0.,.12])))

    def test_line_margins_and_hand(self):
        def line(x,hand=None,**extra):
            return bounce_review(dict(self.track,r_bounce=[x,12.,.036],**extra),self.cal,self.clock,hand)["line"]
        self.assertEqual(line(.112),"UNCERTAIN")
        self.assertEqual(line(-.12),"UNCERTAIN")
        self.assertEqual(line(.0),"IN LINE")
        self.assertEqual(line(.32),"OUTSIDE")
        self.assertEqual(line(.32,"RHB"),"OUTSIDE LEG")
        self.assertEqual(line(.32,"LHB"),"OUTSIDE OFF")
        self.assertEqual(line(.0,bounce_samples_m=[[.18,12.,.036]]),"UNCERTAIN")
        self.cal["quality"] = {}
        self.assertEqual(line(.0),"UNKNOWN")

    def test_extension_limits_and_sensitivity(self):
        target = np.array([0.,20.1168,.4])
        def check(seconds,count=3,offset=.025,missing=False):
            sample = target+[offset,0.,.1]
            track = dict(outgoing_rmse_px=1.,sensitivity=dict(pixel_test_targets_m=[sample]*4,
                                                             pixel_test_incomplete=missing))
            return screen_projection(track,[target,sample],target,seconds,count,self.cal,6)["status"]
        self.assertEqual(check(.28),"illustrative")
        self.assertEqual(check(.28,2),"withheld")
        self.assertEqual(check(.36),"withheld")
        self.assertEqual(check(.15,offset=.32),"withheld")
        self.assertEqual(check(.18,missing=True),"withheld")
        self.cal["quality"] = {}
        self.assertEqual(check(.28),"withheld")
