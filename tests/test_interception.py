"""Independent first-contact geometry and flight refit tests."""
from copy import deepcopy
from unittest import TestCase

import cv2
import numpy as np

from drs_core.contact import position
from drs_core.lbw import review_delivery
from drs_core.replay_review import UMPIRE, replay_review
from drs_core.creases import OFFSET
from drs_core.elevated import fit_elevated
from drs_core.interception import _objects, _rank, _sweep, intercept, refit_full
from drs_core.physics_drs import RK4DragPhysicsDRS, project_per_frame
from drs_core.stance import stance_depth
from test_elevated import camera, generated_delivery


class InterceptionTests(TestCase):
    def sweep(self, kind, depth, x=0.):
        times = np.linspace(-.06,.06,481)
        ball = np.column_stack((times*0,18.5+20*times,.4+times))
        segments = [dict(time_s=t,axis_m=[[x,20-depth,0.],[x,20-depth,.65]])
                    for t in (-.05,.05)]
        gear = dict(kind=kind,segments=segments,depth_sigma_m=.16)
        return dict(gear,**_sweep(gear,times,ball,30,20.))

    def test_bat_first_and_pad_first(self):
        for first,second in (("bat","pad"),("pad","bat")):
            early = self.sweep(first,1.85)
            late = self.sweep(second,1.15)
            result,order = _rank([late,early])
            self.assertIs(result,early)
            self.assertEqual(order,first+"_candidate")
            self.assertGreater(early["target_from_stumps_m"],1.85)
            self.assertLess(early["entry_s"],late["entry_s"])

    def test_overlapping_uncertainty_cannot_confirm_bat_order(self):
        early = self.sweep("bat",1.6)
        late = self.sweep("pad",1.5)
        self.assertEqual(_rank([early,late])[1],"ambiguous")
        edge = self.sweep("bat",1.6,.105)
        self.assertNotIn("entry_s",edge)
        self.assertEqual(_rank([edge,late])[1],"ambiguous")
        miss = self.sweep("bat",1.6,.25)
        self.assertNotIn("possible_s",miss)
        self.assertEqual(_rank([miss,late])[1],"pad_candidate")
        self.assertEqual(_rank([miss]),(None,"unresolved"))

    def scene(self):
        cal = camera(3,pan=.0001)
        clock = dict(t_true=np.arange(3)/30,is_dup=np.zeros(3,bool),effective_fps=30)
        frames,rows = [],[]
        length = cal["pitch_length_m"]
        for i in range(3):
            image = np.full((1280,720,3),(45,70,90),np.uint8)
            def project(x,depth,z):
                uv = project_per_frame(np.array([[x,length-depth,z]]),np.array([i]),cal)
                return np.rint(uv[0]).astype(int).tolist()
            cv2.line(image,project(-1.2,OFFSET,0),project(1.2,OFFSET,0),(230,230,230),1)
            shins = []
            for x,depth in ((-.20,1.65),(.22,.84)):
                foot = project(x,depth,0)
                knee = project(x,depth,.50)
                cv2.rectangle(image,(foot[0]-8,knee[1]),(foot[0]+8,foot[1]),(200,200,200),-1)
                cv2.rectangle(image,(foot[0]-8,foot[1]+1),(foot[0]+8,foot[1]+2),(22,22,22),-1)
                shins.append([knee,project(x,depth,.09)])
            blade = [project(0,1.54,z) for z in (.50,.20)]
            toe = project(0,1.54,0)
            cv2.rectangle(image,(toe[0]-6,blade[0][1]),(toe[0]+6,toe[1]),(90,155,225),-1)
            rows.append(dict(frame=i,shins=shins,shin=shins[0],blade=blade,blade_width_px=12.,
                             projected_pixel=project(-.20,1.65,.38)))
            frames.append(image)
        contact = dict(window=rows,nearest_frame=1,pad_candidate=True,bat_candidate=True,
                       deflection=dict(position_m=[-.2,length-1.65,.38],time_s=.034))
        return frames,cal,clock,contact

    def test_both_legs_and_blade_have_independent_crease_anchors(self):
        frames,cal,clock,contact = self.scene()
        foot = stance_depth(contact,frames,cal,clock)
        gear = _objects(contact,frames,cal,clock,foot)
        self.assertEqual([g.get("foot",g["kind"]) for g in gear],["front","back","bat"])
        for g,depth in zip(gear,[1.65,.84,1.54]):
            self.assertAlmostEqual(g["ground_beyond_crease_m"],depth-OFFSET,delta=.085)

    def test_unstable_bat_or_duplicate_exposures_supply_no_depth(self):
        frames,cal,clock,contact = self.scene()
        for i in (0,2):
            contact["window"][i].pop("blade")
            contact["window"][i].pop("blade_width_px")
        gear = _objects(contact,frames,cal,clock,None)
        self.assertNotIn("bat",[g["kind"] for g in gear])
        clock["is_dup"][[0,2]] = True
        self.assertEqual(_objects(contact,frames,cal,clock,None),[])

    def test_unstable_toe_and_missing_chalk(self):
        frames,cal,clock,contact = self.scene()
        image = frames[1]
        u,v = contact["window"][1]["blade"][1]
        image[v:v+34,u-6:u+7] = [90,155,225]
        debug = {}
        gear = _objects(contact,frames,cal,clock,None,debug)
        self.assertEqual(debug["toe_status"],"unstable")
        self.assertNotIn("bat",[g["kind"] for g in gear])
        for frame in frames:
            frame.fill(0)
        result = intercept({},contact,frames,cal,clock,None,None)
        self.assertEqual(result["status"],"no_ground_reference")
        self.assertEqual(result["order"],"unresolved")

    def test_full_automatic_review_with_visible_sole(self):
        cal,clock,points,_,_ = generated_delivery(30)
        solver = RK4DragPhysicsDRS()
        track = solver.fit_joint_drs(fit_elevated(points,cal,clock,solver),points,cal,clock)
        end = max(points)
        time = clock["t_true"][end]+.022
        ball = position(track,[time],solver)[0]
        u,v = project_per_frame([ball],[end],cal)[0]
        departure = {}
        for i in range(end+1,end+5):
            dt = clock["t_true"][i]-time
            departure[i] = [dict(u=u-900*dt,v=v-120*dt,source="winA",frame=i,conf=.8)]
        length = solver.pitch_length_m
        def pixel(x,y,z):
            return np.rint(project_per_frame(np.array([[x,y,z]]),[end],cal)[0]).astype(int).tolist()
        image = np.full((1280,720,3),(50,80,125),np.uint8)
        cv2.line(image,pixel(-1.2,length-OFFSET,0),pixel(1.2,length-OFFSET,0),(230,230,230),1)
        foot_y = ball[1]+.22
        knee = pixel(ball[0],foot_y,.57)
        x,y = pixel(ball[0],foot_y,0)
        cv2.rectangle(image,(x-8,knee[1]),(x+8,y),(210,210,210),-1)
        cv2.rectangle(image,(x-8,y+1),(x+8,y+2),(22,22,22),-1)
        kp = np.zeros((17,2))
        kp[13],kp[15] = knee,pixel(ball[0],foot_y,.07)
        pose = dict(keypoints=kp,keypoint_conf=(kp[:,0]>0).astype(float),batter_box=[x-45,y-230,x+45,y])
        before = deepcopy(track)
        review_delivery(track,None,[image]*30,departure,cal,clock,solver,lambda *args:pose,
                        dict(first_contact="unknown",delivery="unknown"))
        contact = track["contact"]
        self.assertEqual(contact["interception"]["earliest_kind"],"pad")
        self.assertTrue(contact["stance"]["refit_wicket"])
        self.assertEqual(contact["stance"]["unconstrained_wicket_m"],before["r_stumps"])
        review = replay_review(track,cal)
        self.assertEqual(review.cards["decision"],UMPIRE)
        np.testing.assert_allclose(review.marker,contact["deflection"]["position_m"])
        np.testing.assert_allclose(review.future[-1],track["r_stumps"],atol=.001)

    def test_full_flight_refit_preserves_pixels_and_recomputes_projection(self):
        cal,clock,points,_,_ = generated_delivery(30)
        solver = RK4DragPhysicsDRS()
        seed = fit_elevated(points,cal,clock,solver)
        track = solver.fit_joint_drs(seed,points,cal,clock)
        snapshot = deepcopy(track)
        when = track["inliers"][-1]["t_true"]+.01
        def depth(flight):
            return solver.pitch_length_m-position(flight,[when],solver)[0,1]
        constraint = dict(time_s=when,target_from_stumps_m=depth(track)-.12,depth_sigma_m=.20)
        fit = refit_full(track,cal,clock,solver,constraint)
        self.assertIsNotNone(fit)
        self.assertEqual(snapshot,track)
        self.assertLess(abs(depth(fit)-constraint["target_from_stumps_m"]),.12)
        self.assertFalse(np.allclose(track["r_stumps"],fit["r_stumps"]))
        self.assertEqual([(p["frame"],p["u"],p["v"]) for p in fit["inliers"]],
                         [(p["frame"],p["u"],p["v"]) for p in track["inliers"]])
        self.assertIsNone(refit_full(dict(track,impact_source="reviewed_frame"),cal,clock,solver,constraint))
        self.assertIsNone(refit_full(track,cal,clock,solver,dict(constraint,time_s=when-.05)))
