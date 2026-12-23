"""Independent camera and trajectory tests without model files."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from drs_core.elevated import camera_profile, fit_elevated, measure_gaps, plane_map, release_cue
from drs_core.metrology import BALL_RADIUS_M, DEFAULT_PITCH_LENGTH, TrackingUnavailable
from drs_core.physics_drs import RK4DragPhysicsDRS, find_bounce_rk4, integrate_rk4_drag, project_per_frame


def camera(n, distance=60., height=11., pan=0.):
    eye = np.array([0.,-distance,height])
    rotations = np.array([[np.pi/2+np.arctan2(height,distance+10.), pan*i,0.] for i in range(n)])
    translations = np.array([-cv2.Rodrigues(rv)[0] @ eye for rv in rotations])
    f = distance*155.
    return dict(K=np.array([[f,0.,360.],[0.,f,640.],[0.,0.,1.]]),dist=np.zeros(4),
                W=720,H=1280,rvecs=rotations,tvecs=translations,valid_pose=np.ones(n,bool),
                pitch_length_m=DEFAULT_PITCH_LENGTH,frame_motion=[np.eye(2,3)]*n)


def generated_delivery(fps,pan=0.):
    cal = camera(fps,pan=pan)
    times = np.arange(fps)/fps
    timing = dict(effective_fps=fps,t_true=times,is_dup=np.zeros(fps,bool))
    r0 = np.array([-.65,2.,2.1])
    v0 = np.array([1.35,32.,-3.3])
    tb, rb, vb = find_bounce_rk4(r0,v0)
    v1 = np.array([1.0,vb[1]*.86,-vb[2]*.56])
    pre = times <= tb
    pos = np.zeros((fps,3))
    pos[pre] = integrate_rk4_drag(r0,v0,times[pre])[0]
    pos[~pre] = integrate_rk4_drag(rb,v1,times[~pre]-tb)[0]
    xy = project_per_frame(pos,np.arange(fps),cal)
    points = {i:[dict(frame=i,u=u,v=v,conf=.75,sigma=1.5,source="winA")]
              for i,(u,v) in enumerate(xy) if pos[i,1] < 18.8}
    return cal,timing,points,tb,rb


class ElevatedTests(unittest.TestCase):
    def test_select_camera_by_geometry(self):
        self.assertEqual(camera_profile(camera(5)), "elevated")
        self.assertEqual(camera_profile(camera(5,5.,2.)), "close")
        self.assertEqual(camera_profile(camera(5),"close"), "close")
        cal = camera(5)
        cal["valid_pose"][:] = False
        with self.assertRaises(TrackingUnavailable):
            camera_profile(cal)

    def test_ray_intersection_at_ball_height(self):
        cal = camera(1)
        bounce = np.array([.15,14.5,BALL_RADIUS_M])
        xy = project_per_frame([bounce],[0],cal)[0]
        q = np.linalg.solve(plane_map(cal,0),np.r_[xy,1.])
        np.testing.assert_allclose(q[:2]/q[2],bounce[:2])

    def test_two_framerates_and_pan(self):
        for fps, pan in ((30,0.),(60,.00012)):
            with self.subTest(fps=fps):
                cal,timing,points,tb,rb = generated_delivery(fps,pan)
                solver = RK4DragPhysicsDRS()
                pre = fit_elevated(points,cal,timing,solver)
                self.assertLess(abs(pre["observed_turn"]-tb)*fps,.3)
                self.assertLess(np.linalg.norm(pre["r_bounce"]-rb),.25)
                fit = solver.fit_joint_drs(pre,points,cal,timing)
                self.assertLess(abs(fit["t_bounce_abs"]-tb)*fps,.3)
                self.assertLess(fit["rmse_px"],1.)
                self.assertGreaterEqual(fit["n_post_inliers"],3)

    def test_no_reversal_or_duplicate_post(self):
        cal,timing,points,tb,_ = generated_delivery(30)
        solver = RK4DragPhysicsDRS()
        for i in points:
            if i/30 > tb:
                timing["is_dup"][i] = True
        with self.assertRaises(TrackingUnavailable):
            fit_elevated(points,cal,timing,solver)
        for i in points:
            points[i][0].update(u=310+6*i,v=550+3*i)
        timing["is_dup"][:] = False
        with self.assertRaises(TrackingUnavailable):
            fit_elevated(points,cal,timing,solver)

    def test_no_motion_interpolation(self):
        cal = camera(3)
        frames = [np.full((1280,720,3),150,np.uint8) for _ in range(3)]
        timing = dict(t_true=np.arange(3)/30,is_dup=np.zeros(3,bool))
        pre = dict(t_bounce_abs=-.01,r_bounce=np.array([0.,13.,BALL_RADIUS_M]),
                   full_chain=[dict(frame=0,u=300,v=550),dict(frame=2,u=320,v=490)])
        candidates = {}
        self.assertEqual(measure_gaps(frames,cal,timing,pre,candidates),[])
        cv2.circle(frames[1],(312,520),4,(50,50,50),-1)
        self.assertEqual(measure_gaps(frames,cal,timing,pre,candidates),[1])
        self.assertEqual(candidates[1][0]["u"],312.)
        timing["is_dup"][1] = True
        self.assertEqual(measure_gaps(frames,cal,timing,pre,{}),[])

    def test_no_pose_prior_when_clip_starts_in_flight(self):
        cal,timing,_,_,_ = generated_delivery(30)
        self.assertIsNone(release_cue([],cal,timing,dict(f0=0),None))

    def test_release_cue_needs_moving_hand_and_stable_ankle(self):
        cal,timing,_,_,_ = generated_delivery(30)
        frames = [np.zeros((1280,720,3),np.uint8)]*2
        def project(i,xyz):
            return project_per_frame(np.array([xyz]),[i],cal)[0]
        ball = project(1,[-.5,2.,2.2])
        pre = dict(f0=1,pre_inliers=[dict(u=ball[0],v=ball[1])],r0=[-.5,2.,2.2])
        y0 = max(0,round(min(project(1,[0.,DEFAULT_PITCH_LENGTH,0.])[1],ball[1])-128))

        def pose(hand_z,foot_y):
            person = np.zeros((1,17,3))
            for idx,z,y in [(5,1.45,1.),(6,1.45,1.),(9,hand_z,1.2),(15,.1,foot_y)]:
                u,v = project(0,[-.5,y,z])
                person[0,idx] = [u,v-y0,.95]
            tensor = SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:person))
            return [SimpleNamespace(keypoints=SimpleNamespace(data=tensor))]

        def cue(hand_z,foot_y):
            samples = iter([pose(2.15,1.),pose(hand_z,foot_y)])
            model = SimpleNamespace(predict=lambda *a,**kw:next(samples))
            return release_cue(frames,cal,timing,pre,model)
        self.assertAlmostEqual(cue(1.85,1.)["ankle_y_m"],1.)
        self.assertIsNone(cue(2.15,1.))
        self.assertIsNone(cue(1.85,2.))

