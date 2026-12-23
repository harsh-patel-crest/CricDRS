"""Calibration must survive tilt and occlusion without bridging cuts or zooms."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from drs_core.creases import detect_ends, world_corners
from drs_core.metrology import DEFAULT_PITCH_LENGTH as L, StumpMetrology, icc_stump_world_points
from drs_core.pose_tracking import extend_poses, strong_measurement
from drs_core.recovery_video import draw_calibration


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.world = icc_stump_world_points()
        self.K = np.array([[800.,0.,320.],[0.,800.,240.],[0.,0.,1.]])
        self.rv, self.tv = np.array([np.pi/2,0.,0.]), np.array([0.,1.5,5.])
        self.xy = cv2.projectPoints(self.world,self.rv,self.tv,self.K,None)[0][:,0]
        self.pose = dict(K=self.K,dist=np.zeros(4),rvec=self.rv,tvec=self.tv,reproj_2d=self.xy)
        self.texture = np.random.default_rng(9).integers(0,255,(480,640,3),dtype=np.uint8)

    def test_inclined_paint_both_directions(self):
        for side, angle in ((1,0),(-1,0),(1,6),(-1,-6)):
            image = np.full((1280,800,3),(70,120,135),np.uint8)
            K = np.array([[17100.,0.,400],[0.,17100.,640],[0.,0.,1.]])
            eye = np.array([side*1.25,-73.,6.6])
            R = cv2.Rodrigues(np.array([np.pi/2+np.arctan2(6.6,83.),0.,0.]))[0]
            R = cv2.Rodrigues(np.array([0.,side*.015,0.]))[0] @ R
            R = cv2.Rodrigues(np.array([0.,0.,np.deg2rad(angle)]))[0] @ R
            truth = {}
            for far in (True,False):
                pts = cv2.projectPoints(world_corners(L,far),R,-R @ eye,K,None)[0][:,0]
                truth[far] = pts
                a,b,c,d = np.rint(pts).astype(int)
                for p,q in ((a,c),(b,d)):
                    cv2.line(image,p,2*q-p,(240,)*3,6)
                for p,q in ((a,b),(c,d)):
                    cv2.line(image,p,q,(170,195,220),2)
            found = detect_ends(image)
            self.assertEqual(len(found),2,(side,angle,truth))
            for far, points in found.items():
                np.testing.assert_allclose(points,truth[far],atol=4.)

    def test_single_anchor_off_sampling_grid(self):
        met = StumpMetrology.__new__(StumpMetrology)
        met.model_path = Path("unused/checkpoint")
        met.pitch_length_m = L
        met.world_pts = self.world
        for a in (0, 9, 12):
            frames = [cv2.warpAffine(self.texture,np.array([[1.,0.,i-a],[0.,1.,0.]]),(640,480))
                      for i in range(13)]
            met.detect_keypoints = lambda f: (self.xy,np.full(12, float(f is frames[a])))
            cal = met.calibrate_video(frames,2,False,landmarks="stumps",recover_sparse=True)
            self.assertEqual(list(cal["keyframes"]),[a])
            self.assertTrue(cal["valid_pose"].all())
            self.assertEqual(set(cal["tracked_from"].values()),{a})
            for i,rv in enumerate(cal["rvecs"]):
                xy = cv2.projectPoints(self.world,rv,cal["tvecs"][i],self.K,None)[0][:,0]
                np.testing.assert_allclose(xy,self.xy+[i-a,0.],atol=1.5)

    def test_discontinuities_stop_extension(self):
        ident = np.eye(2,3)
        for step, frame in ((None,self.texture),(ident,np.zeros_like(self.texture)),
                            (ident*1.04,self.texture)):
            valid = np.array([True,False,False,False])
            vectors = np.zeros((4,3))
            result = extend_poses([self.texture,self.texture,frame,self.texture],
                                  [None,ident,step,ident],{0:self.pose},self.world,
                                  valid,vectors,vectors.copy())
            self.assertEqual(result,{1:0})
            self.assertEqual(valid.tolist(),[True,True,False,False])

    def test_weak_single_anchor(self):
        self.assertFalse(strong_measurement(dict(rmse_px=5.),1280))
        self.assertFalse(strong_measurement(dict(rmse_px=1.,confs=np.zeros(12),max_err_px=2.),1280))
        self.assertFalse(strong_measurement(dict(rmse_px=1.,sources={"batter":"stumps","bowler":"creases"},
                                                 landmarks_2d=np.zeros((8,2))),1280))

    def test_replay_skips_invalid_poses(self):
        frame = np.zeros_like(self.texture)
        cal = dict(valid_pose=[False,True],pitch_length_m=L,K=self.K,dist=np.zeros(4),
                   rvecs=[None,self.rv],tvecs=[None,self.tv],keyframes={},tracked_from={1:3})
        self.assertEqual(draw_calibration(frame,cal,0,1.),"Camera unavailable")
        self.assertFalse(frame.any())
        self.assertEqual(draw_calibration(frame,cal,1,1.),"Tracked from frame 3")
        self.assertTrue(frame.any())

