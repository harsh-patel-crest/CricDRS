"""Synthetic two-end camera tests. No trained models or sample clip required."""
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from drs_core.creases import detect_ends, solve_ends, world_corners, relock
from drs_core.metrology import DEFAULT_PITCH_LENGTH, icc_stump_world_points, StumpMetrology
from drs_core.zoom_detector import elevated_approach


class CreaseTests(unittest.TestCase):
    def setUp(self):
        self.shape = (1280,720)
        self.length = DEFAULT_PITCH_LENGTH
        self.f = 11900.
        self.K = np.array([[self.f,0,360],[0,self.f,640],[0,0,1.]])
        eye = np.array([0.,-64.,13.])
        self.rv = np.array([np.pi/2 + np.arctan2(13.,74.),0.,0.])
        self.tv = -cv2.Rodrigues(self.rv)[0] @ eye
        self.pts = self.project(icc_stump_world_points())
        self.lines = {far:self.project(world_corners(self.length,far)) for far in (True,False)}

    def project(self,world):
        return cv2.projectPoints(world,self.rv,self.tv,self.K,None)[0][:,0]

    def test_either_wicket_obscured(self):
        for far in (True,False):
            conf = np.ones(12)
            conf[:6] = 0 if far else 1
            conf[6:] = 1 if far else 0
            s = solve_ends(self.shape,self.length,{far:self.lines[far]},self.pts,conf)
            self.assertIsNotNone(s)
            self.assertEqual(s["sources"]["batter" if far else "bowler"],"creases")
            self.assertEqual(s["sources"]["bowler" if far else "batter"],"stumps")
            np.testing.assert_allclose(s["reproj_2d"],self.pts,atol=.1)

    def test_both_hidden_and_reverse_preference(self):
        for confidence in (np.zeros(12),np.ones(12)):
            s = solve_ends(self.shape,self.length,self.lines,self.pts,confidence,prefer=True)
            self.assertEqual(set(s["sources"].values()),{"creases"})
            self.assertAlmostEqual(s["f"],self.f,delta=1.)
            locked = relock(s,self.shape,self.length,self.f)
            np.testing.assert_allclose(locked["reproj_2d"],self.pts,atol=.1)

    def test_reject_inadequate_geometry(self):
        self.assertIsNone(solve_ends(self.shape,self.length,{False:self.lines[False]},
                                     self.pts,np.zeros(12)))
        self.lines[True][1] += [30,40]
        self.assertIsNone(solve_ends(self.shape,self.length,self.lines,self.pts,np.zeros(12)))

    def test_crease_preference_reverts_to_visible_wickets(self):
        met = StumpMetrology.__new__(StumpMetrology)
        met.model_path = Path("unused/checkpoint")
        met.pitch_length_m = self.length
        met.world_pts = icc_stump_world_points()
        rv = np.array([np.pi/2,0.,0.])
        tv = np.array([0.,1.5,5.])
        K = np.array([[800.,0.,320.],[0.,800.,240.],[0.,0.,1.]])
        pts = cv2.projectPoints(met.world_pts,rv,tv,K,None)[0][:,0]
        met.detect_keypoints = Mock(return_value=(pts,np.ones(12)))
        frames = [np.zeros((480,640,3),np.uint8)]*5
        cal = met.calibrate_video(frames,keyframe_step=2,fit_k1=False,landmarks="creases")
        self.assertEqual(len(cal["keyframes"]),3)
        self.assertFalse(any("sources" in k for k in cal["keyframes"].values()))
        self.assertAlmostEqual(cal["f_locked"],800.,delta=.5)

    def test_white_paint_detector(self):
        frame = np.full((*self.shape,3),(65,120,135),np.uint8)
        self.assertFalse(detect_ends(frame))
        for far,pts in self.lines.items():
            a,b,c,d = np.rint(pts).astype(int)
            for p,q in ((a,c),(b,d)):
                cv2.line(frame,tuple(p),tuple(2*q-p),(240,)*3,4)
        self.assertFalse(detect_ends(frame))
        for pts in self.lines.values():
            a,b,c,d = np.rint(pts).astype(int)
            for p,q in ((a,b),(c,d)):
                cv2.line(frame,tuple(p),tuple(q),(170,195,220),2)
        found = detect_ends(frame)
        self.assertEqual(len(found),2)
        for far,pts in found.items():
            np.testing.assert_allclose(pts,self.lines[far],atol=4.)

    def test_zoom_requires_both_phases(self):
        rows = [(i,-.8+.1*i,y,.72) for i,y in enumerate((.95,1.05,1.15,1.28,1.1,.78))]
        self.assertIsNone(elevated_approach(rows[:-1],30,20))
        self.assertIsNone(elevated_approach(rows*2,30,6))
        self.assertEqual(elevated_approach(rows,30,20)[0],7)
