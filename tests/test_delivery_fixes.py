"""Regression cases for small targets, competing lanes, late returns and zoom."""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from drs_core.active_pitch import batter_region, restrict_peaks
from drs_core.ball_recovery import bridge_departure
from drs_core.contact import deflection
from drs_core.delivery_window import approach_window, off_lane, same_approach
from drs_core.physics_drs import compute_true_frame_timing
from drs_core.replay_review import ReplayReview, UMPIRE
from drs_core.temporal_tracking import supported_options
from drs_core.zoom_detector import detect


class ClockTests(unittest.TestCase):
    def test_small_motion_between_grid_samples_is_visible(self):
        a = np.zeros((128,128,3),np.uint8)
        b = a.copy()
        b[2:6,2:6] = 240
        clock = compute_true_frame_timing([a,b,b,b],60., timestamps=[1.,1.02,1.05,1.08])
        self.assertEqual(clock["n_duplicates"],2)
        np.testing.assert_allclose(clock["t_true"], [0.,.02,.02,.02])

    def test_variable_intervals_override_nominal_and_ignore_frozen_tail(self):
        frames = [np.full((32,32,3),i,np.uint8) for i in range(4)]
        frames.append(frames[-1])
        t = compute_true_frame_timing(frames,30.,timestamps=[2.,2.03,2.07,2.12,2.16])
        np.testing.assert_allclose(t["t_true"],[0.,.03,.07,.12,.12])
        self.assertEqual(t["time_source"],"presentation")

    def test_capture_override_and_invalid_pts(self):
        frames = [np.full((32,32,3),i,np.uint8) for i in range(4)]
        for pts, rate, expected in (([0,.02,.05,.08],120.,120.),([0,0,0,0],None,30.),
                                    ([0,.02,np.nan,.08],None,30.)):
            clock = compute_true_frame_timing(frames,30.,rate,pts)
            np.testing.assert_allclose(clock["t_true"],np.arange(4)/expected)


class PitchTests(unittest.TestCase):
    def test_consistent_batter_selects_local_heatmap_peak(self):
        frame = np.zeros((1280,720,3),np.uint8)
        pose = Mock()
        output = pose.predict.return_value = [Mock()]
        output[0].boxes.xyxy.cpu.return_value.numpy.return_value = np.array(
            [[363,520,412,645],[650,520,705,645]],float)
        region = batter_region([frame]*30,pose)
        self.assertIsNotNone(region)
        heat = np.zeros((12,1280,720),np.float32)
        heat[:,642,690] = .99
        heat[:,642,385] = .8
        restrict_peaks(heat,frame,(1,0,0,0,0),region)
        self.assertEqual(heat[2,642,690],0.)
        self.assertGreater(heat[2,642,385],.75)
        self.assertGreater(heat[8,642,690],.95)

    def test_watermark_requires_visual_support(self):
        im = np.zeros((1280,720,3),np.uint8)
        for present in (False,True):
            if present:
                cv2.circle(im,(83,939),26,(255,255,255),-1)
                im[927:951,123:270:2]=255
            heat = np.ones((12,1280,720),np.uint8)
            restrict_peaks(heat,im,(1,0,0,0,0),None)
            self.assertEqual(heat[2,939,83],int(not present))
            self.assertEqual(heat[2,600,360],1)

    def test_pose_ambiguity_does_not_force_a_wicket(self):
        pose = Mock()
        result = Mock()
        pose.predict.return_value = [result]
        result.boxes.xyxy.cpu.return_value.numpy.return_value = np.empty((0,4))
        self.assertIsNone(batter_region([np.zeros((500,300,3),np.uint8)]*20,pose))


class DeliveryTests(unittest.TestCase):
    def test_motion_and_approach_must_agree(self):
        times = np.arange(100)/30
        rows = [(i, .2, -2+.18*(i-15), .7) for i in range(15,27)]
        motion = np.zeros(100)
        self.assertIsNone(approach_window(rows,motion,times))
        motion[29:32]=.08
        motion[76:83]=.3
        bound = approach_window(rows,motion,times)
        self.assertEqual(bound["activity_frame"],29)
        self.assertLess(bound["end"],76)
        self.assertIsNone(approach_window(rows+[(i+50,x,y,c) for i,x,y,c in rows],motion,times))

    def test_recovery_cannot_switch_to_disjoint_return(self):
        times = np.arange(197)/60.
        def allowed(a,b):
            return same_approach([dict(frame=a),dict(frame=b)],times,dict(incoming_span=[60,83]))
        self.assertFalse(allowed(155,180))
        self.assertTrue(allowed(70,87))

    def test_only_low_distant_side_trails_are_withheld(self):
        cal = dict(pitch_length_m=20.,rvecs=np.zeros((6,3)),tvecs=np.zeros((6,3)),
                   K=np.eye(3),dist=None)
        pts = [dict(frame=i,u=590.,v=610.,source="winA") for i in range(6)]
        projection = np.array([[[350.,600.]],[[350.,550.]]])
        with patch("cv2.projectPoints",return_value=(projection,None)):
            self.assertTrue(off_lane(pts,cal))
            pts[0]["u"] = 390.
            self.assertFalse(off_lane(pts,cal))

    def test_conflicting_zoom_falls_back_to_approximate_activity(self):
        region = dict(start=40,end=104,activity_frame=93,zoom_start=79)
        bases = np.tile([350.,600.],(197,1))
        with patch("drs_core.zoom_detector.follow_wicket",return_value=(bases,np.full(197,50.),True)), \
             patch("drs_core.zoom_detector.collect",return_value=([],np.zeros(197))), \
             patch("drs_core.zoom_detector.approach",return_value=(173,"late")), \
             patch("drs_core.zoom_detector.InferenceDevice"):
            target = detect("video",197,720,1280,60.,"cal","ball",None,delivery_window=region)
            region.pop("activity_frame")
            with self.assertRaisesRegex(ValueError, "No supported zoom time"):
                detect("video",197,720,1280,60.,"cal","ball",None,delivery_window=region)
        self.assertEqual(target.frame,93)
        self.assertTrue(target.partial_approach)

    def test_deflection_with_one_cluttered_exposure_needs_unique_support(self):
        first = {i:[dict(source="winA",conf=.8,u=i,v=1)] for i in range(1,6)}
        timing = dict(t_true=np.arange(6)/30.,effective_fps=30.,is_dup=np.zeros(6,bool))
        def detection(track, cal, solver, end, rows, t, fps):
            ids = [i for i,_ in rows]
            if 1 in ids and 5 in ids and 3 not in ids:
                return dict(frames=ids, residual_px=.8, score_gain=16.)
        with patch("drs_core.contact.plane_map",return_value=np.eye(3)), \
             patch("drs_core.contact._change",side_effect=detection) as fit:
            cal = dict(valid_pose=[True]*6)
            result = deflection({},first,cal,timing,None,0)
            self.assertEqual(result["excluded_frame"],3)
            self.assertEqual(result["frames"],[1,2,4,5])
            fit.side_effect = [None,None,result,result,None]
            self.assertIsNone(deflection({},first,cal,timing,None,0))

    def test_bidirectional_branch_preserves_real_pixels(self):
        path = np.array([[10.*i,20.] for i in range(5)])
        def p(i,x):
            return dict(frame=i,u=x,v=20.,source="winA")
        rows = [(1,[(1.,p(1,10.))]),(2,[(1.7,p(2,26.)),(.95,p(2,20.1))]),(3,[(1.,p(3,30.))])]
        runs = list(supported_options(rows,path,np.arange(5)/30.,{2:6.}))
        self.assertEqual([r[1]["u"] for r in runs],[26.,20.1])

    def test_flow_requires_a_shared_physical_hypothesis(self):
        pts = {0:[dict(frame=0,source="winA",u=0.,v=0.)],1:[],
               2:[dict(frame=2,source="winA",u=20.,v=0.)]}
        paths = np.array([[[0.,0.],[10.,0.],[50.,0.]],[[40.,0.],[30.,0.],[20.,0.]]])
        def fill():
            bridge_departure([],{},dict(t_true=np.arange(3)/30.),pts,paths,{0:5.,1:5.,2:5.},{})
        hit = dict(source="incoming_motion",frame=1,u=10.,v=0.,conf=.05,flow_verified=True)
        with patch("drs_core.flight_recovery.bridge_pixels",return_value=[hit]) as bridge:
            fill()
            bridge.assert_not_called()
            paths[0,2,0] = 20.
            fill()
            self.assertEqual(pts[1][0]["source"],"recovery_bracketed_motion")

    def test_no_decision_only_replaces_unverified_display(self):
        for basis in ("estimated","unverified","reviewed","conditional"):
            cards = dict(decision=UMPIRE,wickets=UMPIRE)
            review = ReplayReview(0,None,None,None,cards,basis)
            expected = "NO DECISION" if basis in ("estimated","unverified","conditional") else UMPIRE
            self.assertEqual(review.display_cards["decision"],expected)
            self.assertEqual(review.display_cards["wickets"],UMPIRE)
            self.assertEqual(review.cards["decision"],UMPIRE)
