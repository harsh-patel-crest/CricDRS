"""Deterministic tests without model downloads or personal footage."""
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from drs_core.ball_recovery import (fixed_to_background, merge_hits, motion_blobs, search_rect, source_box,
                                    temporal_difference)
from drs_core.bundle import check_bundle
from drs_core.camera_recovery import bridge, calibrate
from drs_core.metrology import TrackingUnavailable, icc_stump_world_points
from drs_core.physics_drs import RK4DragPhysicsDRS
from drs_core.recovery import retry_joint, image_estimate
from drs_core.temporal_tracking import bracketed, direction_ok, rank_tracks


def identity():
    return np.eye(2, 3, dtype=float)


class PixelTests(TestCase):
    def test_coordinate_mapping_and_clipping(self):
        r = search_rect(np.array([[12.,13.],[123.,100.]]), 5, (99,118,3))
        self.assertEqual(r,(0,0,118,99))
        for s in (1,2,3,4):
            box = np.array([11.,12.,5.,7.])*s
            self.assertEqual(source_box(box, (13,20,70,90),s), (24,32,5,7))

    def test_multiscale_is_one_measurement(self):
        votes = [dict(u=34+.1*s,v=40,source="recovery_yolo",scale=s,conf=.7/s) for s in range(1,5)]
        result = merge_hits(votes,8)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["other_scales"], [2,3,4])

    def test_aligned_difference_and_color_streaks(self):
        cal = dict(frame_motion=[None,identity(),identity()])
        timing = dict(t_true=np.arange(3)/30, is_dup=np.zeros(3,bool))
        frames = np.zeros((3,80,80,3),np.uint8)
        frames[:,10:16,10:16] = 255
        region = (0,0,80,80)
        for color in ((205,215,211),(28,20,132)):
            cv2.ellipse(frames[1],(43,42),(12,3),30,0,360,color,-1)
            diff = temporal_difference(frames,cal,timing,1,region)
            hits = motion_blobs(frames[1],diff,region,9.,1)
            self.assertEqual(len(hits),1)
            self.assertTrue(direction_ok(hits[0]["axis"], [-12,-7]))
            self.assertFalse(direction_ok(hits[0]["axis"], [-7,12]))
        cal["frame_motion"][2] = None
        self.assertIsNone(temporal_difference(frames,cal,timing,1,region))


class TemporalTests(TestCase):
    def test_ambiguous_motion_needs_two_nearby_confirmations(self):
        anchors = [dict(frame=i, u=5*i, v=6*i, source="recovery_yolo") for i in [1,4]]
        point = dict(frame=3,u=15.,v=18.,source="recovery_bracketed_motion")
        times = np.arange(5)/30
        self.assertTrue(bracketed(point,anchors,times,8))
        self.assertFalse(bracketed(point,anchors[:1],times,8))
        self.assertFalse(bracketed(point,anchors,times*2,8))
        point["u"] += 8
        self.assertFalse(bracketed(point,anchors,times,8))

    def test_camera_pan_is_not_ball_motion(self):
        pan = identity()
        pan[0,2] = 6.
        pts = [dict(frame=i,u=i*6.,v=2.) for i in range(3)]
        self.assertTrue(fixed_to_background(pts, [None,pan,pan]))
        pts[-1]["v"] += 10
        self.assertFalse(fixed_to_background(pts, [None,pan,pan]))

    def tracks(self, ids, source="recovery_yolo", dx=6, duplicate=False):
        t = np.arange(14)/30
        if duplicate:
            t[3] = t[2]
        path = np.array([[dx*i, 10.] for i in range(len(t))])
        pts = {i:[dict(frame=i, u=dx*i+.1, v=10., conf=.5, sigma=1., source=source)] for i in ids}
        return list(rank_tracks(pts,[np.ones(3)],[path],dict.fromkeys(ids,8.),dict(t_true=t),0.))

    def test_preserves_unsmoothed_observations(self):
        self.assertEqual([p["u"] for p in self.tracks([1,2,4])[0][1]], [6.1,12.1,24.1])

    def test_reject_duplicates_gaps_stationary_and_motion_only(self):
        self.assertFalse(self.tracks([1,2,3],duplicate=True))
        self.assertFalse(self.tracks([1,2,6,7,8]))
        self.assertFalse(self.tracks([1,2,3],dx=0))
        self.assertFalse(self.tracks([1,2,3],source="recovery_motion"))

    def test_bridge_requires_consensus(self):
        cal = dict(K=np.diag([640.,640.,1.]),dist=np.zeros(4),W=640,H=480,
                   rvecs=np.zeros((3,3)),tvecs=np.array([[0.,0.,10.]]*3),
                   valid_pose=np.array([True,False,True]),frame_motion=[None,identity(),None])
        world = icc_stump_world_points()
        self.assertFalse(bridge(cal,world,0,2,30))
        cal["frame_motion"][2] = identity()
        cal["frame_motion"][2][0,2] = 15.
        self.assertFalse(bridge(cal,world,0,2,30))
        cal["frame_motion"][2] = identity()
        self.assertFalse(bridge(cal,world,0,2,10))
        self.assertFalse(cal["valid_pose"][1])
        self.assertEqual(bridge(cal,world,0,2,30), [1])
        self.assertTrue(cal["valid_pose"].all())


class FallbackTests(TestCase):
    def test_calibrate_only_retries_failures(self):
        met = Mock()
        met.calibrate_video.side_effect = [TrackingUnavailable("missing"), "dense"]
        self.assertEqual(calibrate(met,[1]*10,30,None,"auto",{}),"dense")
        self.assertEqual(met.calibrate_video.call_args.kwargs["keyframe_step"],2)
        for mode in ("auto","aggressive","off"):
            met = Mock()
            calibrate(met,[1]*10,30,None,mode,{})
            self.assertEqual(met.calibrate_video.call_count,1)

    @patch("drs_core.recovery.collect_recovery")
    def test_off_and_successful_baseline_do_not_search(self,collect):
        solver, repair = Mock(), Mock()
        solver.fit_joint_drs.return_value = {"valid":True}
        args = ([], {}, {}, {}, {}, None, solver, None)
        self.assertTrue(retry_joint(*args,"auto",{},repair)["valid"])
        solver.fit_joint_drs.side_effect = TrackingUnavailable("failed")
        with self.assertRaises(TrackingUnavailable):
            retry_joint(*args,"off",{},repair)
        repair.assert_not_called()
        collect.assert_not_called()

    def test_estimate_has_no_call_or_replay_privileges(self):
        pts = [dict(frame=i, u=i*10.,v=i*12.,source="winA") for i in range(6)]
        pre = dict(pre_inliers=pts,full_chain=pts, v0=np.array([0.,24.,0.]),rmse_px=2.,
                   t_bounce_abs=.17,r_bounce=np.array([0.,14.,.036]),v_at_bounce=np.array([0.,22.,-5.]))
        cal = dict(K=np.array([[300.,0.,320],[0.,300.,240],[0.,0.,1.]]),dist=np.zeros(4),W=640,H=480,
                   rvecs=np.zeros((15,3)),tvecs=np.array([[0.,-15.,10.]]*15),valid_pose=np.ones(15,bool))
        timing = dict(t_true=np.arange(15)/30, is_dup=np.zeros(15,bool),effective_fps=30)
        est = image_estimate(pre,cal,timing,RK4DragPhysicsDRS(),{})
        self.assertGreater(est["predicted_frames"],0)
        self.assertNotIn("verdict", est)
        with self.assertRaisesRegex(ValueError, "Estimated"):
            check_bundle(dict(tracking_status="estimated",drs=None),None)
        cal["valid_pose"][2] = False
        self.assertIsNone(image_estimate(pre,cal,timing,RK4DragPhysicsDRS(),{}))

