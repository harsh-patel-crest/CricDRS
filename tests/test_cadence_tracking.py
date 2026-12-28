"""Timing, adaptive association and joint selection without model downloads."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from drs_core.cadence import infer_pattern
from drs_core.metrology import TrackingUnavailable
from drs_core.physics_drs import compute_true_frame_timing, RK4DragPhysicsDRS
from drs_core.recovery import select_joint
from drs_core.temporal_tracking import adaptive_track
from drs_core.elevated import fit_elevated
from test_elevated import generated_delivery


class TimingTests(unittest.TestCase):
    def test_independent_moving_regions_from_pixels(self):
        texture = np.random.default_rng(13).integers(0, 256, (30,30,3), dtype=np.uint8)
        for steps in ([2,1,2]*7,[2]*21):
            frames = []
            for x in np.r_[0,np.cumsum(steps)]:
                image = np.zeros((160,200,3),np.uint8)
                image[20:50,10+x:40+x] = texture
                image[100:130,155-x:185-x] = texture
                frames.append(image)
            info = compute_true_frame_timing(frames,30.)
            if len(set(steps)) == 1:
                self.assertIsNone(info["cadence"])
            else:
                self.assertEqual(info["cadence"]["intervals_ms"],[40.,20.,40.])

    def test_phase_and_average_rate(self):
        frames = [np.full((96, 96, 3), 4*i, np.uint8) for i in range(31)]
        for pattern in ([1,2], [1,2,2], [2,1,2], [2,2,1], [1,2,1]):
            steps = np.resize(pattern, 30)[:, None]*np.array([1., 1.7, 2., .1])
            with patch("drs_core.cadence.motion_steps", return_value=steps):
                timing = compute_true_frame_timing(frames, 30.)
                self.assertEqual(timing["cadence"]["pattern"], pattern)
                np.testing.assert_allclose(np.diff(timing["t_true"]),
                                           steps[:,0]/np.mean(pattern)/30.)
                self.assertAlmostEqual(timing["t_true"][-1], 1.)

    def test_weak_evidence_is_uniform(self):
        for steps in (np.ones((30,4)), np.zeros((30,4)), np.tile([[2.],[1.],[2.]], (10,1)),
                      np.tile([[2.,2.],[1.,1.],[2.,2.]], (4,1)),
                      np.tile([[2.,2.],[1.8,1.8],[2.,2.]], (10,1))):
            self.assertIsNone(infer_pattern(steps))

    def test_capture_override_and_repeats_preserve_exact_duplicate_times(self):
        frames = [np.full((96,96,3), 5*i, np.uint8) for i in range(24)]
        with patch("drs_core.cadence.motion_steps", side_effect=AssertionError):
            timing = compute_true_frame_timing(frames, 30., 120.)
            np.testing.assert_allclose(timing["t_true"], np.arange(24)/120.)
            frames[13] = frames[12]
            timing = compute_true_frame_timing(frames, 30.)
            self.assertEqual(timing["t_true"][13],timing["t_true"][12])
            self.assertIsNone(timing["cadence"])


class AssociationTests(unittest.TestCase):
    def test_distractor_and_gap(self):
        times = np.array([0., .04, .06, .10, .14, .16, .20, .24])
        rows = []
        for i in (1,2,3,5,6,7):
            xy = np.array([200.+40*times[i], 520.-600*times[i]])
            point = dict(frame=i,u=xy[0]+80*times[i],v=xy[1],source="winA",conf=.65,sigma=1.)
            options = [point]
            if i == 5:
                options.insert(0, dict(point, u=xy[0], conf=.95))
            rows.append((i, xy, 10., 14.+i*.5, options))
        run, change = adaptive_track(rows,times,0.,16.)
        self.assertEqual([p["frame"] for p in run], [1,2,3,5,6,7])
        self.assertAlmostEqual(run[3]["u"], 200.+120*.16)
        self.assertIsNone(change)
        run, _ = adaptive_track(rows[:2]+rows[-2:],times,0.,16.)
        self.assertEqual([p["frame"] for p in run], [1,2])

    def test_joint_selection_uses_supported_departure(self):
        def result(n):
            return dict(t_bounce_abs=.5,r_bounce=[0.,14.,.036],impact_frame=21,rmse_px=1.,
                        inliers=[dict(t_true=i/30,frame=i,source="winA",err_px=.5)
                                 for i in range(10,16+n)])
        solver = Mock()
        solver.fit_joint_drs.side_effect = [result(3),TrackingUnavailable("bad turn"),result(6)]
        pre = dict(f0=10,observed_turn=.5,alternatives=[dict(f0=10,observed_turn=t)
                                                       for t in (.46,.51)])
        report = {}
        selected = select_joint(pre,{}, {}, {}, solver,None,report)
        self.assertEqual(len(selected["inliers"]),12)
        self.assertTrue(report["bounce_trials"][2]["selected"])
        self.assertEqual(report["bounce_trials"][1]["rejected"],"bad turn")

    def test_joint_fit_recovers_known_bounce_with_clutter(self):
        cal,clock,points,tb,rb = generated_delivery(60,pan=.00012)
        solver = RK4DragPhysicsDRS()
        seed = fit_elevated(points,cal,clock,solver)
        i = int(tb*60)+4
        del points[i]
        p = points[i+1][0]
        points[i+1].insert(0,dict(p,u=p["u"]+16.,conf=.99))
        fit = select_joint(seed,points,cal,clock,solver,None,{})
        self.assertLess(abs(fit["t_bounce_abs"]-tb),.005)
        self.assertLess(np.linalg.norm(fit["r_bounce"]-rb),.25)
        self.assertEqual(fit["impact_frame"],max(points))
        self.assertNotIn(i,[d["frame"] for d in fit["inliers"]])
        self.assertLess(fit["max_err_px"],2.)
