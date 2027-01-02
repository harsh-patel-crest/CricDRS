"""Contact timing and broadcast regressions. No footage or model files required."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from drs_core.contact import assess_contact, position
from drs_core.elevated import fit_elevated
from drs_core.lbw import review_delivery
from drs_core.physics_drs import RK4DragPhysicsDRS, compute_true_frame_timing, project_per_frame
from drs_core.portrait import PortraitReplay
from drs_core.replay_review import replay_review, UMPIRE
from test_elevated import generated_delivery


class AutomaticReviewTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal, cls.timing, cls.first, _, _ = generated_delivery(30)
        cls.cal["quality"] = dict(grade="measured",max_wicket_sigma_px=.4,max_focal_relative_sigma=.01)
        cls.frames = [np.zeros((1280,720,3),np.uint8)]*30
        cls.end = max(cls.first)
        cls.solver = RK4DragPhysicsDRS()
        pre = fit_elevated(cls.first,cls.cal,cls.timing,cls.solver)
        cls.full = cls.solver.fit_joint_drs(pre,cls.first,cls.cal,cls.timing)
        cls.turn = cls.timing["t_true"][cls.end]+.022
        cls.xyz = position(cls.full,[cls.turn],cls.solver)[0]
        cls.departure = {}
        for i in range(cls.end+1,cls.end+5):
            u,v = project_per_frame([cls.xyz],[i],cls.cal)[0]
            dt = cls.timing["t_true"][i]-cls.turn
            cls.departure[i] = [dict(u=u-900*dt,v=v-120*dt,frame=i,source="winA",conf=.8)]

    def short(self):
        end = self.end
        return dict(decision_basis="estimated_only",last_observation_frame=end,
                    r_bounce=self.full["r_bounce"],v1=self.full["v1"],
                    t_bounce_abs=self.full["t_bounce_abs"],
                    curves_3d=dict(pre_bounce=self.full["curves_3d"]["pre_bounce"],
                                   post_bounce=self.full["curves_3d"]["post_to_impact"]),
                    projection_review=dict(path=self.full["curves_3d"]["projected_to_stumps"],
                                           wicket_targets_m=[[.1476,20.1168,.58],[.1774,20.1168,.65]]),
                    contact=dict(status="ambiguous",nearest_frame=end+1,anchor_frame=end,
                                 window=[dict(frame=end+1,pad_near=True,bat_near=True)],
                                 deflection=dict(time_s=self.turn,position_m=self.xyz.tolist(),
                                                 frames=list(self.departure))))

    def test_freeze_and_split_are_independent_of_measured_endpoint(self):
        review = self.short()
        before = deepcopy(review)
        replay = PortraitReplay(self.frames,self.cal,dict(nominal_fps=30),review,360)
        self.assertEqual(replay.impact,self.end+1)
        self.assertEqual(len(replay.sprites),4)
        self.assertEqual(replay.review.cards["decision"],UMPIRE)
        self.assertEqual(replay.review.cards["wickets"],UMPIRE)
        np.testing.assert_allclose(replay.review.post[-1],self.xyz)
        np.testing.assert_allclose(replay.review.future[0],self.xyz)
        np.testing.assert_allclose(replay.review.future[-1],review["projection_review"]["path"][-1])
        self.assertEqual(review,before)
        self.assertEqual(replay.draw(4.7).shape,(640,360,3))
        # A repeated target must not add a visible spread circle.
        other = deepcopy(review)
        other["projection_review"]["wicket_targets_m"].append([.32,20.1168,.65])
        other["contact"]["window"][0]["projected_pixel"] = [100.,200.]
        second = PortraitReplay(self.frames,self.cal,dict(nominal_fps=30),other,360)
        for sec in (2.8,4.7,11.9):
            np.testing.assert_array_equal(replay.draw(sec),second.draw(sec))

    def test_no_contact_from_missing_pose_or_cut(self):
        for change in ("cut","pose","insufficient","invalid","pure_motion"):
            review,cal = self.short(),deepcopy(self.cal)
            if change=="cut":
                cal["motion_breaks"] = [self.end+1]
            elif change=="pose":
                cal["valid_pose"][self.end+1] = False
            elif change=="insufficient":
                review["contact"]["deflection"]["frames"] = [self.end+1]*3
            elif change=="invalid":
                review["contact"]["deflection"]["position_m"][0] += .1
            else:
                review["contact"]["status"] = "deflection"
            result = replay_review(review,cal)
            self.assertEqual(result.frame,self.end)
            self.assertIsNone(result.marker)
            self.assertEqual(result.cards["impact"],"UNKNOWN")

    def test_local_search_keeps_departure_out_of_incoming_track(self):
        before = deepcopy(self.full)
        def hits(frames,cal,timing,perception,index,*args):
            return self.departure.get(index,[])
        with patch("drs_core.flight_recovery._search",side_effect=hits):
            contact = assess_contact(self.full,self.first,self.frames,self.cal,self.timing,
                                     self.solver,perception=object())
        self.assertEqual(contact["nearest_frame"],self.end+1)
        self.assertAlmostEqual(contact["deflection"]["time_s"],self.turn,delta=.002)
        self.assertEqual(contact["deflection"]["crop_search_frames"],list(self.departure))
        self.assertEqual(self.full,before)

    def test_unconfirmed_contact_and_manual_review(self):
        self.assertEqual(self.full["impact_source"],"last_observation")
        self.assertEqual(self.full["impact_frame"],self.end)
        flight = deepcopy(self.full)
        result = review_delivery(flight,None,self.frames,self.departure,self.cal,self.timing,
                                 self.solver,None,dict(first_contact="unknown",delivery="unknown"))
        self.assertIsNone(result["decision"])
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],UMPIRE)
        flight["contact"] = self.short()["contact"]
        flight["impact_source"] = "reviewed_frame"
        self.assertEqual(replay_review(flight,self.cal).frame,self.end)

    def test_reviewed_no_ball_does_not_confirm_an_impact(self):
        flight = deepcopy(self.full)
        flight["lbw"] = dict(status="excluded", decision="NOT OUT", inputs=dict(delivery="no-ball"))
        flight["verdict"]["decision"] = "NOT OUT"
        view = replay_review(flight, self.cal)
        self.assertEqual(view.display_cards["decision"], "NOT OUT")
        self.assertEqual(view.display_cards["impact"], "UNKNOWN")
        self.assertIsNone(view.marker)

    def test_automatic_call_requires_independent_object_evidence(self):
        flight = deepcopy(self.full)
        flight["contact"] = self.short()["contact"]
        flight["contact"]["status"] = "pad_candidate"
        row = flight["contact"]["window"][0]
        flight["r_stumps"] = [0.,20.1168,.5]
        flight["uncertainty"].update(stumps_sigma_x_m=.025,stumps_sigma_z_m=.03,
                                     pitch_sigma_x_m=.001,impact_sigma_x_m=.001,half_frame_x_m=.001)
        # The synthetic ball pitches 12.65 cm to the right-hander's off side.
        self.assertEqual(flight["verdict"]["pitching"],"OUTSIDE OFF")
        flight["lbw"] = dict(inputs=dict(hand="RHB"))
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],UMPIRE)
        del row["bat_near"]
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],UMPIRE)
        row["bat_near"] = False
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],"OUT")
        for order in ("ambiguous","unresolved","bat_candidate"):
            flight["contact"]["interception"] = dict(order=order,status="supported")
            self.assertEqual(replay_review(flight,self.cal).cards["decision"],UMPIRE)
        del flight["contact"]["interception"]
        flight["contact"]["stance"] = dict(unconstrained_wicket_m=[.4,20.1168,.5])
        self.assertEqual(replay_review(flight,self.cal).cards["wickets"],UMPIRE)
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],UMPIRE)
        del flight["contact"]["stance"]
        flight["r_stumps"][0] = .13
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],UMPIRE)
        flight["r_stumps"][0] = .4
        self.assertEqual(replay_review(flight,self.cal).cards["decision"],"NOT OUT")
        self.assertEqual(flight["verdict"]["decision"],"NO CALL")

    def test_localization_probes_can_withhold_a_clear_nominal_miss(self):
        flight = self.short()
        flight["projection_review"]["wicket_targets_m"] = [[.18,20.1168,.6],[.19,20.1168,.6]]
        flight["projection_review"]["path"] = list(flight["projection_review"]["path"])
        flight["projection_review"]["path"][-1] = [.18,20.1168,.6]
        self.assertEqual(replay_review(flight,self.cal).cards["wickets"],"MISSING")
        flight["sensitivity"] = dict(pixel_test_targets_m=[[.14,20.1168,.6]])
        self.assertEqual(replay_review(flight,self.cal).cards["wickets"],UMPIRE)
        flight["sensitivity"] = dict(pixel_test_incomplete=True)
        self.assertEqual(replay_review(flight,self.cal).cards["wickets"],UMPIRE)

    def test_estimate_without_continuation_never_draws_a_gold_arc(self):
        flight = self.short()
        del flight["projection_review"]
        result = replay_review(flight,self.cal)
        self.assertEqual(result.cards["wickets"],"UNKNOWN")
        self.assertEqual(result.cards["decision"],UMPIRE)
        self.assertFalse(len(result.future))
        np.testing.assert_allclose(result.post[-1],self.xyz)

    def test_high_rate_override_and_repeated_frame(self):
        frames = [np.full((16,16,3),v,np.uint8) for v in (0,10,10,20)]
        timing = compute_true_frame_timing(frames,30,120)
        self.assertEqual(timing["nominal_fps"],30)
        self.assertEqual(timing["effective_fps"],80)
        np.testing.assert_allclose(timing["t_true"],[0,.0125,.0125,.025])
        for bad in (-1,0,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                compute_true_frame_timing(frames,30,bad)
