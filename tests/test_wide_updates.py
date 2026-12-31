"""Isolated rule, detector and scoring checks for the Wide review."""
from copy import deepcopy
from dataclasses import replace
import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.batter_reference import Batter, observe_batter, release_frame
from drs_core.delivery_evidence import Passage, DeliveryEvidence, Wicket
from drs_core.physics_drs import integrate_rk4_drag, project_per_frame
from drs_core.reviews import ReviewFacts, additional_reviews
from drs_core.wide import WideOptions, wide
from drs_core.wide_match import parse_match
from drs_core.wide_observations import separation, contact_cue, wicket_passage, detections
from drs_core.wide_toss import airborne_crossing
from test_delivery_reviews import delivery
from test_elevated import camera
from test_wide_image import options
import test_wide_replay


class WideRules(TestCase):
    facts = ReviewFacts("legal","none","RHB","beyond")

    def review(self, x=-1.24, z=.5, person=Batter(), facts=None, **kw):
        p = Passage(40, .67, (x,18.8976,z), .025,(39,40),.045)
        r = wide(DeliveryEvidence(passage=p), facts or self.facts, .89, person, WideOptions(**kw))
        json.dumps(r,allow_nan=False)
        return r

    def test_guard_relative_and_mirror(self):
        for sign,hand in [(1,"RHB"),(-1,"LHB")]:
            person = Batter(20,"reviewed",(-.1,.1),(-.1,.1),guard_m=.30*sign)
            r = self.review(-1.10*sign,person=person,facts=replace(self.facts,hand=hand))
            self.assertAlmostEqual(r["effective_guide_m"],1.19)
            self.assertAlmostEqual(r["fixed_gap_m"],.174)
            self.assertAlmostEqual(r["adjusted_gap_m"],-.126)
            self.assertEqual(r["guide_history"][0][0],20)
            self.assertIsNone(r["decision"])
            r = self.review(-1.10*sign,person=person,facts=replace(self.facts,hand=hand),
                            wide_guard_m=0.)
            self.assertEqual(r["effective_guide_m"],.89)

    def test_position_history_restricts_mcc_to_in_play(self):
        person = Batter(10,"reviewed",(-.1,.1),(-.1,.1),((1,-.6,-.4),(8,-.3,-.1)))
        self.assertEqual(self.review(person=person)["effective_guide_m"],.89)
        self.assertAlmostEqual(self.review(person=person,wide_profile="mcc",
                                           wide_start_frame=5)["effective_guide_m"],1.09)

    def test_no_exclusion_on_estimated_hand_or_unknown_head(self):
        self.assertIsNone(self.review(.22,person=Batter(hand_estimate="RHB",height_m=1.8),
                                      facts=ReviewFacts())["decision"])
        within = replace(self.facts,wide_reach="within")
        self.assertIsNone(self.review(0,2.2,facts=within)["decision"])
        r = self.review(0,2.2,facts=within,batter_height_m=1.8,wide_passed=True,short_balls_before=0)
        self.assertEqual(r["decision"],"WIDE")

    def test_short_lateral_and_unknown_history(self):
        kwargs = dict(z=1.68, shoulder_height_m=1.43,batter_height_m=1.8)
        self.assertIsNone(self.review(**kwargs)["decision"])
        self.assertEqual(self.review(**kwargs,short_balls_before=0)["decision"],"WIDE")
        self.assertEqual(self.review(**kwargs,short_balls_before=1)["decision"],"NOT WIDE")

    def test_match_ledger_and_free_hit(self):
        raw = dict(bowler="A",history=[dict(bowler="A",kind="no-ball",runs=1,debit=1,short=False)],
                   outcome=dict(completed=1,boundary=4,penalty=5,short=False))
        result = self.review(wide_match=json.dumps(raw))
        after = result["match"]["after"]
        self.assertEqual((after["runs"],after["wides"],after["legal_balls"]),(11,5,0))
        self.assertEqual(after["bowlers"],{"A":6})
        self.assertTrue(after["free_hit"])
        again = dict(before=after,bowler="A",outcome=dict(dismissal="run-out",completed=1,short=False))
        updated = self.review(wide_match=json.dumps(again))["match"]["after"]
        self.assertEqual((updated["runs"],updated["wickets"],updated["wides"]),(13,1,7))
        self.assertEqual(after["runs"],11)
        again["outcome"] = dict(dismissal="stumped")
        with self.assertRaises(ValueError):
            parse_match(json.dumps(again),"t20i",None)

    def test_short_history_rollover_and_overthrow(self):
        raw = dict(before=dict(legal_balls=5,short_balls=1),bowler="P",
                   outcome=dict(boundary=4,completed=2,overthrow=True))
        kwargs = dict(z=2.15,batter_height_m=1.8)
        blocked = self.review(**kwargs,wide_match=json.dumps(raw))
        self.assertFalse(blocked["match"]["applied"])
        raw["history"] = [dict(kind="legal",bowler="Q",runs=0,debit=0,short=False)]
        r = self.review(**kwargs,wide_match=json.dumps(raw))
        self.assertEqual(r["height"]["before"],0)
        after = r["match"]["after"]
        self.assertEqual((after["short_balls"],after["legal_balls"],after["runs"]),(1,6,7))

    def test_candidate_and_unconfirmed_outcome_never_post(self):
        for facts,outcome in [(ReviewFacts(),{}),(self.facts,None)]:
            m = dict(bowler="A",outcome=outcome)
            r = self.review(facts=facts,wide_match=json.dumps(m))
            self.assertFalse(r["match"]["applied"])
            self.assertNotIn("after",r["match"])

    def test_winning_penalty_precedes_stumping(self):
        raw = dict(before=dict(target=100,runs=99,short_balls=0),bowler="P",
                   outcome=dict(dismissal="stumped",short=False))
        result = self.review(wide_match=json.dumps(raw))
        self.assertTrue(result["match"]["innings_closed"])
        self.assertEqual(result["match"]["after"]["wickets"],0)
        self.assertEqual(result["match"]["after"]["runs"],100)

    def test_reviewed_short_flag_enforces_quota_and_rejects_conflicts(self):
        raw = dict(before=dict(short_balls=1),bowler="P",outcome=dict(short=True))
        self.assertEqual(self.review(z=1.5,wide_match=json.dumps(raw))["decision"],"NOT WIDE")
        raw["outcome"]["short"] = False
        conflict = self.review(z=2.2,batter_height_m=1.8,wide_match=json.dumps(raw))
        self.assertIsNone(conflict["decision"])
        self.assertFalse(conflict["match"]["applied"])

    @skipUnless(importlib.util.find_spec("fastapi"), "HTTP dependencies are optional")
    def test_invalid_scores_and_api_wicket(self):
        from api import ReviewOptions
        from fastapi import HTTPException
        for bad in (dict(boundary=6),dict(completed=-1),dict(dismissal="caught"),dict(short=1)):
            with self.assertRaises(HTTPException):
                ReviewOptions(review="wide",wide_match=json.dumps(dict(bowler="A",outcome=bad))).pipeline_args(
                    Path("downloads"),"cpu")
        args = ReviewOptions(review="wide",wicket_event="delivered-ball").pipeline_args(Path("downloads"),"cpu")
        self.assertEqual(additional_reviews(args)["reviews"]["wide"]["decision"],"NOT WIDE")
        raw = json.dumps(dict(bowler="R",outcome=dict(completed=2,short=False)))
        args = ReviewOptions(review="wide",wide_guard_m=.3,wide_match=raw).pipeline_args(Path("downloads"),"cpu")
        self.assertEqual(args.wide_match,raw)
        self.assertEqual(args.wide_guard_m,.3)
        with self.assertRaises(HTTPException):
            ReviewOptions(review="lbw",wide_match=raw).pipeline_args(Path("downloads"),"cpu")

    def test_adjusted_replay_measurement(self):
        fixture = test_wide_replay.WideReplayTests()
        fixture.setUp()
        extra = fixture.evidence(x=-1.10,release_legs_m=(-.40,-.20),crossing_legs_m=(-.20,.0))
        shot = fixture.shot(extra)
        self.assertAlmostEqual(shot.fixed_gap,.174)
        self.assertAlmostEqual(shot.clearance,-.126)
        self.assertAlmostEqual(shot.line,-1.19)
        for sec in (1.6,5.2,10.3):
            self.assertEqual(shot.draw(sec).shape,(640,360,3))


class WideObservations(TestCase):
    def setUp(self):
        self.cal = camera(60)
        self.cal["quality"] = dict(grade="measured",max_wicket_sigma_px=.5,max_focal_relative_sigma=.01)
        self.t = np.arange(60)/60
        self.timing = dict(t_true=self.t,is_dup=np.zeros(60,bool),effective_fps=60.)

    def test_bowler_wrist_separation_and_review_priority(self):
        cal = self.cal
        foot = project_per_frame(np.array([[0.,1.,.1]]),[0],cal)[0]
        def predict(i,**kwargs):
            kp = np.zeros((17,3))
            kp[[5,6],:] = [foot[0],foot[1]-200,.95]
            kp[15,:] = [*foot,.9]
            kp[9,:] = [foot[0],foot[1]-280+20*i,.95]
            data = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda:[kp]))
            return [SimpleNamespace(keypoints=SimpleNamespace(data=data))]
        pose = SimpleNamespace(predict=predict)
        rows = {i:[(foot[0]+10*i,foot[1]-280-15*i)] for i in range(3)}
        args = (list(range(60)),cal,self.timing,pose)
        bracket = separation(dict(f0=1),rows,*args)
        self.assertEqual(bracket,(0,1))
        source = dict(separation=bracket)
        self.assertEqual(release_frame(source,self.timing,None),(0,"wrist_ball_separation"))
        self.assertEqual(release_frame(source,self.timing,2),(2,"reviewed"))
        cal["motion_breaks"] = [1]
        self.assertIsNone(separation(dict(f0=1),rows,*args))

    def test_pose_guard_and_outlier(self):
        point = Passage(53,.89,(-1.1,18.8976,.6),.03,(52,53),.05)
        def sample(model,img,c,i):
            x = -.9 if i==29 else .35 if i<24 else .15
            return (x-.1,x+.1),None,"RHB"
        with patch("drs_core.batter_reference.detect_pose",side_effect=sample):
            b = observe_batter(dict(f0=31),point,[None]*60,self.cal,self.timing,object(),30)
        self.assertAlmostEqual(b.guard_m,.35)
        self.assertAlmostEqual(sum(b.release)/2,.15)
        self.assertNotIn(29,[s[0] for s in b.samples])

    def test_contact_glove_and_miss(self):
        kp = np.zeros((17,3))
        kp[[5,6]] = [60,30,1]
        kp[[15,16]] = [60,160,1]
        kp[9] = [100,80,1]
        frame = np.zeros((200,200,3),np.uint8)
        self.assertIn("glove",contact_cue(frame,kp,[101.,79.]))
        self.assertFalse(contact_cue(frame,kp,[170.,79.]))

    def test_passage_requires_real_detections_past_wicket(self):
        t0 = .2
        track = dict(r_bounce=[-1.,14.,.036],v1=[-3.,23.,5.],t_bounce_abs=t0)
        xyz = integrate_rk4_drag(np.array(track["r_bounce"]),np.array(track["v1"]),self.t)[0]
        arrival = float(np.interp(self.cal["pitch_length_m"],xyz[:,1],self.t))+t0
        ids = np.arange(24,35)
        pixels = project_per_frame(xyz[ids-12],ids,self.cal)
        p = Passage(25,.42,(-1.6,18.8976,.85),.04,(25,26),.05)
        w = Wicket((-1.8,20.1168,1.),arrival,False,None,None,(),())
        ev = DeliveryEvidence(passage=p,wicket=w)
        rows = {int(i):[tuple(xy)] for i,xy in zip(ids,pixels)}
        self.assertIsNotNone(wicket_passage(track,ev,rows,self.cal,self.timing))
        early = {i:v for i,v in rows.items() if self.t[i] <= arrival}
        self.assertIsNone(wicket_passage(track,ev,early,self.cal,self.timing))
        fake = dict(points=[dict(frame=i,u=0,v=0,source="prediction") for i in ids])
        self.assertFalse(detections(fake,None,self.cal,self.timing))

    def test_wicket_observation_only_satisfies_passage_for_height(self):
        p = Passage(12,.2,(0,18.8976,2.12),.03,(11,12),.05)
        ev = DeliveryEvidence(passage=p)
        facts = ReviewFacts("legal","none")
        opts = WideOptions(batter_height_m=1.80,short_balls_before=0)
        self.assertIsNone(wide(ev,facts,.89,options=opts)["decision"])
        self.assertEqual(wide(ev,facts,.89,options=opts,observed_passage=True)["decision"],"WIDE")
        for changed in (replace(facts,delivery="unknown"),replace(facts,first_contact="unknown")):
            self.assertIsNone(wide(ev,changed,.89,options=opts,observed_passage=True)["decision"])
        lateral = replace(ev,passage=replace(p,xyz_m=(-1.4,18.8976,.5)))
        self.assertIsNone(wide(lateral,replace(facts,hand="RHB"),.89,options=opts,
                               observed_passage=True)["decision"])

    def test_full_toss_provisional_only_and_no_bowled_leak(self):
        for vz,waist in [(-.2,"inside"),(1.6,"outside")]:
            pos = integrate_rk4_drag(np.array([-.25,2.,2.1]),np.array([-2.,32.,vz]),self.t)[0]
            xy = project_per_frame(pos,np.arange(60),self.cal)
            rows = {i:[dict(frame=i,u=u,v=v,source="winA",conf=.9)]
                    for i,(u,v) in enumerate(xy) if pos[i,1]<20.4}
            before = deepcopy(rows)
            result = additional_reviews(options("--review","auto","--delivery","legal",
                "--first-contact","none","--batter-hand","RHB","--wide-reach","beyond",
                "--waist-height-m","1.0"),None,self.cal,self.timing,frames=[None]*60,candidates=rows)
            report = result["reviews"]["wide"]
            self.assertTrue(report["full_toss"])
            self.assertEqual(report["height"]["waist"],waist)
            self.assertIsNone(report["decision"])
            self.assertNotIn("scoring",report)
            self.assertIsNone(result["delivery_evidence"]["passage"])
            self.assertEqual(result["reviews"]["bowled"]["status"],"unavailable")
            self.assertEqual(rows,before)
            self.cal["motion_breaks"] = [20]
            self.assertIsNone(airborne_crossing(detections({},rows,self.cal,self.timing),self.cal,self.timing))
            self.cal["motion_breaks"] = []

    def test_shared_track_and_bowled_are_unchanged_by_wide(self):
        track = delivery(-1.24)
        before = deepcopy(track)
        timing = dict(self.timing,t_true=np.arange(60)/30,effective_fps=30.)
        normal = additional_reviews(options("--review","bowled"),track,self.cal,timing)
        both = additional_reviews(options("--review","auto","--wide-guard-m",".3",
            "--wide-match",json.dumps(dict(bowler="A",outcome={}))),track,self.cal,timing)
        self.assertEqual(normal["delivery_evidence"],both["delivery_evidence"])
        self.assertEqual(normal["reviews"]["bowled"],both["reviews"]["bowled"])
        self.assertEqual(track,before)
        self.assertEqual(additional_reviews(options("--review","lbw"),track),{})

    def test_contact_screen_and_failed_pose_cannot_affect_bowled(self):
        track = delivery(-1.24)
        timing = dict(self.timing,t_true=np.arange(60)/30,effective_fps=30.)
        args = options("--review","auto","--first-contact","none","--delivery","legal",
                       "--batter-hand","RHB","--wide-reach","beyond")
        base = additional_reviews(args,track,self.cal,timing)
        self.assertEqual(base["reviews"]["wide"]["decision"],"WIDE")
        for outcome in (Batter(contact_cues=((9,["glove"]),)), RuntimeError("pose unavailable")):
            with patch("drs_core.reviews.observe_batter",side_effect=[outcome]):
                result = additional_reviews(args,track,self.cal,timing,frames=[None]*60,pose=object())
            self.assertIsNone(result["reviews"]["wide"]["decision"])
            self.assertEqual(base["reviews"]["bowled"],result["reviews"]["bowled"])
            self.assertEqual(base["delivery_evidence"],result["delivery_evidence"])
