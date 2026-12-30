"""Generalization, ambiguity rejection, and per-clip reporting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

import run_auto
from drs_core.creases import (consistent_ends, detect_ends, world_corners,
                              _perspective, _rank_pairs, _winner)
from drs_core.metrology import DEFAULT_PITCH_LENGTH
from drs_core.zoom_motion import pitch_blobs, swing_window


def corners(length=DEFAULT_PITCH_LENGTH, scale=1.):
    eye = np.array([-.8,-74.,17.])
    rv = np.array([np.pi/2+np.arctan2(17.,84.),0.,0.])
    tv = -cv2.Rodrigues(rv)[0] @ eye
    K = np.array([[11500.,0,360],[0,11500.,640],[0,0,1.]])
    return {far:scale*cv2.projectPoints(world_corners(length,far),rv,tv,K,None)[0][:,0]
            for far in (True,False)}


class JointTests(TestCase):
    def test_each_rectangle_competes_for_both_ends(self):
        for length in (17.,DEFAULT_PITCH_LENGTH):
            for scale in (.5,1.,1.5):
                pts = corners(length,scale)
                found = {}
                for k in (True,False):
                    wrong = pts[not k].copy()
                    wrong[:2] = 2*wrong[2:]-wrong[:2]
                    found[k] = [(31.,wrong),(30.,pts[k])]
                result = _winner(_rank_pairs(found,(1280*scale,720*scale),length))
                for k in pts:
                    np.testing.assert_allclose(result[k],pts[k])

    def test_reject_duplicate_reversed_and_inconsistent_width(self):
        p = corners()
        a,b = p[True],p[False]
        for bad in (a,b[::-1],b+[0,-600],b*np.array([.6,1]),b+[0,240]):
            self.assertFalse(_perspective(a,bad,1280,DEFAULT_PITCH_LENGTH))
        self.assertFalse(_perspective(b,a,1280,DEFAULT_PITCH_LENGTH))

    def test_artificial_pitch_ambiguous_paint(self):
        image = np.full((1280,720,3),(72,130,165),np.uint8)
        for pts in corners().values():
            a,b,c,d = np.rint(pts).astype(int)
            for p,q in ((a,c),(b,d)):
                cv2.line(image,p,2*q-p,(240,)*3,3)
            for p,q in ((a,b),(c,d),(2*c-a,2*d-b)):
                cv2.line(image,p,q,(220,)*3,2)
        self.assertEqual(len(detect_ends(image)),2)

    def test_scaled_pixels_are_converted_back_before_camera_fit(self):
        image = np.zeros((640,360,3),np.uint8)
        truth = corners(scale=.5)
        scaled = {k:[(30.,(v+.5)*1.5-.5)] for k,v in truth.items()}
        with patch("drs_core.creases._candidates",side_effect=[{},scaled]):
            result = detect_ends(image)
        for k in truth:
            np.testing.assert_allclose(result[k],truth[k],atol=1e-6)

    def test_consensus_resolves_tie_without_filling_gaps(self):
        frames = [np.zeros((1280,720,3),np.uint8)]*5
        good = corners()
        bad = {k:v+[50,0] for k,v in good.items()}
        a,b = (25.,good),(25.,bad)
        motion = [None]+[np.eye(2,3)]*4
        observations = [({},p) for p in ([a],[a,b],[a],[b],[])]
        with patch("drs_core.creases._observations",side_effect=observations):
            result = consistent_ends(frames,range(5),DEFAULT_PITCH_LENGTH,motion,2)
        self.assertIs(result[1],good)
        self.assertFalse(result[3])
        self.assertFalse(result[4])
        with patch("drs_core.creases._observations",side_effect=observations):
            result = consistent_ends(frames,range(5),DEFAULT_PITCH_LENGTH,[None]*5,2)
        self.assertFalse(result[1])


class MotionTests(TestCase):
    def test_partial_approach_requires_distinct_motion_and_activity(self):
        motion = np.zeros(22)
        motion[11:14] = .09
        rows = [(i,.2,2.45-.13*i,70.) for i in range(8)]
        self.assertEqual(swing_window(rows,motion,30)[0],11)
        self.assertIsNone(swing_window(rows,np.zeros(22),30))
        self.assertIsNone(swing_window(rows[:4],motion,30))
        self.assertIsNone(swing_window([(i,0,2.,80.) for i in range(8)],motion,30))
        self.assertIsNone(swing_window([(0,x,y,c) for i,x,y,c in rows],motion,30))

    def test_white_and_dark_blobs(self):
        for color in (15,245):
            frame = np.full((500,320,3),125,np.uint8)
            cv2.circle(frame,(143,270),4,(color,)*3,-1)
            rows = pitch_blobs([frame],[(160,100)],[80])
            self.assertEqual(len(rows),1)
            self.assertAlmostEqual(rows[0][2],2.125,delta=.03)


class AutoTests(TestCase):
    def test_missing_models_report_and_batch_isolation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("a.mp4","a.MOV","skip.json"):
                (folder/name).touch()
            for _ in range(2):
                rc = run_auto.main([tmp,"--model-dir",tmp,"--out-dir",tmp,"--check"])
                self.assertEqual(rc,1)
            reports = list(folder.glob("review-*/results.json"))
            self.assertEqual(len(reports),2)
            rows = json.loads(reports[0].read_text())["clips"]
            self.assertEqual(len(rows),2)
            self.assertNotEqual(rows[0]["folder"],rows[1]["folder"])
            self.assertTrue(all(r["drs"]=="ERROR" for r in rows))

    def test_rejected_track_can_still_zoom(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("delivery.mp4","best.pt","calibration.tflite"):
                (folder/name).touch()
            def unavailable(cmd):
                directory = Path(cmd[cmd.index("--out-dir")+1])
                data = dict(tracking_result="UNAVAILABLE",drs=None,
                            recovery=dict(stage="incoming flight",failure="No bounce"))
                (directory/"delivery_bundle.json").write_text(json.dumps(data))
                return 2
            with patch("run_drs_poc.main",side_effect=unavailable),patch("run_zoom.run") as zoom:
                zoom.return_value.method = "approximate swing after partial approach"
                zoom.return_value.frame = 12
                zoom.return_value.partial_approach = True
                rc = run_auto.main([tmp,"--model-dir",tmp,"--out-dir",tmp,"--check"])
                self.assertEqual(rc,2)
                self.assertIsNone(zoom.call_args.args[0].bundle)
                self.assertTrue(zoom.call_args.kwargs["check"])
            result = json.loads(next(folder.glob("review-*/results.json")).read_text())["clips"][0]
            self.assertEqual(result["zoom"],"APPROXIMATE")
            self.assertEqual(result["reason"],"No bounce")

    def test_custom_model_files_limit_and_output_folder(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            clips = folder/"clips"; clips.mkdir()
            for name in ("c.mp4","a.mp4","b.mp4"):
                (clips/name).touch()
            models = folder/"models"; models.mkdir()
            ball, cal = models/"custom-ball.pt", models/"custom-cal.tflite"
            ball.touch(); cal.touch()
            out = folder/"reviews"
            def unavailable(cmd):
                self.assertEqual(Path(cmd[cmd.index("--ball-model")+1]), ball)
                self.assertEqual(Path(cmd[cmd.index("--cal-model")+1]), cal)
                directory = Path(cmd[cmd.index("--out-dir")+1])
                stem = Path(cmd[cmd.index("--video")+1]).stem
                data = dict(tracking_result="UNAVAILABLE", drs=None,
                            recovery=dict(stage="incoming flight", failure="No bounce"))
                (directory/f"{stem}_bundle.json").write_text(json.dumps(data))
            with patch("run_drs_poc.main", side_effect=unavailable), patch("run_zoom.run") as zoom:
                zoom.return_value = SimpleNamespace(method="swing", frame=1, partial_approach=False)
                rc = run_auto.main([str(clips), "--ball-model", str(ball), "--cal-model", str(cal),
                                    "--limit", "2", "--out-dir", str(out), "--check"])
                self.assertEqual(rc, 2)
                self.assertEqual(zoom.call_args.args[0].ball_model, ball)
                self.assertEqual(zoom.call_args.args[0].cal_model, cal)
            report = next(out.glob("review-*/results.json"))
            rows = json.loads(report.read_text())["clips"]
            self.assertEqual([Path(r["video"]).name for r in rows], ["a.mp4","b.mp4"])


