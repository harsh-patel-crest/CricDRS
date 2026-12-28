"""Run-out review on synthetic side views. No model files required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

import run_auto
import run_drs_poc
from drs_core.runout import scan, crease_centre
from drs_core.runout_replay import draw, sequence, FPS, DURATION


def pictures(lights):
    for i, on in enumerate(lights):
        frame = np.full((270,480,3), (60,135,85), np.uint8)
        cv2.rectangle(frame, (114,100), (122,200), (185,60,24), -1)
        if on:
            cv2.rectangle(frame, (115,121), (118,165), (225,140,252), -1)
        cv2.line(frame, (285,25), (285,248), (245,245,245), 4)
        cv2.circle(frame, (70+10*i,155), 5, (255,255,255), -1)
        yield frame


class Stream:
    def __init__(self, frames):
        self.frames = iter(frames)

    def get(self, prop):
        return 30

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame


def analyze(frames, **kwargs):
    opts = dict(break_frame=None, wicket_box=None, crease_point=None, runout_decision=None)
    opts.update(kwargs)
    return scan(Stream(frames), SimpleNamespace(**opts))


class RunoutTests(unittest.TestCase):
    def test_first_flash_with_repeats_and_crease(self):
        frames = list(pictures([0,0,0,1,1,1]))
        frames.insert(4,frames[3])
        info, review = analyze(frames)
        self.assertEqual(info["duplicates"],1)
        self.assertEqual(review["frame"],3)
        self.assertAlmostEqual(review["video_time_s"],.1)
        self.assertNotIn(4,review["step_frames"])
        self.assertIsNone(review["decision"])
        crease = crease_centre(frames[3],review["wicket_box"])
        self.assertLess(abs(crease[0]-285),5)
        review["crease_point"] = crease
        order = list(sequence(review))
        self.assertEqual(len(order),DURATION*FPS)
        self.assertEqual(order[-1],("card",3))
        self.assertEqual({i for phase,i in order if phase == "step"},set(review["step_frames"]))
        self.assertNotIn(4,[index for _,index in order])
        self.assertIn(("split",2),order)
        self.assertIn(("split",5),order)
        self.assertEqual(draw(frames[3],review,"split",3,30).size,(1280,720))

    def test_flash_requires_distinct_support_and_unique_onset(self):
        for lights in ([0,0,1,0,0], [1,1,1,1], [0,0,0,0], [0,0,1,1,0,0,1,1]):
            _, review = analyze(pictures(lights))
            self.assertEqual(review["status"],"unavailable")
            self.assertIsNone(review["frame"])
        frames = list(pictures([0,0,1]))
        _, review = analyze(frames + [frames[-1]])
        self.assertEqual(review["status"],"unavailable")

    def test_manual_review_and_bounds(self):
        frames = [np.zeros((180,320,3), np.uint8)]*4
        _, review = analyze(frames,break_frame=2,runout_decision="not-out")
        self.assertEqual(review["decision"],"NOT OUT")
        self.assertEqual(review["cue"],"manual")
        self.assertEqual(list(sequence(review))[-1],("card",2))
        for options in [dict(break_frame=4),dict(break_frame=2,wicket_box=[300,30,50,60]),
                        dict(break_frame=2,crease_point=[20,-1])]:
            with self.assertRaises(ValueError):
                analyze(frames,**options)

    def test_cli_no_models_and_manual_render(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root/"side.avi"
            writer = cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*"MJPG"),30,(480,270))
            self.assertTrue(writer.isOpened())
            for frame in pictures([0,0,0,1,1,1]):
                writer.write(frame)
            writer.release()
            mode = ["--review","runout","--out-dir",tmp]
            self.assertEqual(run_auto.main([str(clip),"--check","--model-dir",tmp,*mode]),0)
            report = json.loads(next(root.glob("review-*/results.json")).read_text())
            review = report["clips"][0]["reviews"]["runout"]
            self.assertEqual(review["frame"],3)
            self.assertNotIn("replay",review)
            self.assertFalse(list(root.rglob("*.mp4")))
            self.assertEqual(run_drs_poc.main(["--video",str(clip),*mode,"--break-frame","3",
                                               "--runout-decision","out","--width","180"]),0)
            saved = json.loads((root/"side_runout_bundle.json").read_text())["reviews"]["runout"]
            self.assertEqual(saved["decision"],"OUT")
            cap = cv2.VideoCapture(saved["replay"]["video"])
            try:
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),DURATION*FPS)
                self.assertEqual(cap.read()[1].shape,(180,320,3))
            finally:
                cap.release()
            self.assertTrue(Path(saved["replay"]["freeze"]).exists())

    def test_sample_when_present(self):
        clip = Path(__file__).resolve().parents[1]/"samples"/"runout-v1.mp4"
        if not clip.is_file():
            self.skipTest("Local sample unavailable")
        with TemporaryDirectory() as tmp:
            self.assertEqual(run_auto.main([str(clip),"--review","runout","--out-dir",tmp,"--check"]),0)
            report = json.loads(next(Path(tmp).glob("review-*/results.json")).read_text())
            review = report["clips"][0]["reviews"]["runout"]
            self.assertEqual(review["frame"],83)
            self.assertEqual(review["step_frames"],[78,79,81,82,83,84,86,87,88])
            self.assertIsNotNone(review["crease_point"])
            self.assertIsNone(review["decision"])
