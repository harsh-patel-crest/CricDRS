"""Synthetic side views plus integration tests when local model files are present."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import run_auto
import run_drs_poc
from drs_core.runout import scan, crease_centre
from drs_core.runout_decision import bat_call
from drs_core.runout_models import WicketModels
from drs_core.ball_input import SMALL_MODEL
from drs_core.wicket_break import select_event
from drs_core.runout_replay import render, replay_size, sequence, FPS, DURATION


def pictures(lights):
    for i, on in enumerate(lights):
        frame = np.full((270,480,3), (60,135,85), np.uint8)
        cv2.rectangle(frame, (114,100), (122,200), (185,60,24), -1)
        if on:
            cv2.rectangle(frame, (115,121), (118,165), (225,140,252), -1)
        cv2.line(frame, (285,25), (285,248), (245,245,245), 4)
        cv2.circle(frame, (70+10*i,155), 5, (255,255,255), -1)
        yield frame


def ordinary(colour, gaps, rods=1, pan=0):
    """Project one or three visible shafts and a moving bail without any light."""
    for i, gap in enumerate(gaps):
        frame = np.full((270,480,3), (60,135,85), np.uint8)
        x = 118+pan*i
        for offset in range(0, rods*12, 12):
            cv2.rectangle(frame, (x+offset-3,100), (x+offset+3,200), colour, -1)
        cv2.rectangle(frame, (x-8,95-gap), (x+8,99-gap), colour, -1)
        cv2.line(frame, (285+pan*i,35), (285+pan*i,220), (245,245,245), 4)
        cv2.circle(frame, (40+10*i,155), 5, (235,235,235), -1)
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
    def test_ordinary_stumps_with_camera_pan_and_different_colours(self):
        for colour in [(220,220,220), (20,20,20), (65,153,213), (28,28,224), (33,219,248), (185,60,24)]:
            for rods in (1,3):
                with self.subTest(colour=colour, rods=rods):
                    frames = list(ordinary(colour, [0,0,0,6,14,26], rods, pan=1))
                    frames.insert(4, frames[3])
                    _, review = analyze(frames)
                    self.assertEqual(review["frame"],3)
                    self.assertEqual(review["cue"],"bail_gap")
                    self.assertEqual(review["evidence"][0]["confirmed_on"],5)
                    self.assertIsNone(review["decision"])

    def test_bails_require_a_changed_seat_and_increasing_gap(self):
        for gaps in ([0,0,0,6,0,0], [0,0,0,6,6,0], [0,0,0,0,0,0]):
            _, review = analyze(ordinary((225,225,225), gaps))
            self.assertEqual(review["status"],"unavailable")
        frames = list(ordinary((225,225,225), [0]*6))
        for i, gap in enumerate([6,14,26], 3):
            cv2.rectangle(frames[i], (110,95-gap), (126,99-gap), (225,225,225), -1)
        self.assertIsNone(analyze(frames)[1]["frame"])

    def test_fixed_box_and_cue_selection(self):
        frames = list(ordinary((225,225,225), [0,0,0,6,14,26]))
        _, review = analyze(frames, wicket_mode="bails", wicket_box=[115,100,7,101])
        self.assertEqual(review["frame"],3)
        self.assertIsNone(analyze(frames, wicket_mode="led")[1]["frame"])
        self.assertIsNone(analyze(pictures([0,0,1,1]), wicket_mode="bails")[1]["frame"])

    def test_replay_preserves_full_picture_throughout(self):
        self.assertEqual(replay_size(1080,1920,720), (720,1280))
        self.assertEqual(replay_size(1440,1080,720), (960,720))
        with TemporaryDirectory() as tmp:
            for w, h in [(180,320), (320,180)]:
                source = np.full((h,w,3), (60,135,85), np.uint8)
                cv2.rectangle(source, (0,0), (w-1,h-1), (205,205,205), 14)
                review = dict(frame=0, slow_frames=[0], step_frames=[0], decision="OUT", status="estimated",
                              wicket_box=[60,50,5,100], crease_point=[100,150])
                result = render({0:source}, review, dict(width=w,height=h), Path(tmp), "test", 180)
                np.testing.assert_array_equal(cv2.imread(result["freeze"]), source)
                cap = cv2.VideoCapture(result["video"])
                try:
                    for second in (1,5,9,10,12):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, second*FPS)
                        ok, frame = cap.read()
                        self.assertTrue(ok)
                        self.assertEqual(frame.shape,source.shape)
                        diff = cv2.absdiff(frame,source)
                        self.assertLess(diff[h//3:2*h//3].mean(),5)
                        red = (frame[:,:,2] > 130) & (frame[:,:,1] < 85)
                        self.assertEqual(bool(red.any()), second == 12)
                finally:
                    cap.release()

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
        self.assertEqual(order[-1],("freeze",3))
        self.assertEqual({i for phase,i in order if phase == "step"},set(review["step_frames"]))
        self.assertNotIn(4,[index for _,index in order])
        self.assertIn(("review",2),order)
        self.assertIn(("review",5),order)

    def test_flash_requires_distinct_support_and_unique_onset(self):
        for lights in ([0,0,1,0,0], [1,1,1,1], [0,0,0,0], [0,0,1,1,0,0,1,1]):
            _, review = analyze(pictures(lights))
            self.assertEqual(review["status"],"unavailable")
            self.assertIsNone(review["frame"])
        frames = list(pictures([0,0,1]))
        _, review = analyze(frames + [frames[-1]])
        self.assertEqual(review["status"],"unavailable")

    def test_model_rejects_a_lookalike(self):
        with TemporaryDirectory() as tmp, patch("drs_core.runout_models.StumpMetrology") as model:
            (Path(tmp)/"calibration.tflite").touch()
            model.return_value.detect_keypoints.return_value = (np.zeros((12, 2)), np.ones(12))
            _, review = analyze(pictures([0,0,1,1]), model_dir=tmp)
            self.assertEqual(review["status"], "unavailable")
            self.assertTrue(model.return_value.detect_keypoints.called)

    def test_tracking_with_pan_zoom_and_a_missed_impact(self):
        # Camera travel per exposure exceeds the static matching tolerance.
        texture = np.random.default_rng(2).integers(-12, 13, (270,480,1))
        def tops(index, frame, box):
            if index == 2:
                return None
            x, y, w, _ = box
            return dict(frame=index, end="near", tops=[[x,y,.9], [x+w,y,.8]])

        with TemporaryDirectory() as tmp, patch.object(WicketModels, "tops", side_effect=tops):
            (Path(tmp)/"calibration.tflite").touch()
            for dx in (24, -23):
                frames = []
                for i, frame in enumerate(pictures([0,0,1,1])):
                    matrix = cv2.getRotationMatrix2D((240,135), 0, 1+.015*i)
                    matrix[0,2] += dx*i
                    data = np.clip(frame.astype(int)+texture, 0, 255).astype(np.uint8)
                    frames.append(cv2.warpAffine(data, matrix, (480,270), borderMode=cv2.BORDER_REPLICATE))
                frames.insert(3, frames[2])
                _, review = analyze(frames, model_dir=tmp)
                self.assertEqual(review["frame"], 2)
                evidence = review["evidence"][0]
                self.assertTrue(evidence["recovered"])
                self.assertEqual(evidence["reacquired_on"], 4)
                self.assertEqual([p["frame"] for p in evidence["keypoints"]], [0,1,4])
                self.assertTrue(all(m is not None for m in evidence["camera_motion"]))
                self.assertLess(abs(evidence["predicted_box"][0]-evidence["box"][0]), 5)

    def test_cannot_bridge_missing_or_inconsistent_wicket_evidence(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"calibration.tflite").touch()
            for missing, end in (({0,2}, "near"), ({2,3}, "near"), ({2}, "far")):
                def tops(index, frame, box):
                    if index not in missing:
                        return dict(frame=index, end=end if index == 3 else "near",
                                    tops=[[116,100,.9], [118,100,.9]])
                with patch.object(WicketModels, "tops", side_effect=tops):
                    _, review = analyze(pictures([0,0,1,1]), model_dir=tmp)
                    self.assertIsNone(review["frame"])

    def test_regional_inference_uses_original_coordinates_and_caches(self):
        model = WicketModels(SimpleNamespace())
        frame = np.zeros((600,600,3), np.uint8)
        frame[270,420] = 255
        def detect(image):
            points = np.zeros((12,2))
            scores = np.zeros(12)
            if len(image) < len(frame):
                y, x = np.argwhere(image[:,:,0] == 255)[0]
                points[[7,9]] = [[x,y], [x+6,y]]
                scores[[7,9]] = .8
            return points, scores

        with patch("drs_core.runout_models.StumpMetrology") as detector:
            infer = detector.return_value.detect_keypoints
            infer.side_effect = detect
            for _ in range(2):
                found = model.tops(5, frame, [420,270,8,90])
                self.assertEqual(found["view"], "regional")
                self.assertEqual(found["tops"], [[420,270,.8], [426,270,.8]])
            self.assertEqual(infer.call_count, 2)

    def test_delayed_gap_needs_same_lit_track(self):
        box = [45,90,12,110]
        led = dict(frame=4, confirmed_on=8, box=box, cue="led_onset",
                   track=[dict(frame=8, box=box, light=.8)])
        gap = dict(frame=11, confirmed_on=12, box=box, cue="bail_gap",
                   track=[dict(frame=i, box=box, light=.8) for i in (8,9,11,12)])
        self.assertEqual(select_event([led,gap], 30), led)
        gap["track"][1]["light"] = 0
        self.assertIsNone(select_event([led,gap], 30))
        gap["track"][1]["light"] = .8
        gap["track"][0]["box"] = [190,90,12,110]
        self.assertIsNone(select_event([led,gap], 30))

    def test_bat_calls_and_uncertain_grounding(self):
        def track(margins, gap=2):
            return [dict(direction=1, toe=[100+m, 80], toe_margin_px=m, ground_margin_px=m,
                         shadow_offset_px=gap) for m in margins]
        self.assertEqual(bat_call(track([-30,-20,-10]), 100), "OUT")
        self.assertEqual(bat_call(track([-5,10,20]), 100), "NOT OUT")
        self.assertIsNone(bat_call(track([-5,10,20], gap=12), 100))
        self.assertIsNone(bat_call(track([-20,-10,-2]), 100))
        self.assertIsNone(bat_call(track([-20,-10]), 100))
        self.assertIsNone(bat_call(track([-10,-20,-30]), 100))

    def test_manual_review_and_bounds(self):
        frames = [np.zeros((180,320,3), np.uint8)]*4
        _, review = analyze(frames,break_frame=2,runout_decision="not-out")
        self.assertEqual(review["decision"],"NOT OUT")
        self.assertEqual(review["cue"],"manual")
        self.assertEqual(list(sequence(review))[-1],("freeze",2))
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
            self.assertIsNone(review["stump_model"])
            self.assertIsNone(review["decision"])
            self.assertFalse(list(root.rglob("*.mp4")))
            self.assertEqual(run_drs_poc.main(["--video",str(clip),*mode,"--break-frame","3",
                                               "--runout-decision","out","--width","180"]),0)
            saved = json.loads((root/"side_runout_bundle.json").read_text())["reviews"]["runout"]
            self.assertEqual(saved["decision"],"OUT")
            self.assertEqual(saved["decision_source"],"reviewer")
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
            self.assertEqual([(hit["cue"],hit["frame"]) for hit in review["evidence"]],
                             [("led_onset",83), ("bail_gap",84)])
            self.assertEqual(review["step_frames"],[78,79,81,82,83,84,86,87,88])
            self.assertIsNotNone(review["crease_point"])
            if (clip.parents[1]/"downloads"/"calibration.tflite").is_file():
                self.assertEqual(review["stump_model"], "calibration.tflite")
                self.assertEqual(review["decision"], "OUT")
                self.assertEqual(review["status"], "estimated")
            else:
                self.assertIsNone(review["decision"])

    def test_plastic_contact_when_present(self):
        root = Path(__file__).resolve().parents[1]
        clip = root/"samples"/"runout-v2.mp4"
        if not all(p.is_file() for p in (clip, root/"downloads"/"calibration.tflite", SMALL_MODEL)):
            self.skipTest("Local sample or models unavailable")
        with TemporaryDirectory() as tmp:
            self.assertEqual(run_auto.main([str(clip),"--review","runout","--out-dir",tmp,"--check"]),0)
            report = json.loads(next(Path(tmp).glob("review-*/results.json")).read_text())
            review = report["clips"][0]["reviews"]["runout"]
            self.assertEqual((review["cue"], review["frame"]), ("ball_contact", 6))
            self.assertEqual(review["evidence"][0]["ball_model"], SMALL_MODEL.name)
            self.assertEqual(review["evidence"][0]["ball_input"], "3frame")
            self.assertEqual(review["evidence"][0]["confirmed_on"], 7)
            self.assertEqual([p["frame"] for p in review["evidence"][0]["ball_track"]], [5,6])
            self.assertEqual(review["decision"], "OUT")
            self.assertEqual(review["status"], "estimated")

    def test_moving_camera_sample_when_present(self):
        root = Path(__file__).resolve().parents[1]
        clip = root/"samples"/"runout-v3.mp4"
        if not clip.is_file() or not (root/"downloads"/"calibration.tflite").is_file():
            self.skipTest("Local sample or stump model unavailable")
        with TemporaryDirectory() as tmp:
            self.assertEqual(run_auto.main([str(clip),"--review","runout","--out-dir",tmp,"--check"]),0)
            report = json.loads(next(Path(tmp).glob("review-*/results.json")).read_text())
            review = report["clips"][0]["reviews"]["runout"]
            self.assertEqual((review["cue"], review["frame"]), ("led_onset", 24))
            self.assertEqual([h["cue"] for h in review["evidence"]], ["led_onset", "bail_gap"])
            led = review["evidence"][0]
            self.assertEqual(led["confirmed_on"], 28)
            self.assertTrue(any(k["view"] == "regional" for k in led["keypoints"]))
            self.assertIsNone(review["decision"])
