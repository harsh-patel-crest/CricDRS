"""Ball-only review uses the local detector and no camera or pose models."""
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
from drs_core.ball_tracking import draw_trail, track
from drs_core.ball_input import SMALL_MODEL


def point(i, x):
    return dict(frame=i, u=x, v=60, bw=6, bh=6, conf=.8)


class TrackTests(unittest.TestCase):
    def test_marker_preserves_the_ball(self):
        image = np.full((720, 720, 3), 120, np.uint8)
        points = {i: point(i, x) for i, x in enumerate((40, 58, 60))}
        draw_trail(image, 2, points, 1, 10)
        self.assertTrue((image[55:66, 55:66] == 120).all())
        self.assertFalse((image == 120).all())

    def test_no_static_track_or_long_gap(self):
        self.assertEqual(track({i: [point(i, 20+i%3)] for i in range(8)}, 30, 720), [])
        self.assertEqual(track({i: [point(i, 20+5*i)] for i in [1, 2, 8, 9]}, 30, 720), [])

    def test_missing_frame_has_no_marker_or_line_across_gap(self):
        points = {i: point(i, 20+30*i) for i in (0, 2)}
        image = np.zeros((120, 160, 3), np.uint8)
        draw_trail(image, 1, points, 1, 10)
        self.assertFalse(image[:, 40:].any())
        draw_trail(image, 2, points, 1, 10)
        self.assertTrue(image[:, 70:].any())
        self.assertFalse(image[:, 35:65].any())


class BallRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clip = self.root/"clip.avi"
        writer = cv2.VideoWriter(str(self.clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
        self.assertTrue(writer.isOpened())
        for i in range(8):
            writer.write(np.full((240, 320, 3), 20*i, np.uint8))
        writer.release()
        self.options = ["--out-dir", tmp.name, "--device", "cpu"]

    def detector(self):
        model = self.enterContext(patch("drs_core.perception.YoloDetector"))
        model.return_value.predict.side_effect = [
            [SimpleNamespace(boxes=FakeBoxes(40+6*i) if i != 3 else None)]
            for i in range(8)]
        return model

    def test_auto_ball_only_renders_and_skips_drs_and_zoom(self):
        weights = self.root/"best.pt"
        weights.touch()
        model = self.detector()
        with patch("run_drs_poc.main") as drs, patch("run_zoom.run") as zoom:
            code = run_auto.main([str(self.clip), "--ball-only", "--model-dir", str(self.root),
                                  "--ball-input", "rgb", *self.options])
        self.assertEqual(code, 0)
        drs.assert_not_called()
        zoom.assert_not_called()
        model.assert_called_once()
        self.assertEqual(model.call_args.args[0], str(weights))
        self.assertEqual(model.call_args.args[2], "ball")
        report = json.loads(next(self.root.glob("review-*/results.json")).read_text())["clips"][0]
        self.assertEqual(report["tracked_frames"], 7)
        self.assertEqual(list(report["reviews"]), ["ball"])
        data = json.loads(Path(report["bundle"]).read_text())
        self.assertEqual([p["frame"] for p in data["points"]], [0, 1, 2, 4, 5, 6, 7])
        self.assertEqual(data["points"][0]["u"], 40)
        cap = cv2.VideoCapture(report["reviews"]["ball"]["replay"])
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 8)
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_HEIGHT), 720)
            self.assertTrue(cap.read()[1].any())
        finally:
            cap.release()

    def test_ball_only_stacks_adjacent_frames_and_repeats_endpoints(self):
        model = self.detector()
        code = run_auto.main([str(self.clip), "--ball-only", "--model-dir", str(self.root),
                              "--check", *self.options])
        self.assertEqual(code, 0)
        self.assertEqual(model.call_args.args[0], str(SMALL_MODEL))
        calls = model.return_value.predict.call_args_list
        self.assertEqual(len(calls), 8)
        for i in range(8):
            expected = [max(0, i-1)*20, i*20, min(7, i+1)*20]
            np.testing.assert_allclose(calls[i].args[0][0, 0], expected, atol=2)

    def test_direct_check_uses_explicit_weights(self):
        weights = self.root/"local.pt"
        weights.touch()
        model = self.detector()
        with patch("run_drs_poc.calibrate") as calibrate:
            code = run_drs_poc.main(["--video", str(self.clip), "--review", "ball", "--check",
                                     "--ball-model", str(weights), "--prefix", "test", *self.options])
        self.assertEqual(code, 0)
        calibrate.assert_not_called()
        self.assertEqual(model.call_args.args[0], str(weights))
        self.assertTrue((self.root/"test_ball_bundle.json").is_file())
        self.assertFalse(list(self.root.glob("*.mp4")))

    def test_missing_weights_and_no_detections(self):
        options = [str(self.clip), "--model-dir", str(self.root), "--ball-only", "--ball-input", "rgb",
                   *self.options]
        with patch("drs_core.perception.YoloDetector") as model:
            self.assertEqual(run_auto.main(options), 1)
            model.assert_not_called()
            (self.root/"best.pt").touch()
            model.return_value.predict.return_value = [SimpleNamespace(boxes=None)]
            self.assertEqual(run_auto.main(options), 2)
        bundle = json.loads(next(self.root.rglob("*_ball_bundle.json")).read_text())
        self.assertEqual(bundle["reviews"]["ball"]["status"], "unavailable")
        self.assertEqual(bundle["points"], [])
        self.assertFalse(list(self.root.rglob("*.mp4")))

    def test_conflicting_options(self):
        with self.assertRaises(SystemExit):
            run_auto.main([str(self.clip), "--ball-only", "--review", "lbw"])
        with self.assertRaises(SystemExit):
            run_drs_poc.main(["--video", str(self.clip), "--ball-only", "--calibration-only"])


class FakeBoxes:
    def __init__(self, x):
        self.xywh = np.array([[x, 60, 6, 6]])
        self.conf = np.array([.8])

    def __len__(self):
        return len(self.conf)
