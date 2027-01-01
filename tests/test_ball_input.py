"""Optional three-frame ball detector preprocessing."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

import run_auto
from drs_core.ball_input import SMALL_MODEL, ball_crop, resolve_ball_model, stack_ball_frames
from drs_core.zoom_detector import collect


class BallInputTests(TestCase):
    def test_default_and_custom_checkpoint_pairs(self):
        self.assertEqual(resolve_ball_model(), (SMALL_MODEL, "3frame"))
        self.assertEqual(resolve_ball_model(SMALL_MODEL), (SMALL_MODEL, "3frame"))
        self.assertEqual(resolve_ball_model(mode="rgb", model_dir="local"), (Path("local/best.pt"), "rgb"))
        self.assertEqual(resolve_ball_model("best.pt")[1], "rgb")
        self.assertEqual(resolve_ball_model("custom.pt")[1], "rgb")
        self.assertEqual(resolve_ball_model("custom.pt", "3frame")[1], "3frame")
        for path, mode in [(SMALL_MODEL, "rgb"), ("best.pt", "3frame")]:
            with self.assertRaisesRegex(ValueError, "requires --ball-input"):
                resolve_ball_model(path, mode)

    def test_legacy_positional_pose_and_zoom_arguments(self):
        from drs_core.perception import TwoPassBallPerception
        from drs_core.zoom_detector import detect

        pose = object()
        with patch("drs_core.perception.YoloDetector"):
            detector = TwoPassBallPerception("ball.pt", "pose.pt", None, None, 640, object(), pose)
        self.assertIs(detector.pose_model, pose)
        self.assertEqual(detector.ball_input, "rgb")

        region = {"frame": 1}
        with patch("drs_core.zoom_detector.follow_wicket", side_effect=ValueError("stop")) as follow:
            with self.assertRaisesRegex(ValueError, "stop"):
                detect("clip", 5, 320, 180, 30, "cal", "ball", None, False, None, None,
                       "auto", 20.12, "cpu", {"start": 0, "end": 4}, region)
        self.assertIs(follow.call_args.args[-1], region)

    def test_stack_order_is_previous_current_following(self):
        frames = [np.full((4, 4, 3), value, np.uint8) for value in (10, 20, 30)]
        stacked = stack_ball_frames(*frames)
        self.assertEqual(stacked.shape, (4, 4, 3))
        self.assertTrue(np.all(stacked[:, :, 0] == 10))
        self.assertTrue(np.all(stacked[:, :, 1] == 20))
        self.assertTrue(np.all(stacked[:, :, 2] == 30))

    def test_ball_crop_clamps_edges_and_keeps_rgb_unchanged(self):
        frames = [np.full((8, 8, 3), value, np.uint8) for value in (10, 20, 30)]
        current = ball_crop(frames, 1, (2, 2, 6, 6))
        self.assertTrue(np.array_equal(current, frames[1][2:6, 2:6]))
        first = ball_crop(frames, 0, (2, 2, 6, 6), "3frame")
        self.assertTrue(np.all(first[:, :, 0] == 10))
        self.assertTrue(np.all(first[:, :, 1] == 10))
        self.assertTrue(np.all(first[:, :, 2] == 20))
        middle = ball_crop(frames, 1, (2, 2, 6, 6), "3frame")
        self.assertTrue(np.all(middle[:, :, 0] == 10))
        self.assertTrue(np.all(middle[:, :, 1] == 20))
        self.assertTrue(np.all(middle[:, :, 2] == 30))
        last = ball_crop(frames, 2, (2, 2, 6, 6), "3frame")
        self.assertTrue(np.all(last[:, :, 0] == 20))
        self.assertTrue(np.all(last[:, :, 1] == 30))
        self.assertTrue(np.all(last[:, :, 2] == 30))

    def test_zoom_stacks_identical_spatial_crops_from_consecutive_frames(self):
        frames = [np.full((240, 160, 3), value, np.uint8) for value in (10, 20, 30, 40)]
        captured = []

        class Detector:
            names = {}

            def predict(self, batch, **kwargs):
                captured.extend(batch)
                return [SimpleNamespace(boxes=SimpleNamespace(data=SimpleNamespace(
                    cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros((0, 6)))))) for _ in batch]

        bases = np.tile([[80., 120.]], (4, 1))
        sizes = np.full(4, 20.)
        with patch("drs_core.zoom_detector.read_frames", return_value=iter(frames)), \
                patch("drs_core.zoom_detector.YoloDetector", return_value=Detector()):
            collect("ignored", bases, sizes, 30, "model.pt", ball_input="3frame")
        self.assertEqual(len(captured), 4)
        # Channel B is previous, G current, R next; values differ by source frame.
        self.assertEqual(int(captured[1][:, :, 0].mean()), 10)
        self.assertEqual(int(captured[1][:, :, 1].mean()), 20)
        self.assertEqual(int(captured[1][:, :, 2].mean()), 30)
        self.assertEqual(int(captured[2][:, :, 0].mean()), 20)
        self.assertEqual(int(captured[2][:, :, 1].mean()), 30)
        self.assertEqual(int(captured[2][:, :, 2].mean()), 40)

    def test_auto_runner_forwards_ball_input_to_both_pipelines(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("delivery.mp4", "calibration.tflite"):
                (folder/name).touch()
            def unavailable(cmd):
                self.assertEqual(cmd[cmd.index("--ball-input") + 1], "3frame")
                self.assertEqual(cmd[cmd.index("--ball-model") + 1], str(SMALL_MODEL))
                directory = Path(cmd[cmd.index("--out-dir") + 1])
                data = dict(tracking_result="UNAVAILABLE", drs=None,
                            recovery=dict(stage="incoming flight", failure="No bounce"))
                (directory/"delivery_bundle.json").write_text(json.dumps(data))
            with patch("run_drs_poc.main", side_effect=unavailable), patch("run_zoom.run") as zoom:
                zoom.return_value = SimpleNamespace(method="swing", frame=1, partial_approach=False)
                code = run_auto.main([str(folder/"delivery.mp4"), "--model-dir", str(folder),
                                      "--out-dir", str(folder), "--check"])
                self.assertEqual(code, 2)
                self.assertEqual(zoom.call_args.args[0].ball_input, "3frame")
                self.assertEqual(zoom.call_args.args[0].ball_model, SMALL_MODEL)
            report = next(folder.glob("review-*/results.json"))
            self.assertEqual(json.loads(report.read_text())["ball_input"], "3frame")
