"""Exercise device routing without a CUDA driver or checkpoint downloads."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from drs_core.inference import InferenceDevice, InferenceError, YoloDetector


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.get_device_name.return_value = "RTX 4060 Ti"
        self.loader = Mock()
        modules = {"torch": SimpleNamespace(cuda=self.cuda, __version__="test"),
                   "ultralytics": SimpleNamespace(YOLO=self.loader)}
        context = patch.dict(sys.modules, modules)
        context.start()
        self.addCleanup(context.stop)

    def test_auto_and_forced_cuda(self):
        for request in ("auto", "cuda:0", "0", "cuda"):
            runtime = InferenceDevice(request)
            self.loader.return_value.predictor.device = "cuda:0"
            detector = YoloDetector("ball.pt", runtime, "ball")
            detector.predict("crop", imgsz=960)
            self.loader.return_value.predict.assert_called_with("crop", device="cuda:0", imgsz=960)
            self.assertEqual(runtime.report["models"], {"ball": "cuda:0"})

    def test_unavailable_cuda_and_forced_cpu(self):
        self.assertEqual(InferenceDevice("cpu").device, "cpu")
        self.cuda.is_available.assert_not_called()
        self.cuda.is_available.return_value = False
        self.assertEqual(InferenceDevice().device, "cpu")
        with self.assertRaisesRegex(InferenceError, "CUDA unavailable"):
            InferenceDevice("cuda:0")

    def test_failed_crop_retries_on_cpu_and_pose_follows(self):
        runtime = InferenceDevice()
        ball, pose, cpu_ball, cpu_pose = (Mock() for _ in range(4))
        self.loader.side_effect = [ball, pose, cpu_ball, cpu_pose]
        ball.predict.side_effect = RuntimeError("CUDA out of memory")
        cpu_ball.predictor.device = cpu_pose.predictor.device = "cpu"
        detector = YoloDetector("ball.pt", runtime, "ball")
        posture = YoloDetector("pose.pt", runtime, "pose")
        detector.predict("crop", imgsz=640)
        posture.predict("person")
        cpu_ball.predict.assert_called_once_with("crop", device="cpu", imgsz=640)
        cpu_pose.predict.assert_called_once_with("person", device="cpu")
        self.assertEqual(runtime.report["models"], {"ball":"cpu", "pose":"cpu"})

    def test_explicit_cuda_never_silently_falls_back(self):
        runtime = InferenceDevice("cuda:0")
        model = YoloDetector("ball.pt", runtime, "ball")
        self.loader.return_value.predictor.device = "cpu"
        with self.assertRaisesRegex(InferenceError, "got cpu"):
            model.predict("crop")
        self.loader.return_value.predict.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(InferenceError, "GPU inference failed"):
            model.predict("crop")
        self.assertEqual(self.loader.call_count, 1)
