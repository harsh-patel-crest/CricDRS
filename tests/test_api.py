"""HTTP contract and single-worker pipeline integration."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

if not importlib.util.find_spec("fastapi"):
    raise unittest.SkipTest("Install requirements-api.txt for HTTP tests")

from fastapi.testclient import TestClient

import api
from drs_core.ball_input import SMALL_MODEL


class ApiTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.output = root / "jobs"
        self.models = root / "models"
        self.models.mkdir()
        self.small = root / SMALL_MODEL.name
        self.enterContext(patch("drs_core.ball_input.SMALL_MODEL", self.small))
        self.app = api.create_app(output_dir=self.output, model_dir=self.models, device="cpu")
        self.client = self.enterContext(TestClient(self.app))
        clip = root / "test.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
        self.assertTrue(writer.isOpened())
        for i in range(6):
            writer.write(np.full((120, 160, 3), i * 15, dtype=np.uint8))
        writer.release()
        self.video = clip.read_bytes()

    def submit(self, **params):
        return self.client.post("/jobs", params=params,
                                files={"video": ("../../input.AVI", self.video, "video/x-msvideo")})

    def finish(self, response):
        self.assertEqual(response.status_code, 202, response.text)
        url = response.headers["location"]
        self.assertEqual(response.json()["status_url"], url)
        stop = time.monotonic() + 10
        while time.monotonic() < stop:
            job = self.client.get(url).json()
            if job["status"] in ("completed", "failed"):
                return job
            time.sleep(.02)
        self.fail("Review did not finish")

    def test_runout_without_models_and_artifact_access(self):
        health = self.client.get("/health").json()
        self.assertEqual(health["missing_models"], ["calibration.tflite", self.small.name])
        self.assertEqual((health["ball_input"], health["ball_model"]), ("3frame", self.small.name))
        self.assertEqual(self.submit().status_code, 503)
        job = self.finish(self.submit(review="runout", check=True, break_frame=2,
                                      runout_decision="not-out", wicket_box=[5, 10, 4, 44],
                                      crease_point=[52, 20]))
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["result"]["reviews"]["runout"]["decision"], "NOT OUT")
        self.assertEqual(list(job["artifacts"]), ["delivery_runout_bundle.json"])
        bundle = self.client.get(job["artifacts"]["delivery_runout_bundle.json"])
        self.assertEqual(bundle.json()["review_inputs"]["crease_point"], [52, 20])
        self.assertNotIn(str(self.output), bundle.json()["video"])
        self.assertFalse(list(self.output.rglob("*.avi")))
        for name in ["delivery.avi", "job.json", "missing.mp4", "..%5Cjob.json"]:
            self.assertEqual(self.client.get(f"{job['status_url']}/artifacts/{name}").status_code, 404)
        self.assertEqual(self.client.get(f"/jobs/{uuid4()}").status_code, 404)
        self.assertEqual(self.client.get("/jobs/bad-id").status_code, 422)
        with TestClient(api.create_app(output_dir=self.output)) as restarted:
            self.assertEqual(restarted.get(job["status_url"]).json(), job)

    def test_ball_tracking_requires_only_ball_weights(self):
        self.assertEqual(self.submit(review="ball").status_code, 503)
        (self.models/"best.pt").touch()
        self.assertEqual(self.submit(review="ball").status_code, 503)
        self.small.touch()
        self.assertEqual(self.submit().status_code, 503)
        self.assertEqual(self.submit(review="ball", shot="played").status_code, 422)
        with patch("drs_core.perception.YoloDetector") as model:
            model.return_value.predict.return_value = [Mock(boxes=None)]
            job = self.finish(self.submit(review="ball", check=True))
            self.assertEqual(model.call_args.args[0], str(self.small))
            self.assertEqual(job["result"]["ball_input"], "3frame")
            np.testing.assert_allclose(model.return_value.predict.call_args_list[1].args[0][0, 0],
                                       [0, 15, 30], atol=2)
            self.small.unlink()
            rgb = self.finish(self.submit(review="ball", ball_input="rgb", check=True))
            self.assertEqual(Path(model.call_args.args[0]).resolve(), (self.models/"best.pt").resolve())
            self.assertEqual(rgb["result"]["ball_input"], "rgb")
            np.testing.assert_allclose(model.return_value.predict.call_args_list[-2].args[0][0, 0],
                                       [60, 60, 60], atol=2)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["result"]["reviews"]["ball"]["status"], "unavailable")
        self.assertEqual(list(job["artifacts"]), ["delivery_ball_bundle.json"])

    def test_front_foot_automatic_and_pose_only(self):
        self.assertEqual(self.submit(review="noball").status_code,503)
        (self.models/"yolov8n-pose.pt").touch()
        for facts in [dict(crease_point=[9,12]),dict(delivery="no-ball"),dict(break_frame=3)]:
            self.assertEqual(self.submit(review="noball",**facts).status_code,422)
        job = self.finish(self.submit(review="noball",check=True))
        self.assertEqual(job["status"],"completed")
        self.assertEqual(list(job["artifacts"]),["delivery_noball_bundle.json"])
        self.assertIsNone(job["result"]["reviews"]["noball"]["decision"])

    def test_invalid_uploads_and_facts(self):
        for params in [dict(width=721), dict(break_frame=1), dict(contact_frame=0),
                       dict(review="runout", runout_decision="out"), dict(pitch_length="nan"),
                       dict(review="auto", wide_passed=True, wicket_event="delivered-ball"),
                       dict(model_dir="other"), dict(lens="profile.json"),
                       dict(ball_input="other"), dict(ball_model="other.pt")]:
            with self.subTest(params=params):
                self.assertEqual(self.submit(**params).status_code, 422)
        for name, data, code in [("file.py", b"x", 415), ("file.mp4", b"", 422)]:
            self.assertEqual(self.client.post("/jobs", files={"video": (name, data)}).status_code, code)
        with patch.object(api, "MAX_UPLOAD", 10):
            self.assertEqual(self.submit(review="runout").status_code, 413)
        self.assertFalse(list(self.output.iterdir()))

    def test_failures_do_not_stop_worker(self):
        bad = self.client.post("/jobs?review=runout", files={"video": ("file.mp4", b"invalid")})
        self.assertEqual(self.finish(bad)["status"], "failed")
        with patch.object(api, "MAX_DECODED", 160 * 120 * 3):
            oversized = self.finish(self.submit(review="runout", check=True))
            self.assertEqual(oversized["status"], "failed")
            self.assertIn("decoded frame", oversized["error"])
        failed = self.finish(self.submit(review="runout", check=True, break_frame=45))
        self.assertEqual(failed["status"], "failed")
        self.assertIn("Break frame", failed["error"])
        partial = self.finish(self.submit(review="runout", check=True))
        self.assertEqual(partial["status"], "completed")
        self.assertEqual(partial["result"]["reviews"]["runout"]["status"], "unavailable")

    def test_bounded_serial_reviews_and_partial_results(self):
        self.small.touch()
        (self.models / "calibration.tflite").touch()
        started, release = Event(), Event()

        def assess(video, output, args):
            started.set()
            release.wait(10)
            return {"drs": "ESTIMATED", "zoom": "APPROXIMATE", "lbw": {"decision": None}}

        with patch.object(api, "MAX_PENDING", 2), patch.object(api.run_auto, "assess", side_effect=assess) as run:
            try:
                first = self.submit(review="auto", check=True, batter_hand="LHB", wide_profile="odi")
                self.assertTrue(started.wait(5))
                second = self.submit()
                self.assertEqual(self.client.get(first.headers["location"]).json()["status"], "running")
                self.assertEqual(self.client.get(second.headers["location"]).json()["status"], "queued")
                self.assertEqual(self.submit().status_code, 503)
                self.assertEqual(run.call_count, 1)
                args = run.call_args.args[2]
                self.assertEqual((args.ball_model, args.ball_input), (self.small, "3frame"))
                self.assertEqual((args.review_mode, args.wide_profile, args.batter_hand, args.device),
                                 ("auto", "odi", "LHB", "cpu"))
            finally:
                release.set()
            self.assertEqual(self.finish(first)["result"]["drs"], "ESTIMATED")
            self.assertEqual(self.finish(second)["status"], "completed")
            self.assertNotEqual(run.call_args_list[0].args[1], run.call_args_list[1].args[1])
