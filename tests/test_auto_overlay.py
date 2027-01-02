"""Runner retention and reporting of <prefix>_overlay.mp4."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import run_auto
from drs_core.inference import InferenceError


class AutoOverlayTests(TestCase):
    def test_estimated_zoom_uses_last_observation_not_later_activity_or_prediction(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._setup(folder)

            def estimated(cmd):
                directory = Path(cmd[cmd.index("--out-dir")+1])
                points = [dict(frame=17, u=103., v=212., source="winB"),
                          dict(frame=19, u=110., v=230., source="prediction")]
                info = dict(stage="post-bounce flight", failure="Short approach", width=320, height=480,
                            estimate=dict(points=points), delivery_window=dict(start=31, end=77))
                data = dict(tracking_result="ESTIMATED", drs=None, recovery=info)
                (directory/"delivery_bundle.json").write_text(json.dumps(data))

            with patch("run_drs_poc.main", side_effect=estimated), patch("run_zoom.run") as zoom:
                zoom.return_value = SimpleNamespace(method="manual", frame=17, partial_approach=False)
                run_auto.main([tmp, "--check", "--model-dir", tmp, "--out-dir", tmp])
                options = zoom.call_args.args[0]
                self.assertEqual(options.impact_frame, 17)
                self.assertEqual(options.center, [103., 212.])
                data = json.loads(next(folder.glob("review-*/results.json")).read_text())
                self.assertEqual(data["clips"][0]["zoom"], "APPROXIMATE")

    def _setup(self, folder, video_name="delivery.mp4"):
        for name in (video_name, "best.pt", "calibration.tflite"):
            (folder / name).touch()

    def test_reports_overlay_on_success_in_results_and_stdout(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._setup(folder)

            def tracked(cmd):
                directory = Path(cmd[cmd.index("--out-dir") + 1])
                (directory / "delivery_overlay.mp4").write_bytes(b"overlay")
                data = dict(
                    tracking_result="TRACKED",
                    drs=dict(impact_frame=18),
                    lbw=dict(status="withheld", decision=None, reasons=["Unconfirmed contact"]),
                    recovery=dict(
                        stage="complete",
                        camera_profile="close",
                        whole_flight_check=dict(status="full", difference_m=1.5, review_required=True),
                        valid_frames=10,
                        total_frames=20,
                        median_rmse_px=1.25,
                    ),
                )
                (directory / "delivery_bundle.json").write_text(json.dumps(data), encoding="utf8")
                return 0

            out = StringIO()
            with patch("run_drs_poc.main", side_effect=tracked), patch("run_zoom.run") as zoom, \
                    redirect_stdout(out):
                zoom.return_value = SimpleNamespace(method="impact", frame=18, partial_approach=False)
                rc = run_auto.main([str(folder / "delivery.mp4"), "--model-dir", str(folder),
                                    "--out-dir", str(folder)])

            self.assertEqual(rc, 0)
            report = next(folder.glob("review-*/results.json"))
            clip = json.loads(report.read_text(encoding="utf8"))["clips"][0]
            overlay = Path(clip["overlay"])
            self.assertTrue(overlay.is_file())
            self.assertEqual(overlay.name, "delivery_overlay.mp4")
            self.assertEqual(overlay.parent, Path(clip["folder"]))
            self.assertEqual(clip["impact_frame"], 18)
            self.assertEqual(clip["drs"], "TRACKED")
            self.assertTrue(clip["whole_flight_check"]["review_required"])
            self.assertEqual(clip["lbw"]["decision"], None)
            self.assertIn(f"Overlay {overlay}", out.getvalue())
            self.assertIn(f"Report saved in {report.resolve()}", out.getvalue())

    def test_reports_overlay_on_unavailable_in_results_and_stdout(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._setup(folder)

            def unavailable(cmd):
                directory = Path(cmd[cmd.index("--out-dir") + 1])
                (directory / "delivery_overlay.mp4").write_bytes(b"overlay")
                data = dict(
                    tracking_result="UNAVAILABLE",
                    drs=None,
                    recovery=dict(stage="incoming flight", failure="No bounce"),
                )
                (directory / "delivery_bundle.json").write_text(json.dumps(data), encoding="utf8")
                return 2

            out = StringIO()
            with patch("run_drs_poc.main", side_effect=unavailable), \
                    patch("run_zoom.run", side_effect=ValueError("no swing")), \
                    redirect_stdout(out):
                rc = run_auto.main([str(folder / "delivery.mp4"), "--model-dir", str(folder),
                                    "--out-dir", str(folder)])

            self.assertEqual(rc, 2)
            report = next(folder.glob("review-*/results.json"))
            clip = json.loads(report.read_text(encoding="utf8"))["clips"][0]
            overlay = Path(clip["overlay"])
            self.assertTrue(overlay.is_file())
            self.assertEqual(overlay.name, "delivery_overlay.mp4")
            self.assertEqual(clip["drs"], "UNAVAILABLE")
            self.assertEqual(clip["zoom"], "UNAVAILABLE")
            self.assertEqual(clip["reason"], "No bounce")
            self.assertIn(f"Overlay {overlay}", out.getvalue())

    def test_reports_overlay_and_reason_when_estimated_3d_is_skipped(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._setup(folder)
            reason = "Bounce-length uncertainty exceeds the limit"

            def estimated(cmd):
                (folder / "delivery_overlay.mp4").touch()
                info = dict(stage="incoming flight", failure="Short track",
                            estimate=dict(curves_3d={}, incoming_count=12, outgoing_count=2),
                            estimated_3d_skipped=reason)
                data = dict(tracking_result="ESTIMATED", drs=None, recovery=info)
                (folder / "delivery_bundle.json").write_text(json.dumps(data))

            args = SimpleNamespace(model_dir=folder, batter_hand="RHB", pitch_length=20.12,
                                   lens="auto", check=False, width=720)
            with patch("run_drs_poc.main", side_effect=estimated), \
                    patch("run_zoom.run", side_effect=ValueError("no zoom")):
                result = run_auto.assess(folder / "delivery.mp4", folder, args)
            self.assertNotIn("estimated_3d", result)
            self.assertEqual(result["estimated_3d_skipped"], reason)
            self.assertTrue(Path(result["overlay"]).is_file())

    def test_reports_overlay_if_created_before_error(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._setup(folder)

            def fail_inference(cmd):
                directory = Path(cmd[cmd.index("--out-dir") + 1])
                (directory / "delivery_overlay.mp4").write_bytes(b"overlay")
                raise InferenceError("GPU OOM")

            def fail_generic(cmd):
                directory = Path(cmd[cmd.index("--out-dir") + 1])
                (directory / "delivery_overlay.mp4").write_bytes(b"overlay")
                raise RuntimeError("boom")

            for exc_side_effect in (fail_inference, fail_generic):
                with self.subTest(side_effect=exc_side_effect.__name__):
                    with TemporaryDirectory() as sub:
                        sub_dir = Path(sub)
                        self._setup(sub_dir)
                        out = StringIO()
                        with patch("run_drs_poc.main", side_effect=exc_side_effect), \
                                patch("run_zoom.run", side_effect=ValueError("no zoom")), \
                                redirect_stdout(out):
                            rc = run_auto.main([str(sub_dir / "delivery.mp4"),
                                                "--model-dir", str(sub_dir), "--out-dir", str(sub_dir)])
                        self.assertEqual(rc, 1)
                        report = next(sub_dir.glob("review-*/results.json"))
                        clip = json.loads(report.read_text(encoding="utf8"))["clips"][0]
                        overlay = Path(clip["overlay"])
                        self.assertTrue(overlay.is_file())
                        self.assertEqual(overlay.name, "delivery_overlay.mp4")
                        self.assertEqual(clip["drs"], "ERROR")
                        self.assertIn(f"Overlay {overlay}", out.getvalue())

    def test_omits_overlay_when_not_generated(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._setup(folder)

            def no_overlay(cmd):
                directory = Path(cmd[cmd.index("--out-dir") + 1])
                data = dict(
                    tracking_result="UNAVAILABLE",
                    drs=None,
                    recovery=dict(stage="decode", failure="No frames"),
                )
                (directory / "delivery_bundle.json").write_text(json.dumps(data), encoding="utf8")
                return 2

            out = StringIO()
            with patch("run_drs_poc.main", side_effect=no_overlay), \
                    patch("run_zoom.run", side_effect=ValueError("no zoom")), \
                    redirect_stdout(out):
                rc = run_auto.main([str(folder / "delivery.mp4"), "--model-dir", str(folder),
                                    "--out-dir", str(folder), "--check"])

            self.assertEqual(rc, 2)
            report = next(folder.glob("review-*/results.json"))
            clip = json.loads(report.read_text(encoding="utf8"))["clips"][0]
            self.assertNotIn("overlay", clip)
            self.assertNotIn("Overlay ", out.getvalue())
