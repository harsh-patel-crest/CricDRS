"""Zoom regression suite. Uses tiny generated frames, without detector weights."""
from pathlib import Path
import shutil
import tempfile
import unittest
import wave

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np

from drs_core.zoom_detector import Target, approach, detect, smooth
from drs_core.zoom_renderer import Clock, Magnifier, render, retime_audio, visible_after
from run_zoom import parser, run


class ZoomTests(unittest.TestCase):
    def test_clock_preserves_each_real_frame_and_holds_peak(self):
        clock = Clock(180, 60, 90)
        np.testing.assert_array_equal(np.unique(clock.indices), np.arange(180))
        self.assertEqual(np.sum(clock.indices == 90), 5)
        self.assertEqual(clock.strength[0], 0)
        self.assertEqual(clock.strength[-1], 0)
        self.assertTrue(np.all(clock.strength[clock.indices == 90] == 1))
        self.assertTrue(np.any((clock.strength > 0) & (clock.strength < 1)))

    def test_real_time_and_clip_boundaries(self):
        for f in [0, 80, 149]:
            clock = Clock(150, 30, f, speed=1.)
            np.testing.assert_array_equal(clock.indices, np.arange(150))
            self.assertEqual(clock.strength[f], 1.)

    def test_two_times_magnification_only_inside_circle(self):
        frame = np.zeros((360, 240, 3), dtype=np.uint8)
        frame[:, :, 0] = np.arange(240, dtype=np.uint8)
        lens = Magnifier(240, 360)
        np.testing.assert_array_equal(lens.draw(frame, (120, 180), 0.), frame)
        out = lens.draw(frame, (120, 180), 1.)
        self.assertEqual(out[180, 160, 0], frame[180, 140, 0])
        np.testing.assert_array_equal(out[:60], frame[:60])
        self.assertEqual(frame[180, 160, 0], 160)

    def test_clamping_in_landscape_and_portrait(self):
        for w,h in [(640,360), (360,640)]:
            frame = np.full((h, w, 3), 80, np.uint8)
            lens = Magnifier(w,h,4.,1.)
            for target in [(0.,0.), (w-1,h-1)]:
                out = lens.draw(frame, target, 1.)
                self.assertEqual(out.shape, frame.shape)
                self.assertGreaterEqual(int(out.min()), 79)
                self.assertGreater(int(out.max()), 200)

    def test_transition_preserves_one_ball(self):
        image = np.zeros((360,240,3), np.uint8)
        cv2.circle(image, (160,180), 3, (255,255,255), -1)
        zoomed = Magnifier(240,360).draw(image, (120,180), .5)
        self.assertEqual(zoomed[180,160,0], 0)
        self.assertGreater(zoomed[180,180,0], 240)

    def test_pan_shortens_zoom(self):
        points = np.tile([360,640], (50, 1))
        points[30:] = [700, 640]
        target = Target(18, points, "test")
        self.assertAlmostEqual(visible_after(target,720,1280,30,.56,2,.9), .4)

    def test_camera_smoothing_does_not_lag_linear_pan(self):
        xy = np.column_stack((np.arange(120)*3., np.full(120, 50.)))
        np.testing.assert_allclose(smooth(xy, 60)[8:-8], xy[8:-8])

    def test_reject_static_pad_or_single_detection(self):
        self.assertIsNone(approach([(i,0.,-.1,.9) for i in range(25)], np.ones(25), 30))
        self.assertIsNone(approach([(7,0.,-.3,.99)], np.ones(25), 30))

    def test_incoming_and_rebounding_ball(self):
        rows = [(i,-.1,y,.8) for i,y in enumerate(
            [-2.,-1.6,-1.2,-.8,-.4,0.,.4,.8,.55,.32,.14,.27])]
        self.assertEqual(approach(rows, np.ones(20), 30)[0], 10)

    def test_manual_does_not_need_models_or_decoding(self):
        t = detect(None, 30, 180, 320, 30, None, None, None, manual=15, center=(90,120))
        self.assertEqual(t.frame, 15)
        np.testing.assert_array_equal(t.centers[15], [90,120])

    def test_bad_options_do_not_change_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"input.mp4"
            p.write_bytes(b"original")
            for option in [["--zoom-factor","5"], ["--slow-speed","0"], ["--output",str(p)]]:
                with self.assertRaises(ValueError):
                    run(parser().parse_args(["--video",str(p)] + option))
            self.assertEqual(p.read_bytes(), b"original")

    def test_audio_pulse_follows_the_same_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/"audio.wav"
            data = np.zeros(48000, dtype="<i2")
            data[24000] = 27000
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1,2,48000,0,"NONE",""))
                wav.writeframes(data.tobytes())
            clock = Clock(30, 30, 15)
            path = retime_audio(shutil.which("ffmpeg") or get_ffmpeg_exe(), source, folder, clock)
            with wave.open(str(path), "rb") as wav:
                self.assertEqual(wav.getnframes(), round(clock.output[-1]*48000))
                samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, 2)
            self.assertLessEqual(abs(samples[:,0].argmax()-clock.output[15]*48000), 1)

    def test_force_on_blank_clip_and_real_mp4_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, output = root/"blank.mp4", root/"output.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160,240))
            for _ in range(12):
                writer.write(np.zeros((240,160,3), np.uint8))
            writer.release()
            target = detect(video,12,160,240,24,None,None,None,force=True)
            self.assertEqual(target.frame,6)
            clock = Clock(12,24,6)
            self.assertFalse(render(video, output, target,160,240,clock,2.,.9))
            cap = cv2.VideoCapture(str(output))
            try:
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), len(clock.indices))
                self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 24)
            finally:
                cap.release()
