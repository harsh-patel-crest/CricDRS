"""Synthetic tracks for the independent, video-only keeper review."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.caught_behind import approaches, assess, ball_windows, detect_ball, pair, review, spots
from drs_core.caught_edge import analyse, bat_zoom, deflection
from drs_core.caught_replay import render, screen, views, zoom_strength
from drs_core.zoom_renderer import Magnifier


LAYOUT = [100, 290, 160, 100, 200, 100]


def sample(i, ball_y, wrist_y, x=100):
    return dict(frame=i, body=[100, 200], wrists=[[x-6,wrist_y],[x+6,wrist_y]],
                balls=[[x, ball_y, .8]])


def take():
    rows = [sample(i, 170-10*i, 120) for i in range(5)]
    for i in range(5, 32):
        y = max(102, 120-2*(i-5))
        rows.append(sample(i, y, y))
    return rows


def result(rows):
    return assess(rows, LAYOUT, 30, [(0,100,rows[0]["balls"][0][1])])


class EdgeTests(unittest.TestCase):
    @staticmethod
    def track(slope=0):
        return [dict(frame=t+6, ball=[140+slope*max(t,0), 230-14*t], shift_px=0)
                for t in range(-5,6)]

    def test_direction_change_both_sides(self):
        for slope in (-8,8):
            change = deflection(self.track(slope), 6, 300, 30)
            self.assertEqual(change["status"], "direction_change")
            self.assertGreater(change["angle_deg"]*slope, 0)
            self.assertAlmostEqual(change["deviation_px"], 40)

    def test_speed_change_alone(self):
        rows = self.track()
        for row in rows[6:]:
            row["ball"][1] = 230-9*(row["frame"]-6)
        self.assertEqual(deflection(rows, 6, 300, 30)["status"], "no_clear_change")

    def test_curvature_and_jitter(self):
        for offset in (lambda t: .5*t*t, lambda t: 10*(t%2)):
            rows = self.track()
            for row in rows:
                row["ball"][0] += offset(row["frame"]-6)
            self.assertEqual(deflection(rows, 6, 300, 30)["status"], "inconclusive")

    def test_patch_only_and_repeated_positions_cannot_establish_departure(self):
        rows = self.track(8)
        for row in rows[7:]:
            row["patch_candidate"] = row.pop("ball")
        result = deflection(rows, 6, 300, 30)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["departing_frames"], [7])
        for row in rows[7:]:
            row["ball"] = rows[6]["ball"]
        self.assertEqual(deflection(rows, 6, 300, 30)["status"], "inconclusive")

    def test_moving_camera_or_gap(self):
        for shift in (None, 10):
            rows = self.track(8)
            rows[7]["shift_px"] = shift
            self.assertEqual(deflection(rows, 6, 300, 30)["status"], "inconclusive")
        rows = self.track(8)
        del rows[6:8]
        self.assertEqual(deflection(rows, 6, 300, 30)["status"], "inconclusive")

    def test_pad_ambiguity_and_advisory_evidence(self):
        rows = self.track(8)
        path = [(r["frame"], *r["ball"]) for r in rows[:6]]
        layout = [140,360,300,140,150,180]
        for pad, blade, expected in ((True,True,"possible_pad_contact"),
                                     (False,True,"possible_edge"),
                                     (None,None,"unattributed_deflection")):
            rows[5].update(wrist=[140,182], pad_near=pad, blade_near=blade)
            with patch("drs_core.caught_edge._measure", return_value=rows):
                info = analyse([], layout, path, 30, None, None)
            self.assertEqual(info["visual_edge"]["assessment"], expected)
            self.assertNotIn("decision", info)

    def test_lens_follows_delivery_and_leaves_keeper_unchanged(self):
        frame = np.random.default_rng(2).integers(0,256,(400,300,3),dtype=np.uint8)
        for offset in (0,40):
            path = [(20+offset,80+offset,227),(24+offset,80+offset,193)]
            rows = [dict(frame=24+offset, wrist=[80+offset,168])]
            zoom = bat_zoom(rows,path,LAYOUT,30)
            self.assertEqual(zoom["frame"], 24+offset)
            self.assertEqual(zoom["center_px"][0], 80+offset)
            self.assertEqual(zoom_strength(24+offset,zoom),1)
            self.assertEqual(zoom_strength(45+offset,zoom),0)
            report = dict(layout=LAYOUT, observations=[], fps=30, bat_zoom=zoom)
            before, right = views(frame,24+offset,report)
            after, detail = views(frame,24+offset,report,Magnifier(300,400,2,.55),1.)
            self.assertEqual(right.tobytes(), detail.tobytes())
            self.assertNotEqual(before.tobytes(), after.tobytes())


class CatchTests(unittest.TestCase):
    def test_ball_window_keeps_neighbours_outside_review_interval(self):
        images = [np.full((48, 64, 3), i * 20, np.uint8) for i in range(5)]
        with patch("drs_core.caught_behind.frames", return_value=iter(enumerate(images))) as source:
            windows = list(ball_windows("clip", 1, 3))
        source.assert_called_once_with("clip", 0, 4)
        self.assertEqual([i for i, _ in windows], [1, 2, 3])
        with patch("drs_core.caught_behind.YoloDetector") as model:
            for mode, channels in [("3frame", [40, 60, 80]), ("rgb", [60, 60, 60])]:
                detect_ball(model, windows[-1][1], 32, 24, 20, mode)
                np.testing.assert_array_equal(model.predict.call_args.args[0][0, 0], channels)

    def test_split_view_orientation(self):
        report = dict(layout=LAYOUT, observations=[], fps=30)
        for w,h in [(640,360),(360,640),(480,360)]:
            frame = np.full((h,w,3),110,np.uint8)
            overview,keeper = views(frame,0,report)
            if w>h:
                self.assertEqual(overview.width+keeper.width,2*w)
                self.assertEqual(overview.height,keeper.height)
            else:
                self.assertEqual(overview.height+keeper.height,2*h)
                self.assertEqual(overview.width,keeper.width)
            result = screen(overview,keeper,(2*w,2*h))
            self.assertEqual(result.getextrema(),((110,110),)*3)

    def test_visible_settled_take(self):
        self.assertEqual(result(take())["decision"], "LIKELY CLEAN")

    def test_stationary_overlap_is_insufficient(self):
        rows = take()[:5]+[sample(i,120,120) for i in range(5,32)]
        self.assertEqual(result(rows)["decision"], "INCONCLUSIVE")

    def test_occlusion_does_not_count_as_control(self):
        rows = take()
        for row in rows[5:14]:
            row["balls"] = []
        r = result(rows)
        self.assertEqual(r["decision"], "INCONCLUSIVE")
        self.assertLess(r["ball_track"][-1][0], 5)

    def test_short_tail(self):
        self.assertEqual(result(take()[:12])["decision"], "INCONCLUSIVE")

    def test_missing_or_conflicting_evidence(self):
        for key, replacement in (("wrists", []), ("body", None),
                                 ("balls", [[100,102,.8], [100,110,.7]])):
            rows = take()
            for row in rows[8:23]:
                row[key] = replacement
            self.assertEqual(result(rows)["decision"], "INCONCLUSIVE")

    def test_pre_take_bounce(self):
        rows = [sample(i,y,100) for i,y in enumerate([150,162,175,188,200,190,181,173])]
        self.assertEqual(result(rows)["decision"], "LIKELY GROUNDED")

    def test_low_take_with_hands_near_ground(self):
        rows = [sample(i,y, min(y+10,195)) for i,y in enumerate([150,162,175,188,200,190,181,173])]
        self.assertEqual(result(rows)["decision"], "INCONCLUSIVE")

    def test_spill_and_rebound(self):
        rows = take()[:6]
        rows.extend(sample(i,y,120) for i,y in enumerate([130,145,163,181,200,191,180],6))
        self.assertEqual(result(rows)["decision"], "POSSIBLE DROP")

    def test_ball_polarity_and_static_clutter(self):
        plain = np.full((100,100), 128, np.uint8)
        for intensity in (0,255):
            frame = plain.copy()
            cv2.circle(frame, (50,50), 4, intensity, -1)
            self.assertTrue(list(spots(frame, plain, plain)))
            self.assertFalse(list(spots(frame, frame, frame)))

    def test_delivery_candidate(self):
        path = [(i, 100, 320-14*i) for i in range(8)]
        self.assertEqual(approaches(path, LAYOUT, 30), [path])
        self.assertFalse(approaches([(i,100,320) for i in range(8)], LAYOUT, 30))

    def test_unidentified_keeper(self):
        self.assertIsNone(pair([(100,290,160,[])], 200, 400))

    def test_silent_portrait_clip(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            src = folder/"portrait.avi"
            out = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (200,400))
            for i in range(40):
                out.write(np.full((400,200,3), i*5, np.uint8))
            out.release()
            with patch("drs_core.caught_behind.YoloDetector"), patch(
                    "drs_core.caught_behind.locate", return_value=None):
                self.assertEqual(review(src, folder, "cpu")["status"], "unavailable")
            r = dict(result(take()), fps=30, window=[0,30], layout=LAYOUT,
                     observations=take(), approach_frame=4)
            render(src, r, folder)
            self.assertTrue((folder/"keeper_sequence.png").is_file())
            cap = cv2.VideoCapture(str(folder/"caught_replay.mp4"))
            try:
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 124)
                ok, first = cap.read()
                self.assertTrue(ok)
                self.assertEqual(first.shape,(1440,720,3))
                # The all-black source must fill both views, including edges and seam.
                self.assertLessEqual(int(first.max()), 3)
            finally:
                cap.release()
