"""Exercise the reviewed demos when available, otherwise use tracked deliveries."""
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from drs_core.portrait import PortraitReplay, view_at, verdict_color, DURATION, FPS


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.shots = []
        root = Path(__file__).resolve().parents[1]
        for i, sample in [(2, "review-k_8brt7p/001-new-v1/new-v1_bundle.json"),
                          (3, "review-mo7iv6ll/001-v5/v5_bundle.json")]:
            filename = root / "tests" / "samples" / f"videoplayback-{i}.json"
            if not filename.exists():
                filename = root / "output" / sample
            bundle = json.loads(filename.read_text(encoding="utf8"))
            cal = bundle["calibration"]
            image = np.full((cal["H"],cal["W"],3), 127, np.uint8)
            frames = [image] * len(cal["rvecs"])
            replay = PortraitReplay(frames,cal,bundle["timing"],bundle["drs"],360)
            self.shots.append((replay,cal))

    def test_crop_registration(self):
        for shot,cal in self.shots:
            f = shot.impact
            points = np.array([[0,0,0],[0,shot.length,0],shot.drs["r_bounce"]])
            src = cv2.projectPoints(points, np.array(cal["rvecs"][f]), np.array(cal["tvecs"][f]),
                                    np.array(cal["K"]), np.array(cal["dist"]))[0].reshape(-1,2)
            expected = np.c_[src,np.ones(len(src))] @ shot.affine.T
            np.testing.assert_allclose(shot.camera.project(points)[0],expected,atol=.01)

    def test_bounce_margins_do_not_add_a_replay_overlay(self):
        for shot, cal in self.shots:
            line = shot.review.cards["pitching"]
            drs = dict(shot.drs, bounce_review=dict(line=line, margin_xy_m=[.25, 1.5]))
            replay = PortraitReplay(shot.frames, cal, dict(nominal_fps=shot.fps), drs, min(shot.w,shot.h))
            for sec in (4.5, 10.5):
                np.testing.assert_array_equal(replay.draw(sec), shot.draw(sec))

    def test_visible_geometry(self):
        for shot,_ in self.shots:
            points = np.vstack([*shot.curves,[0.,0.,0.],[0.,shot.length,0.]])
            for frame in range(FPS*DURATION):
                t = frame/FPS
                cam = view_at(t,shot.camera,shot.length,shot.w,shot.h,
                              shot.drs["bounce_dist_from_stumps_m"],shot.side_target,shot.side_radius)
                self.assertTrue((cam.project(points)[1] > 0).all())
                for key in ["r_bounce","r_impact","r_stumps"]:
                    xy,_ = cam.project(shot.drs[key])
                    if 5.05 <= t <= 12.15:
                        self.assertTrue(0 <= xy[0] < shot.w and 0 <= xy[1] < shot.h)

    def test_reveals(self):
        for shot,cal in self.shots:
            raw = shot.draw(.5)
            landscape = cal["W"]>cal["H"]
            self.assertEqual(raw.shape,(360,640,3) if landscape else (640,360,3))
            np.testing.assert_allclose(shot.affine,[[shot.w/cal["W"],0,0],[0,shot.h/cal["H"],0]])
            self.assertTrue((raw == 127).all())
            for n,t in enumerate((2.37,2.75,3.35,3.95,4.55)):
                img = shot.draw(t)
                for j in range(4):
                    x = (75,210,430,565)[j] if landscape else 35
                    y = 30 if landscape else round((.066+.083*(3-j)+.046)*shot.h)
                    self.assertEqual(bool(np.any(img[y,x] != 127)), j < n)

    def test_call_colors(self):
        self.assertNotEqual(verdict_color("pitching","OUTSIDE OFF"),verdict_color("impact","OUTSIDE OFF"))
        self.assertEqual(verdict_color("wickets","UMPIRE'S CALL"),verdict_color("decision","UMPIRE'S CALL"))


if __name__ == "__main__":
    unittest.main()
