"""The delivery-stride cue must never be treated as measured shoe contact."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

from drs_core.noball import analyze, tracks
from drs_core.noball_replay import render, timeline
from drs_core.noball_stride import find_stride


def sequence(left=False, lift=True):
    rows = {}
    for i in range(15):
        k = np.ones((17,3))
        k[5:7,:2] = 195,90
        k[11:13,:2] = 195,165
        k[10,:2] = 205,5 if i==8 else 150
        k[9,:2] = 145,168
        k[15,:2] = 150,222 if i<5 else 252
        k[16,:2] = 204,252-20*max(0,i-8) if lift else 252
        if left:
            k[[9,10,15,16]] = k[[10,9,16,15]]
        rows[i] = [k]
    return rows


class StrideTests(unittest.TestCase):
    def paths(self, rows):
        return tracks(rows,list(rows),(320,400,3))

    def test_both_arms_and_source_time(self):
        for left in (True,False):
            rows = {2*i:v for i,v in sequence(left).items()}
            event = find_stride(self.paths(rows),60)
            self.assertEqual(event["candidate_frame"],10)
            self.assertEqual(event["wrist_peak_frame"],16)
            self.assertEqual(event["front_foot"],"right" if left else "left")
            self.assertIn(event["candidate_frame"],rows)
            self.assertIn(event["window"][0],rows)

    def test_missing_lift_or_ambiguous_person(self):
        self.assertIsNone(find_stride(self.paths(sequence(lift=False)),30))
        self.assertIsNone(find_stride(self.paths(sequence())*2,30))
        rows = sequence()
        rows[8][0][10,2] = .2
        self.assertIsNone(find_stride(self.paths(rows),30))

    def test_camera_break_and_wicket_distance(self):
        paths = self.paths(sequence())
        refs = {i:dict(origin=[200.,250.],slope=0.,segment=0) for i in range(15)}
        rear = dict(by_frame=refs)
        self.assertIsNotNone(find_stride(paths,30,rear))
        refs[8]["segment"] = 1
        self.assertIsNone(find_stride(paths,30,rear))
        refs[8]["segment"] = 0
        refs[5]["origin"] = [200.,80.]
        self.assertIsNone(find_stride(paths,30,rear))

    def test_preview_does_not_supply_a_landing_or_verdict(self):
        rows = sequence()
        frames = [np.full((320,400,3),110,np.uint8) for _ in rows]
        review = analyze(frames,list(rows),rows,None,30)
        stride = review["stride"]
        detail = {i for phase,i in timeline(list(rows),stride["candidate_frame"],stride["window"])
                  if phase=="STEP THROUGH"}
        self.assertTrue(set(stride["window"])<=detail)
        with TemporaryDirectory() as tmp:
            replay = render(frames,list(rows),review,Path(tmp),"stride",360)
            self.assertEqual(replay["kind"],"stride")
            self.assertEqual((replay["width"],replay["height"]),(450,360))
            self.assertEqual(cv.imread(replay["freeze"]).shape,(360,450,3))
        self.assertIsNone(review["frame"])
        self.assertIsNone(review["decision"])
        self.assertNotIn("landing_window",review)
        self.assertEqual(review["status"],"unavailable")
