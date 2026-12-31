"""Temporal safeguards for front-foot review in the umpire view."""
import unittest

import numpy as np

from drs_core.noball import Pose, analyze
from drs_core.noball_camera import corroborated_paint
from drs_core.noball_contact import contact_evidence, entering_sole


def scene():
    frames = [np.full((320,480,3),80,np.uint8) for _ in range(10)]
    refs = {i:dict(origin=[240.,190.],wicket=[240.,290.],scale=150.,slope=0.,
                   reliable=True,segment=0,gap_px=100.,error_px=1.) for i in range(10)}
    return frames,dict(by_frame=refs)


class PhaseSixTests(unittest.TestCase):
    def test_consistent_offset_and_conflict(self):
        frames,rear = scene()
        def check():
            return corroborated_paint(frames,list(range(10)),rear,[3,4],100.,30)
        for f in frames:
            f[198:201] = 230
            f[191:202,70:110] = 255
        line = check()[3]
        self.assertEqual(line["source"],"paint_tracked")
        self.assertAlmostEqual(line["width"],3)
        self.assertAlmostEqual(line["residual_px"],10.5,delta=.5)
        rear["by_frame"][2]["segment"]=1
        rear["by_frame"][5]["reliable"]=False
        self.assertFalse(check())
        frames,rear = scene()
        for f in frames:
            f[204:207] = 230
        self.assertFalse(check())
        frames,rear = scene()
        for i,f in enumerate(frames):
            y = 185 if i%2 else 198
            f[y:y+3] = 230
        self.assertFalse(check())
        frames,rear = scene()
        for f in frames:
            f[198:201,:220] = 230
        self.assertFalse(check())
        frames,rear = scene()
        for f in frames:
            f[180:183] = 240
            f[198:201] = 230
        self.assertFalse(check())

    def test_partial_entry_needs_descent_and_sustained_contact(self):
        frames,rear = scene()
        path = []
        for i,y in enumerate([150,162,174,186,198,210,210,210,210,210]):
            frames[i][y-10:y+1,54:72]=235
            if i>=7:
                k=np.ones((17,3))
                k[15,:2],k[16,:2]=(60,190),(15,160)
                path.append(Pose(i,k,np.array([45,100]),100.))
        def detect():
            return entering_sole(path,2,15,frames,list(range(10)),rear,60)
        result=detect()
        self.assertEqual(result["candidate_frame"],5)
        self.assertNotIn("decision",result)
        self.assertEqual(result["cue"],"sole_descent")
        frames[7][:]=80
        self.assertIsNone(detect())
        frames[:]=[frames[5]]*10
        self.assertIsNone(detect())

    def test_rotating_sole_with_quiet_heel(self):
        frames,rear=scene()
        k=np.ones((17,3))
        pair=[Pose(i,k,np.zeros(2),100.) for i in (0,1)]
        y,x=np.indices((25,50))
        def mask(drop):
            return np.column_stack((x.ravel()+80,(y+190-(x<20)*drop).ravel()))
        def evidence(drop):
            return contact_evidence(pair,pair,15,frames,rear,[0,1],30,[mask(drop),mask(0)])
        self.assertTrue(evidence(0)["stable"])
        self.assertFalse(evidence(11)["stable"])

    def test_short_arc_requires_elbow_and_is_preview_only(self):
        frames,_=scene()
        rows={}
        for i in range(10):
            k=np.ones((17,3))
            k[5:7,:2],k[11:13,:2]=(180,100),(180,180)
            k[7:11,:2]=(180,145)
            if i==6:
                k[8,:2],k[10,:2]=(210,68),(209,40)
            k[15,:2]=(164,200 if i<3 else 244)
            k[16,:2]=(209,244 if i<7 else 203)
            rows[i]=[k]
        def run():
            return analyze(frames,list(rows),rows,None,30)
        result=run()
        self.assertEqual(result["stride"]["cue"],"elbow_wrist_arc")
        self.assertIsNone(result["frame"])
        self.assertIsNone(result["decision"])
        rows[6][0][8,2]=.2
        self.assertNotIn("stride",run())
        # A clip beginning mid follow-through may contain another high
        # arm swing and a large final separation, but no preceding lift.
        rows[6][0][8,2]=1.
        for i in range(3):
            rows[i][0][15,1]=228
        self.assertNotIn("stride",run())

    def test_trimmed_crossing_never_promotes_late_ankle_stop(self):
        frames, rear = scene()
        rear["summary"] = {"reliable_frames":len(frames)}
        rows = {}
        for i in range(10):
            k = np.ones((17,3))
            k[5:7,:2],k[11:13,:2]=(110,120-5*i),(110,200-5*i)
            k[9,:2],k[10,:2]=(80,130),(150,0 if i==6 else 125)
            k[15,:2]=(max(110,200-15*i),184 if i<5 else 197)
            k[16,:2]=(200-15*i,192) if i<5 else (150,145 if i>6 else 192)
            if i>=6:
                frames[i][198:216,100:121]=240
            rows[i]=[k]
        for start in (0,1):
            part={i-start:row for i,row in rows.items() if i>=start}
            result=analyze(frames[start:],list(part),part,rear,30)
            self.assertEqual(result["stride"]["candidate_frame"]+start,3)
            self.assertIsNone(result["decision"])
            self.assertIsNone(result["frame"])
            self.assertIn("overlap",result["reasons"][0])

    def test_ankle_speed_accounts_for_pan_and_held_images(self):
        frames,rear=scene()
        path=[]
        for i,x in [(0,70),(2,90),(4,110),(5,111)]:
            rear["by_frame"][i]["origin"][0]+=2*i
            k=np.ones((17,3))
            k[15,:2]=(x+2*i,190)
            k[16,:2]=(160,200)
            path.append(Pose(i,k,np.zeros(2),100.))
        y,x=np.indices((18,20))
        masks=[np.column_stack((x.ravel()+100+2*i,y.ravel()+190)) for i in (4,5)]
        evidence=contact_evidence(path[2:],path,15,frames,rear,[0,2,4,5],60,masks)
        self.assertTrue(evidence["ankle_braking"])
        np.testing.assert_allclose(evidence["ankle_speed_px_per_frame"],[10.,1.])
