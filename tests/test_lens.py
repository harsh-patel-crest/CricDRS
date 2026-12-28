"""Known distortion, no-op behavior and source-space zoom registration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from drs_core.lens import estimate, profile, rectify, source_pixels


def field(k):
    frame = np.full((720,1280,3), 65, np.uint8)
    for a,b in [((90,95),(1190,95)), ((90,630),(1190,630)),
                ((100,130),(100,590)), ((1180,130),(1180,590))]:
        projected = source_pixels(np.linspace(a,b,800),dict(model="division",k=k),1280,720)
        cv2.polylines(frame,[np.rint(projected).astype(np.int32)],False,(235,)*3,3,cv2.LINE_AA)
    return frame


class LensTests(unittest.TestCase):
    def test_straight_or_insufficient_evidence(self):
        frames = [field(0)]*5
        self.assertIsNone(profile("auto",frames))
        self.assertIsNone(estimate([field(-.25)]))
        self.assertIs(rectify(frames,profile("off",frames)),frames)

    def test_barrel_and_inverse_map(self):
        sample = field(-.25)
        model = estimate([sample]*5)
        self.assertIsNotNone(model)
        self.assertAlmostEqual(model["k"],-.25,delta=.06)
        corrected = rectify([sample],model)[0]
        rows = [np.argmax(corrected[60:140,x,0]) for x in range(140,1150,20)]
        self.assertLess(np.std(rows),3.)
        xy = np.array([[200.,150.],[640.,360.],[1000.,550.]])
        delta = source_pixels(xy,model,1280,720) - [640.,360.]
        r2 = (delta**2).sum(axis=1,keepdims=True)/(640**2+360**2)
        np.testing.assert_allclose(delta/(1+model["k"]*r2)+[640.,360.],xy)

    def test_profile_and_registration(self):
        frames = [np.zeros((120,160,3),np.uint8)]
        K = np.array([[120.,0,76],[0,125.,61],[0,0,1.]])
        for kind, coeff in [("fisheye",[-.1,.01,0.,0.]),("pinhole",[-.18,.02,.001,0.,0.])]:
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"profile.json"
                data = dict(model=kind, K=K.tolist(), D=coeff, size=[160,120])
                path.write_text(json.dumps(data))
                lens = profile(str(path),frames)
                yy,xx = np.mgrid[:120,:160]
                uv = source_pixels(np.stack((xx,yy),axis=-1),lens,160,120)
                new = np.array([[120.,0,80.],[0,120.,60.],[0,0,1.]])
                module = cv2.fisheye if kind=="fisheye" else cv2
                x,y = module.initUndistortRectifyMap(K,np.array(coeff),np.eye(3),new,(160,120),cv2.CV_32FC1)
                np.testing.assert_allclose(uv,np.stack((x,y),axis=-1),atol=1.e-4)
                for invalid in [dict(size=[100,100]), dict(D=[0.]), dict(K=np.eye(2).tolist())]:
                    path.write_text(json.dumps({**data,**invalid}))
                    with self.assertRaises(ValueError):
                        profile(str(path),frames)

