"""Exercise the full search and refit with known camera and ball positions."""
import unittest
from types import SimpleNamespace
import cv2
import numpy as np

from drs_core.physics_drs import RK4DragPhysicsDRS, integrate_rk4_drag, find_bounce_rk4
from drs_core.recovery import retry_joint


def bright_test(frames_per_second):
    # Analytic camera and rendered dots replace proprietary weights in this test.
    class Detector:
        def predict(self, image, **kwargs):
            rows, cols = np.nonzero(image[:,:,0] > 200)
            if not rows.size:
                return [SimpleNamespace(boxes=None)]
            box = np.array([[cols.mean(), rows.mean(), np.ptp(cols)+1, np.ptp(rows)+1]])
            def tensor(array):
                return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: array))
            return [SimpleNamespace(boxes=SimpleNamespace(xywh=tensor(box), conf=tensor(np.array([.7]))))]

    solver = RK4DragPhysicsDRS()
    n = frames_per_second
    times = np.arange(n)/n
    timing = dict(t_true=times, effective_fps=n, is_dup=np.zeros(n,bool))
    rv = np.array([np.pi/2,0.,0.])
    tv = np.array([0.,2.,5.])
    K = np.array([[980.,0.,240.],[0.,980.,210.],[0.,0.,1.]])
    cal = dict(rvecs=np.tile(rv,(n,1)), tvecs=np.tile(tv,(n,1)), K=K,dist=np.zeros(4),
               valid_pose=np.ones(n,bool), W=480,H=480,frame_motion=[np.eye(2,3)]*n)
    r = np.array([0.,1.5,2.])
    v = np.array([.1,26.,-1.4])
    tb,rb,vb = find_bounce_rk4(r,v)
    v1 = np.array([.09,vb[1]*.86,-vb[2]*.56])
    pre = dict(f0=0,t0_abs=0.,r0=r,v0=v,a_swing_x=0.,t_bounce_abs=tb,t_bounce_rel=tb,
               r_bounce=rb,v_at_bounce=vb)
    frames = [np.zeros((480,480,3),np.uint8) for _ in times]
    first = {}
    for i,t in enumerate(times):
        origin,velocity,dt = (r,v,t) if t <= tb else (rb,v1,t-tb)
        xyz = integrate_rk4_drag(origin,velocity,np.array([dt]))[0]
        x,y = cv2.projectPoints(xyz,rv,tv,K,None)[0].ravel()
        if t <= tb:
            first[i] = [dict(frame=i,u=x,v=y,conf=.8,sigma=1.,source="winA")]
        elif xyz[0,1] < 18.6:
            cv2.circle(frames[i],(round(x),round(y)),2,(255,255,255),-1)
    report = {}
    detector = SimpleNamespace(ball_model=Detector(), classes=None)
    fit = retry_joint(frames,cal,timing,pre,first,detector,solver,None,"auto",report,lambda a,b: [])
    return report,fit


class SyntheticTests(unittest.TestCase):
    def test_flight_at_two_frame_rates(self):
        for fps in (30,60):
            with self.subTest(fps=fps):
                report,fit = bright_test(fps)
                self.assertIn("0 post",report["initial_failure"])
                self.assertGreaterEqual(len(report["recovered_frames"]),3)
                self.assertTrue(fit["post_bounce_tracked"])
                self.assertLess(fit["rmse_px"],1.)
                self.assertLess(abs(fit["r_bounce"][1]-14.335),.20)
