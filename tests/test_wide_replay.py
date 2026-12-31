"""Wide replay checks independent of the detector weights."""
from copy import deepcopy
from dataclasses import asdict
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.creases import OFFSET
from drs_core.delivery_evidence import DeliveryEvidence, Passage
from drs_core.metrology import BALL_RADIUS_M
from drs_core.reviews import ReviewFacts
from drs_core.wide import WideOptions, wide
from drs_core.wide_replay import WideReplay, save_wide_replay
from test_elevated import camera


class WideReplayTests(TestCase):
    def setUp(self):
        self.frames = [np.full((640,360,3),45,np.uint8)]*30
        self.cal = camera(30)
        self.cal["K"][:2] *= .5
        self.timing = dict(nominal_fps=30,t_true=np.arange(30)/30)
        self.d = self.cal["pitch_length_m"]-OFFSET
        self.track = dict(curves_3d=dict(
            pre_bounce=[[0.,2.,2.1],[-.85,15.,BALL_RADIUS_M]],
            post_to_impact=[[-.85,15.,BALL_RADIUS_M],[-1.,17.,.4],[-1.4,20.,.8]]),
            verdict={"decision":"NO CALL"})

    def evidence(self, x=-1.2, z=.6, hand="RHB", estimated=False, **options):
        p = Passage(23,23/30,(x,self.d,z),.09,(22,24),.18)
        ev = DeliveryEvidence(passage=p)
        facts = ReviewFacts("legal","none",hand,"beyond")
        r = wide(ev,facts,.89,options=WideOptions(**options),provisional=estimated)
        if estimated:
            r.update(passage=asdict(p),image_track=dict(
                anchor=20,pixel=[180,300],transform=[[1.,0.,0.],[0.,1.,0.]],
                observations=[dict(frame=23,pixel=[180,300])]))
        return dict(delivery_evidence=asdict(DeliveryEvidence() if estimated else ev),
                    review_inputs=asdict(facts),
                    reviews=dict(wide=r,bowled=dict(status="withheld",decision=None)))

    def shot(self, extra):
        return WideReplay(self.frames,self.cal,self.timing,extra,self.track,width=360)

    def test_orthographic_alignment_and_edge_measurement(self):
        shot = self.shot(self.evidence())
        self.assertEqual(shot.mode,"tracked_crossing")
        self.assertAlmostEqual(shot.clearance,1.2-.89-BALL_RADIUS_M)
        np.testing.assert_allclose(shot.curve[-1],shot.crossing)
        self.assertTrue(np.all(shot.curve[:,1] <= self.d))
        front,top = shot.camera(5),shot.camera(8)
        a,b = front.project([shot.crossing,(-1.2,self.d,0.)])[0]
        c,d = top.project([shot.crossing,(-1.2,self.d,0.)])[0]
        self.assertAlmostEqual(a[0],c[0])
        self.assertAlmostEqual(b[1]-a[1],.6*front.f)
        np.testing.assert_allclose(c,d)
        self.assertAlmostEqual(c[1]-top.project([0,self.d+OFFSET,0])[0][1],OFFSET*top.f)

    def test_leg_reference_mirrors_and_uncertainty_is_preserved(self):
        for sign,hand in [(1,"RHB"),(-1,"LHB")]:
            shot = self.shot(self.evidence(.72*sign,hand=hand,estimated=True))
            self.assertEqual(shot.status,"WIDE CANDIDATE")
            self.assertIsNone(shot.curve)
            self.assertAlmostEqual(shot.line,.3048*sign)
            self.assertAlmostEqual(shot.clearance,.72-.3048-BALL_RADIUS_M)
            self.assertEqual((shot.dx,shot.dz),(.09,.18))
            self.assertTrue(all(span is None for span,_ in shot.spans))
            self.assertEqual(shot.draw(3.55).shape,(640,360,3))

    def test_height_and_visible_leg_positions(self):
        shot = self.shot(self.evidence(0.,2.12,batter_height_m=1.75,
                                         shoulder_height_m=1.45,short_balls_before=0,
                                         release_legs_m=(-.1,.1),crossing_legs_m=(.05,.25)))
        self.assertAlmostEqual(shot.clearance,2.12-1.75-BALL_RADIUS_M)
        self.assertEqual(shot.status,"WIDE")
        for t in (5,8,11):
            x,y = shot.camera(t).project(shot.crossing)[0]
            # The ball must be clear of the LBW card stack and legend.
            self.assertTrue(0 < x < shot.w and 0.37*shot.h < y < 0.69*shot.h)
            self.assertEqual(shot.draw(t).shape,(640,360,3))

    def test_overlay_registers_anchor_undistorted_and_distorted_with_camera_motion(self):
        for k in (0.,.12):
            self.cal["dist"][0] = k
            extra = self.evidence(estimated=True)
            r = extra["reviews"]["wide"]
            xyz = np.array([r["passage"]["xyz_m"],[0.,self.d,0.],[0.,0.,0.]])
            # The tracking anchor, not the crossing exposure, supplies the pose.
            self.cal["tvecs"][23,0] = 2.
            affine = np.array([[1.,-.01,8.],[.01,1.,-4.]])
            projected = cv2.projectPoints(xyz,self.cal["rvecs"][20],self.cal["tvecs"][20],
                                          self.cal["K"],self.cal["dist"])[0][:,0]
            expected = projected @ affine[:,:2].T+affine[:,2]
            r["image_track"].update(pixel=expected[0].tolist(),transform=affine.tolist())
            shot = self.shot(extra)
            for zoom in (0.,.5,1.):
                view = shot._affine(zoom)
                positions = expected @ view[:,:2].T+view[:,2]
                np.testing.assert_allclose(shot.overlay_camera(zoom).project(xyz)[0],positions)
            np.testing.assert_allclose(shot.overlay_camera(1.,1.).project(xyz)[0],
                                       shot.camera(5).project(xyz)[0],atol=1e-6)

    def test_freeze_shows_overlay_on_actual_frame_and_returns_to_same_view(self):
        self.frames[23] = np.full_like(self.frames[23],101)
        shot = self.shot(self.evidence())
        overlay = shot.draw(2.7)
        self.assertGreater(np.mean(np.all(overlay==101,axis=2)),.70)
        self.assertGreater(np.count_nonzero(overlay[:,:,2].astype(int)-overlay[:,:,1]>70),20)
        np.testing.assert_array_equal(shot.draw(4.29),shot.draw(11.9))
        self.assertTrue(np.all(self.frames[23]==101))

    def test_rendering_does_not_mutate_shared_flight_or_frames(self):
        extra = self.evidence()
        original = deepcopy((extra,self.track))
        shot = self.shot(extra)
        for t in (.7,2.2,3.85,4.8,7.0,8.2,10.1,11.9):
            self.assertEqual(shot.draw(t).shape,(640,360,3))
        self.assertEqual(original,(extra,self.track))
        self.assertTrue(np.all(self.frames[0]==45))

    def test_no_crossing_means_source_only(self):
        extra = self.evidence()
        extra["reviews"]["wide"] = dict(status="unavailable",decision=None,
                                        reasons=["Camera cut"])
        shot = self.shot(extra)
        self.assertEqual(shot.mode,"source_only")
        self.assertIsNone(shot.crossing)
        self.assertEqual(shot.status,"REVIEW UNAVAILABLE")
        self.assertTrue(np.all(shot.draw(8)[:400]==45))

    def test_encoder_failure_cannot_change_other_reviews(self):
        extra = self.evidence()
        before = deepcopy(extra)
        with patch.object(WideReplay,"encode",side_effect=OSError("disk full")) as encode:
            save_wide_replay({"reviews":{"bowled":{}}},self.frames,self.cal,self.timing,".","test")
            encode.assert_not_called()
            save_wide_replay(extra,self.frames,self.cal,self.timing,".","test",self.track)
        self.assertIn("disk full",extra["reviews"]["wide"].pop("replay_error"))
        self.assertEqual(extra,before)

    def test_source_aspect_and_framing_across_modes(self):
        for w,h in [(640,360),(480,360),(360,360),(360,480),(360,640)]:
            with self.subTest(width=w,height=h):
                frame = np.full((h,w,3),45,np.uint8)
                frame[:,:10] = (20,80,170)
                frame[:,-10:] = (170,80,20)
                self.frames = [frame]*30
                self.cal["K"][:2,2] = (w/2,h/2)
                for estimated in (True,False):
                    extra = self.evidence(estimated=estimated)
                    before = deepcopy(extra)
                    shot = self.shot(extra)
                    np.testing.assert_array_equal(shot.draw(0),frame)
                    np.testing.assert_array_equal(shot.freeze,frame)
                    for t in (2.7,4,5,8,10,11.9):
                        self.assertEqual(shot.draw(t).shape,frame.shape)
                    self.assertEqual(before,extra)
                extra["reviews"]["wide"] = dict(status="unavailable",decision=None)
                shot = self.shot(extra)
                for t in (0,8):
                    image = shot.draw(t)
                    self.assertEqual(image.shape,frame.shape)
                    np.testing.assert_array_equal(image[h//2],frame[h//2])
