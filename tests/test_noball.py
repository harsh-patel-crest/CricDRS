"""Front-foot evidence checks and an optional local clip regression."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from drs_core.noball import analyze, classify, decode, exit_code, ground_motion, rear_plant, review_clip, tracks
from drs_core.noball_geometry import measure, paint, shoe
from drs_core.noball_replay import panel, picture_bounds, timeline


def delivery(direction=-1, line=223):
    frames, rows = [], {}
    for i in range(5):
        k = np.zeros((17,3))
        k[:,2] = .96
        hip = 308-18*i
        k[5:7,:2] = hip,100
        k[11:13,:2] = hip,180
        k[9,:2] = hip-50,80+20*i
        k[15,:2] = (250,213) if i == 0 else [(220,230),(188,248),(160,265),(156,266)][i-1]
        k[16,:2] = 323,264
        img = np.full((420,480,3),70,np.uint8)
        if line:
            cv.line(img,(line,66),(line,397),(255,255,255),4)
        x,y = k[15,:2].astype(int)
        cv.rectangle(img,(x-32,y+4),(x+8,y+20),(219,219,219),-1)
        if direction == 1:
            k[:,0] = 479-k[:,0]
            img = cv.flip(img,1)
        frames.append(img)
        rows[i] = [k]
    return frames, list(rows), rows


class NoBallTests(unittest.TestCase):
    def test_optional_auto_calibration_model(self):
        frames, indices, rows = delivery()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"yolov8n-pose.pt").touch()
            clip = folder/"clip.mp4"
            clip.touch()
            for custom in (None, folder/"custom.tflite"):
                args = SimpleNamespace(model_dir=folder, cal_model=custom, device="cpu",
                                       pitch_length=20.1168, check=True)
                with self.subTest(custom=custom), \
                        patch("drs_core.noball.decode", return_value=(frames, indices, 30)), \
                        patch("drs_core.noball.rear_reference", return_value=None) as rear, \
                        patch("drs_core.noball.YoloDetector") as detector:
                    prediction = detector.return_value.predict.return_value[0]
                    prediction.keypoints.data.cpu.return_value.numpy.side_effect = list(rows.values())
                    result = review_clip(clip, folder, "delivery", args)
                    self.assertNotIn("error", result)
                    self.assertEqual(result["reviews"]["noball"]["decision"], "NO BALL")
                    self.assertEqual(rear.call_args.args[1], custom or folder/"calibration.tflite")

    def test_replay_fills_both_panes_without_padding(self):
        review = dict(ankle=[220,120], torso_px=35, camera="side_on", direction=-1,
                      observations=[], decision="FAIR FRONT FOOT")
        for h,w in [(240,420),(420,240)]:
            frame = np.zeros((h,w,3),np.uint8)
            frame[20:-20,15:-15] = (65,135,82)
            bounds = picture_bounds([frame])
            self.assertEqual(bounds,(15,20,w-15,h-20))
            for phase in ("APPROACH","STEP THROUGH","LANDING"):
                image = panel(frame,review,phase,10,360,bounds)
                self.assertEqual(image.shape,(360,630,3) if w>h else (630,360,3))
                for edge in (image[0],image[-1],image[:,0],image[:,-1],image[180]):
                    self.assertTrue(np.all(edge == (65,135,82)))

    def test_both_directions_and_crease_missing(self):
        for direction in (-1,1):
            for line,call in [(223,"NO BALL"),(104,"FAIR FRONT FOOT"),(None,None)]:
                with self.subTest(line=line, direction=direction):
                    frames,ix,rows = delivery(direction,line)
                    review = analyze(frames,ix,rows,None,30)
                    self.assertEqual(review["frame"],3)
                    self.assertEqual(review["direction"],direction)
                    self.assertEqual(review["decision"],call,review)
                    self.assertEqual(exit_code(dict(reviews={"noball":review})),0 if call else 2)
                    self.assertEqual(panel(frames[3],review,"LANDING",3,360).shape,(360,412,3))

    def test_conflicting_or_uncertain_observations(self):
        over, fair = dict(range_px=[-12,-1]), dict(range_px=[3,6])
        for obs in [[over], [over,fair], [over,dict(range_px=[-3,0])], []]:
            self.assertIsNone(classify(obs))

    def test_correct_paint_edge_and_raised_heel_allowance(self):
        pixels = np.array([[110,10],[117,11],[115,12]])
        line = dict(centre=100.,width=8.,slope=0.,base=10.)
        self.assertEqual(measure(pixels,line,-1,60)["margin_px"],13)
        self.assertEqual(measure(pixels,line,1,60)["margin_px"],-14)
        rear = measure(pixels[:,::-1],dict(line,centre=125.),-1,60,dict(lift=20))
        self.assertLess(rear["margin_px"],0)
        self.assertGreater(rear["range_px"][1],0)

    def test_no_pose_or_multiple_bowlers(self):
        frames,ix,rows = delivery()
        for data in [{i:[] for i in ix},{i:2*rows[i] for i in ix}]:
            review = analyze(frames,ix,data,None,30)
            self.assertIsNone(review["decision"])
            self.assertIsNone(review["frame"])

    def test_cropped_shoe_and_missing_paint(self):
        img = np.full((300,300,3),50,np.uint8)
        cv.rectangle(img,(0,154),(28,175),(235,235,235),-1)
        self.assertIsNone(shoe(img,(23,150),80,-1))
        self.assertIsNone(paint(img,(120,150),80))

    def test_dark_shoe_next_to_paint(self):
        frame = np.full((260,330,3),(98,104,132),np.uint8)
        cv.line(frame,(152,0),(152,259),(255,255,255),7)
        cv.rectangle(frame,(167,134),(198,160),(52,45,49),-1)
        line = paint(frame,(164,130),100)
        pixels = shoe(frame,(164,130),100,1,line=line)
        self.assertIsNotNone(pixels)
        self.assertGreater(pixels[:,0].min(),160)

    def test_dark_heel_clearance_in_both_directions(self):
        for sign in (1,-1):
            with self.subTest(direction=sign):
                frame = np.full((240,320,3),105,np.uint8)
                frame[:,146:155] = 210
                x = 150 + sign*14
                ys,xs = np.mgrid[130:156,0:36]
                pixels = np.column_stack([(x+sign*xs).ravel(),ys.ravel()])
                frame[pixels[:,1],pixels[:,0]] = 38
                line = dict(centre=150.,width=9.,base=130.,slope=0.)
                prior = measure(pixels,line,sign,100)
                self.assertIsNone(classify([prior,prior]))
                visible = measure(pixels,line,sign,100,frame=frame)
                self.assertGreater(visible["verified_clearance_px"],line["width"])
                self.assertEqual(classify([visible,visible]),"NO BALL")
                # Identical shoe geometry with a covered gap or absent paint
                # must keep the original uncertainty and block the call.
                for bad in ("obscured","missing","one_row","low_contrast"):
                    damaged = frame.copy()
                    gap = 150+sign*np.arange(5,14)
                    if bad == "missing":
                        damaged[:,146:155] = 105
                    elif bad == "low_contrast":
                        damaged[:,gap] = 56
                    else:
                        damaged[131 if bad == "one_row" else 130:,gap] = 38
                    ambiguous = measure(pixels,line,sign,100,frame=damaged)
                    self.assertEqual(ambiguous["range_px"],prior["range_px"],bad)
                    self.assertIsNone(classify([visible,ambiguous]),bad)
                for slope in (.5,-.5):
                    tilted = measure(pixels,dict(line,slope=slope),sign,100,frame=frame)
                    self.assertIsNone(tilted["verified_clearance_px"])

    def test_panning_dark_shoe_sample(self):
        root = Path(__file__).resolve().parents[1]
        clip = root/"samples"/"frontfoot-noball-v3.mp4"
        models = root/"downloads"
        if not clip.exists() or not (models/"yolov8n-pose.pt").exists():
            self.skipTest("Local delivery or pose model unavailable")
        args = SimpleNamespace(model_dir=models, device="cpu", pitch_length=20.1168, check=True)
        with TemporaryDirectory() as tmp:
            result = review_clip(clip, Path(tmp), "delivery", args)
        self.assertNotIn("error",result)
        review = result["reviews"]["noball"]
        self.assertEqual(review["decision"],"NO BALL",review)
        self.assertEqual(review["front_foot"],"left")
        self.assertEqual(review["landing_window"],[20,21])
        for obs in review["observations"]:
            self.assertGreater(obs["verified_clearance_px"],0)
            self.assertLess(obs["range_px"][1],0)

    def test_background_pan_is_separate_from_bowler(self):
        frames,ix,rows = delivery()
        pose = tracks(rows,ix,frames[0].shape)[0][0]
        rng = np.random.default_rng(27)
        before = rng.integers(35,185,size=frames[0].shape,dtype=np.uint8)
        after = cv.warpAffine(before,np.float32([[1,0,-13],[0,1,6]]),(480,420))
        np.testing.assert_allclose(ground_motion(before,after,pose),[-13,6],atol=1)

    def test_rear_requires_release_and_trailing_foot_lift(self):
        frames,ix,rows = delivery()
        rows[5] = [rows[4][0].copy()]
        rows[6] = [rows[4][0].copy()]
        for i,(k,) in rows.items():
            k[11:13,1] = 210-6*i
            k[5:7,1] = 130-6*i
            k[10,:2] = 280,10 if i==4 else 135
            k[16,1] = 200 if i>=5 else 272
        path = tracks(rows,list(rows),frames[0].shape)[0]
        ref = dict(origin=[300.,275.])
        pair,foot,sign = rear_plant(path,ref,30)
        self.assertEqual((pair[0].index,foot,sign),(3,15,-1))
        # In the rear view the heel is the bottom of the shoe in the
        # image. Greater y points back towards the bowling end.
        for line,call in [(250,"FAIR FRONT FOOT"), (285,None), (320,"NO BALL")]:
            rear = dict(origin=[300.,line],wicket=[300.,380.],slope=0.,lift=16.)
            images = []
            for (k,) in rows.values():
                frame = np.full_like(frames[0],60)
                cv.line(frame,(20,line),(450,line),(235,235,235),3)
                x,y = k[15,:2].astype(int)
                cv.rectangle(frame,(x-10,y+2),(x+10,y+20),(240,240,240),-1)
                images.append(frame)
            review = analyze(images,list(rows),rows,rear,30)
            self.assertEqual(review["camera"],"behind_bowler")
            self.assertEqual(review["decision"],call,review)
        rows[4][0][10,2] = .1
        self.assertIsNone(rear_plant(path,ref,30))

    def test_rear_uses_paint_and_rejects_bowling_line(self):
        frame = np.zeros((340,480,3),np.uint8)
        ref = dict(slope=0.,origin=[240,240],wicket=[240,270])
        cv.line(frame,(5,270),(470,270),(200,200,200),3)
        self.assertIsNone(paint(frame,(240,180),110,ref))
        cv.line(frame,(5,240),(470,240),(200,200,200),3)
        self.assertAlmostEqual(paint(frame,(240,180),110,ref)["centre"],240,delta=1)

    def test_repeated_exposures_preserve_source_indices(self):
        frames,_,_ = delivery()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"steps.avi"
            writer = cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*"MJPG"),30,(480,420))
            for frame in frames:
                for _ in range(3):
                    writer.write(frame)
            writer.release()
            decoded,indices,_ = decode(path)
        self.assertEqual(len(decoded),15)
        self.assertEqual(indices,[0,3,6,9,12])
        seq = list(timeline(indices,9))
        self.assertEqual(seq[-1],("LANDING",9))
        self.assertTrue(all(i in indices for _,i in seq))
