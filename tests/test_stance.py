"""Synthetic ground references for the calibrated front-foot measurement."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from drs_core.contact import check_stance, position
from drs_core.creases import OFFSET
from drs_core.physics_drs import RK4DragPhysicsDRS, project_per_frame
from drs_core.refinement import refine_short
from drs_core.short_flight import estimate_flight
from drs_core.stance import stance_depth
from test_elevated import camera, generated_delivery


class StanceTests(TestCase):
    def setUp(self):
        self.cal = camera(3,pan=.00012)
        self.clock = dict(t_true=np.arange(3)/30,is_dup=np.zeros(3,bool))
        self.depth = 1.64
        self.frames,self.contact = self.scene()

    def scene(self, chalk=True, shoe=True, shift=0):
        cal = self.cal
        length = cal["pitch_length_m"]
        frames,rows = [],[]
        for i in range(3):
            xyz = [[x,length-OFFSET,0] for x in (-1.2,1.2)]
            xyz += [[.02,length-self.depth,z] for z in (0,.09,.38,.5)]
            xy = project_per_frame(np.array(xyz),np.full(len(xyz),i),cal)
            a,b,sole,ankle,hit,knee = np.rint(xy + [0,shift]).astype(int)
            img = np.full((1280,720,3),(55,98,145),np.uint8)
            if chalk:
                cv2.line(img,a,b,(200,216,230),1)
            x,y = sole
            if shoe:
                cv2.rectangle(img,(x-8,knee[1]),(x+8,y),(210,210,210),-1)
                cv2.rectangle(img,(x-8,y+1),(x+8,y+2),(24,25,29),-1)
            frames.append(img)
            rows.append(dict(frame=i,projected_pixel=hit.tolist(),shin=[knee.tolist(),ankle.tolist()]))
        return frames,dict(pad_candidate=True,nearest_frame=1,window=rows,
                           deflection=dict(time_s=.031,position_m=xyz[-2],
                                           distance_to_stumps_m=self.depth))

    def test_planted_sole_and_local_crease_correction(self):
        for shift in (0,2,-2):
            frames,contact = self.scene(shift=shift)
            result = stance_depth(contact,frames,self.cal,self.clock)
            self.assertEqual(len(result["samples"]),3)
            self.assertAlmostEqual(result["foot_from_stumps_m"],self.depth,delta=.08)
            self.assertAlmostEqual(result["foot_beyond_crease_m"],self.depth-OFFSET,delta=.08)
            self.assertTrue(all(abs(r["crease_offset_px"]-shift)<.75 for r in result["samples"]))

    def test_missing_evidence_and_ambiguous_order(self):
        for key in ("chalk","shoe"):
            frames,contact = self.scene(**{key:False})
            self.assertIsNone(stance_depth(contact,frames,self.cal,self.clock))
        base = stance_depth(self.contact,self.frames,self.cal,self.clock)
        both = stance_depth(dict(self.contact,bat_candidate=True),self.frames,self.cal,self.clock)
        self.assertGreater(both["depth_sigma_m"],base["depth_sigma_m"])
        self.assertIsNone(stance_depth(dict(self.contact,pad_candidate=False),
                                       self.frames,self.cal,self.clock))
        self.assertIsNone(stance_depth(self.contact,self.frames,dict(self.cal,motion_breaks=[1,2]),self.clock))
        self.clock["is_dup"][[0,2]] = True
        self.assertIsNone(stance_depth(self.contact,self.frames,self.cal,self.clock))

    def test_foot_moves_or_is_hidden_at_contact(self):
        self.depth = .55
        far,_ = self.scene()
        mixed = [self.frames[0],self.frames[1],far[2]]
        self.assertIsNone(stance_depth(self.contact,mixed,self.cal,self.clock))
        self.frames[1].fill(0)
        self.assertIsNone(stance_depth(self.contact,self.frames,self.cal,self.clock))

    def test_conflict_does_not_force_contact(self):
        contact = deepcopy(self.contact)
        contact["deflection"]["distance_to_stumps_m"] = 3.25
        with patch("drs_core.refinement.refine_short") as fit:
            check_stance({}, {}, contact, self.frames,self.cal,self.clock,None,None)
            fit.assert_not_called()
        self.assertEqual(contact["stance"]["status"],"conflict")

    def test_soft_constraint_preserves_observations_and_wicket_alternatives(self):
        cal,clock,first,hit,rb = generated_delivery(30)
        solver = RK4DragPhysicsDRS()
        k = int(hit*30)
        track = estimate_flight([first[j][0] for j in range(k+1)],
                                [first[j][0] for j in (k+1,k+2)],hit,rb,cal,clock,solver)
        before = deepcopy(track)
        base = refine_short(track,cal,clock,solver)
        when = clock["t_true"][k+2]+.051
        depth = solver.pitch_length_m-position(base,[when],solver)[0,1]
        stance = dict(time_s=when,target_from_stumps_m=depth-.18,depth_sigma_m=.18)
        result = refine_short(track,cal,clock,solver,stance)
        revised = solver.pitch_length_m-position(result,[when],solver)[0,1]
        self.assertLess(abs(revised-depth+.18),.18)
        self.assertGreater(abs(revised-depth+.18),.001)
        self.assertEqual(track,before)
        self.assertEqual(result["points"],track["points"])
        self.assertFalse(result["projection_review"]["eligible_for_lbw"])
        np.testing.assert_allclose(result["projection_review"]["wicket_targets_m"],
                                   base["projection_review"]["wicket_targets_m"])
        self.assertFalse(np.allclose(result["projection_review"]["path"][-1],
                                     base["projection_review"]["path"][-1]))
