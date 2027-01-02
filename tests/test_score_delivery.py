from unittest import TestCase

from score_delivery import score


class DeliveryScoringTests(TestCase):
    def setUp(self):
        self.fit = dict(impact_source="last_observation", impact_frame=7, r_impact=[0., 18., .3],
                        r_bounce=[0., 14., .036], r_stumps=[.1, 20., .4])
        path = dict(source="validated_flight", bounce_frame=5,
                    points=[dict(frame=4, u=10., v=10., interpolated=False),
                            dict(frame=5, u=10., v=15., interpolated=True)])
        self.bundle = dict(video_sha256="example", tracking_result="TRACKED", drs=self.fit,
                           recovery=dict(overlay_trajectory=path, events=dict(deflection_candidate_frame=8)))

    def test_rejects_mismatched_source(self):
        with self.assertRaises(ValueError):
            score(self.bundle, dict(video_sha256="other"))

    def test_missing_flight_is_scored_as_missing_coverage(self):
        refs = dict(video_sha256="example", centres_px={"1": [10., 20.]}, bounce_frame=1)
        result = score(dict(video_sha256="example", tracking_result="UNAVAILABLE", recovery={}), refs)
        self.assertEqual(result["overlay"]["matched"], 0)
        self.assertIsNone(result["bounce_frame_delta"])
        source = dict(video_sha256="example", points=[dict(frame=1, u=10., v=20.)],
                      reviews=dict(ball=dict(status="candidate", possible_bounce_frame=1)))
        self.assertEqual(score(source, refs)["overlay"]["within_5px"], 1)
        with self.assertRaises(ValueError):
            score(source, dict(refs, centres_px={"01": [10., 20.]}))

    def test_unobserved_frames_count_against_coverage(self):
        refs = dict(video_sha256="example", centres_px={"4": [7., 6.], "5": [10., 15.], "6": [10., 12.]},
                    bounce_frame=4, bounce_xy_m=[0., 13.], wicket_xz_m=[.1, .4])
        result = score(self.bundle, refs)
        self.assertEqual(result["overlay"]["labelled"], 3)
        self.assertEqual(result["overlay"]["matched"], 1)
        self.assertEqual(result["overlay"]["median_px"], 5.)
        self.assertEqual(result["bounce_frame_delta"], 1)
        self.assertEqual(result["bounce_error_m"], 1.)
        self.assertEqual(result["wicket_error_m"], 0.)

    def test_does_not_score_a_supplied_fact_as_a_prediction(self):
        refs = dict(video_sha256="example", contact_frame=7, contact_xyz_m=[0., 18., .3])
        result = score(self.bundle, refs)
        self.assertIsNone(result["reviewed_position_error_m"])
        self.assertEqual(result["candidate_delta_frames"], 1)
        self.fit["impact_source"] = "reviewed_frame"
        result = score(self.bundle, refs)
        self.assertIsNone(result["candidate_delta_frames"])
        self.assertEqual(result["reviewed_position_error_m"], 0.)
        self.fit["measured_depth"] = dict(target_from_stumps_m=2.)
        self.assertIsNone(score(self.bundle, refs)["reviewed_position_error_m"])
