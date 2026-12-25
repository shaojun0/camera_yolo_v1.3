import unittest

import numpy as np

from qgv.evaluate import evaluate_split
from qgv.voter import qgv_metrics, qgv_votes

BASE = {
    "conf": 0.90,
    "whole_points": 3000,
    "camera_down": 20.0,
    "angle_2d": 30.0,
    "normal_angle": 30.0,
    "normal_q": 0.50,
    "reg_angle": 30.0,
    "reg_q": 0.50,
    "proj_ratio": 2.0,
    "pca_angle": 30.0,
    "pca_elong": 30.0,
}


def run(**updates):
    values = {**BASE, **updates}
    fields = {key: np.atleast_1d(np.asarray(value, dtype=float)) for key, value in values.items()}
    votes, score, alarm = qgv_votes(**fields)
    return votes, int(score[0]), bool(alarm[0])


class QGVRuleTest(unittest.TestCase):
    def test_side_veto(self):
        # 2D=-1, N=R=+1, C=+1: -4+2+2+1=1 <= 2.
        votes, score, alarm = run(
            angle_2d=30.0,
            normal_angle=50.0,
            reg_angle=50.0,
            pca_angle=50.0,
        )
        self.assertEqual((votes["2d"][0], votes["normal"][0], votes["reg"][0]), (-1, 1, 1))
        self.assertEqual(score, 1)
        self.assertFalse(alarm)

    def test_side_support_insufficient(self):
        # 2D=+1, N=R=-1, C=+1: 4-2-2+1=1 <= 2.
        votes, score, alarm = run(angle_2d=50.0, pca_angle=50.0)
        self.assertEqual(score, 1)
        self.assertFalse(alarm)

    def test_side_normal_support(self):
        # 2D=+1, N=+1, R=-1, C=-1: 4+2-2-1=3 > 2.
        _, score, alarm = run(angle_2d=50.0, normal_angle=50.0)
        self.assertEqual(score, 3)
        self.assertTrue(alarm)

    def test_side_reg_support(self):
        _, score, alarm = run(angle_2d=50.0, reg_angle=50.0)
        self.assertEqual(score, 3)
        self.assertTrue(alarm)

    def test_top_projection_dominates(self):
        # P=+1 with 2D=PC=-1: 8-4-1=3 > 2.
        _, score, alarm = run(camera_down=3.0, proj_ratio=7.0)
        self.assertEqual(score, 3)
        self.assertTrue(alarm)

    def test_top_projection_down(self):
        # P=-1 with 2D=PC=+1: -8+4+1=-3 <= 2.
        _, score, alarm = run(camera_down=3.0, proj_ratio=5.0, angle_2d=50.0, pca_angle=50.0)
        self.assertEqual(score, -3)
        self.assertFalse(alarm)

    def test_failed_quality_gate_votes_upright(self):
        # Both side gates fail, so N=R=-1 rather than abstaining.
        votes, score, alarm = run(
            angle_2d=50.0,
            normal_angle=50.0,
            normal_q=0.39,
            reg_angle=50.0,
            reg_q=0.05,
        )
        self.assertEqual((votes["normal"][0], votes["reg"][0]), (-1, -1))
        self.assertEqual(score, -1)
        self.assertFalse(alarm)

    def test_domain_abstains(self):
        votes, _, _ = run(
            camera_down=3.0,
            normal_angle=50.0,
            normal_q=0.90,
            reg_angle=50.0,
            reg_q=0.90,
        )
        self.assertEqual((votes["normal"][0], votes["reg"][0]), (0, 0))

        votes, _, _ = run(proj_ratio=100.0)
        self.assertEqual(votes["proj"][0], 0)

    def test_common_gate(self):
        votes, _, alarm = run(
            conf=0.29,
            camera_down=3.0,
            proj_ratio=7.0,
            angle_2d=50.0,
            pca_angle=50.0,
        )
        self.assertTrue(all(int(vote[0]) == 0 for vote in votes.values()))
        self.assertFalse(alarm)

        votes, _, alarm = run(whole_points=1999, camera_down=3.0, proj_ratio=7.0)
        self.assertFalse(alarm)
        self.assertEqual(votes["proj"][0], 0)

    def test_pca_elongation_and_missing_values(self):
        votes, _, _ = run(pca_elong=19.9, pca_angle=80.0)
        self.assertEqual(votes["pca"][0], 0)

        votes, _, _ = run(angle_2d=float("nan"))
        self.assertEqual(votes["2d"][0], 0)

    def test_metrics(self):
        metrics = qgv_metrics(
            alarm=np.array([True, True, True, False]),
            event=np.array([0, 1, 2, 0]),
            conf=np.array([0.9, 0.9, 0.9, 0.9]),
            fallen_gt=2,
            standing_gt=1,
        )
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 2, 1))
        self.assertEqual((metrics["stp"], metrics["sfp"], metrics["sfn"]), (0, 1, 1))
        self.assertAlmostEqual(metrics["fallen_f1"], 0.4)


class QGVReplayTest(unittest.TestCase):
    def test_v2_headline(self):
        metrics = evaluate_split("v2")
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (72, 98, 146))
        self.assertAlmostEqual(metrics["fallen_f1"], 0.3711, places=4)
        self.assertAlmostEqual(metrics["standing_f1"], 0.8047, places=4)
        self.assertEqual(metrics["alarms"], 170)

    def test_train_split(self):
        metrics = evaluate_split("train")
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (285, 376, 573))
        self.assertAlmostEqual(metrics["fallen_f1"], 0.3752, places=4)
        self.assertAlmostEqual(metrics["standing_f1"], 0.8189, places=4)


if __name__ == "__main__":
    unittest.main()
