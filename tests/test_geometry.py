import math
import unittest

import numpy as np

from inference.backend_base import Detection
from trigger.oxygen3d import OxygenTank3DStrategy
from verify3d.gravity import MoGeGravity
from verify3d.geometry import (
    decide_2d_and_cyl,
    decide_elong_switch,
    detection_features,
    estimators as M,
    judge_mask_geometry,
    point_normals,
)
from verify3d.tipping import TippingJudge


def _rotation_to(axis):
    d = M.unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = M.unit(np.cross(ref, d))
    v = M.unit(np.cross(d, u))
    return np.stack((u, v, d), axis=1)


def _make_cylinder(axis, length, radius=0.15, n_side=1500, n_cap=0,
                   noise=0.004, normal_noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    rotation = _rotation_to(axis)
    t = rng.uniform(-length / 2, length / 2, n_side)
    theta = rng.uniform(-math.pi, math.pi, n_side)
    side = np.stack(
        (radius * np.cos(theta), radius * np.sin(theta), t), axis=1
    )
    side_n = np.stack((np.cos(theta), np.sin(theta), np.zeros(n_side)), axis=1)
    points = [side]
    normals = [side_n]
    if n_cap:
        rr = np.sqrt(rng.uniform(0, 1, n_cap)) * radius
        tt = rng.uniform(0, math.tau, n_cap)
        points.append(
            np.stack(
                (rr * np.cos(tt), rr * np.sin(tt), np.full(n_cap, length / 2)),
                axis=1,
            )
        )
        normals.append(np.tile((0.0, 0.0, 1.0), (n_cap, 1)))
    points = np.vstack(points) @ rotation.T + rng.normal(0, noise, (n_side + n_cap, 3))
    normals = np.vstack(normals) @ rotation.T + rng.normal(0, normal_noise, (n_side + n_cap, 3))
    return points, normals


def _axis_error(axis_a, axis_b):
    a = M.unit(axis_a)
    b = M.unit(axis_b)
    return math.degrees(math.acos(min(abs(float(a @ b)), 1.0)))


def _rectangle_scene():
    height = width = 100
    mask = np.zeros((height, width), dtype=bool)
    mask[45:55, 20:80] = True
    valid = np.zeros((height, width), dtype=bool)
    points = np.zeros((height, width, 3), dtype=np.float64)
    ys, xs = np.nonzero(mask)
    valid[ys, xs] = True
    points[ys, xs, 0] = (xs - 50) / 100.0
    points[ys, xs, 1] = (ys - 50) / 100.0
    points[ys, xs, 2] = 1.0
    normals = np.zeros_like(points)
    return mask, points, valid, normals


class _FakeEst:
    def __init__(self, points, valid, normals, gravity, focal):
        self.points = points
        self.valid = valid
        self.normals = normals
        self.normal_valid = np.linalg.norm(normals, axis=2) > 0.5
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.focal = focal

    def ensure_normals(self):
        return self.normals, self.normal_valid


class GeometryEstimatorTests(unittest.TestCase):
    def test_pca_axis_follows_elongated_point_cloud(self):
        rng = np.random.default_rng(2)
        t = rng.uniform(-1, 1, 800)
        pts = np.stack(
            (t, 0.01 * rng.normal(size=800), 0.01 * rng.normal(size=800)),
            axis=1,
        )
        axis, elong = M.pca_axis(pts)
        self.assertLess(_axis_error(axis, (1, 0, 0)), 2.0)
        self.assertGreater(elong, 100)

    def test_normal_cylinder_recovers_side_axis(self):
        pts, normals = _make_cylinder((0.0, 0.0, 1.0), 0.6)
        fit = M.normal_cylinder_axis(
            pts, normals, n_dirs=60, n_sample=1500, top_k=2
        )
        self.assertIsNotNone(fit)
        self.assertLess(_axis_error(fit["axis"], (0, 0, 1)), 5.0)
        self.assertGreater(fit["score"], 0.5)

    def test_normal_cylinder_handles_cap_points(self):
        pts, normals = _make_cylinder(
            (0.0, 0.0, 1.0), 0.3, n_side=1500, n_cap=1500
        )
        fit = M.normal_cylinder_axis(
            pts, normals, n_dirs=60, n_sample=1500, top_k=2
        )
        self.assertIsNotNone(fit)
        self.assertLess(_axis_error(fit["axis"], (0, 0, 1)), 5.0)

    def test_minrect_axis_is_the_long_axis(self):
        mask = np.zeros((80, 100), dtype=np.uint8)
        mask[35:45, 10:90] = 1
        result = M.mask_minrect_axis_2d(mask)
        self.assertIsNotNone(result)
        self.assertLess(
            _axis_error(np.append(result["axis"], 0.0), (1, 0, 0)),
            1.0,
        )
        self.assertGreater(result["aspect"], 7.5)

    def test_point_normals_of_plane_are_parallel(self):
        height = width = 30
        points = np.zeros((height, width, 3), dtype=np.float64)
        yy, xx = np.mgrid[:height, :width]
        points[..., 0] = xx / 20.0
        points[..., 1] = yy / 20.0
        points[..., 2] = 1.0
        normals, valid = point_normals(points, np.ones((height, width), dtype=bool))
        self.assertTrue(valid[5:-5, 5:-5].all())
        self.assertGreater(
            float(np.mean(np.abs(normals[5:-5, 5:-5, 2]))), 0.99
        )


class GeometryPipelineTests(unittest.TestCase):
    def test_detection_features_has_2d_and_cluster_angles(self):
        mask, points, valid, normals = _rectangle_scene()
        features = detection_features(
            mask,
            points,
            valid,
            normals,
            gravity=(0.0, -1.0, 0.0),
            focal=100.0,
            do_mec=False,
            do_whole=True,
            do_cyl=False,
            full=False,
        )
        self.assertAlmostEqual(features["angle_2d_minrect"], 90.0, places=1)
        self.assertEqual(features["n_clusters"], 1)
        self.assertEqual(features["clusters"][0]["n_points"], 600)
        self.assertAlmostEqual(features["whole"]["n_points"], 600)
        self.assertGreater(features["aspect_2d_minrect"], 5.0)

    def test_2d_rule_and_global_guard(self):
        mask, points, valid, normals = _rectangle_scene()
        fallen = judge_mask_geometry(
            mask,
            points,
            valid,
            normals,
            gravity=(0.0, -1.0, 0.0),
            focal=100.0,
            rule="2d",
        )
        self.assertEqual(fallen["status"], "fallen")
        self.assertTrue(fallen["tipped"])

        guarded = judge_mask_geometry(
            mask,
            points,
            valid,
            normals,
            gravity=(0.0, -1.0, 0.0),
            focal=100.0,
            rule="2d",
            min_whole_points=100000,
        )
        self.assertEqual(guarded["status"], "unknown")
        self.assertFalse(guarded["tipped"])
        self.assertIn("small-sample", guarded["reason"])

    def test_2d_cyl_rule_requires_cylinder_cluster(self):
        mask, points, valid, normals = _rectangle_scene()
        result = judge_mask_geometry(
            mask,
            points,
            valid,
            normals,
            gravity=(0.0, -1.0, 0.0),
            focal=100.0,
            rule="2d_cyl",
        )
        self.assertFalse(result["tipped"])
        self.assertEqual(result["status"], "standing")

    def test_and_rule_respects_cluster_support_and_guard(self):
        det = {
            "angle_2d_minrect": 60.0,
            "clusters": [
                {
                    "n_points": 100,
                    "angle_pca": 55.0,
                    "elong_pca": 3.0,
                    "angle_cyl_norm": 50.0,
                }
            ],
            "whole": {"n_points": 1500, "angle_cyl_norm": 50.0},
        }
        self.assertTrue(decide_2d_and_cyl(det, 45.0, min_whole_points=1500))
        self.assertFalse(decide_2d_and_cyl(det, 45.0, min_whole_points=1501))

    def test_eigenvalue_switch_selects_high_ratio_branch(self):
        det = {
            "angle_2d_minrect": 60.0,
            "clusters": [
                {
                    "n_points": 100,
                    "angle_pca": 55.0,
                    "elong_pca": 3.0,
                    "angle_cyl_norm": 40.0,
                }
            ],
            "whole": {"n_points": 1500, "elong_pca": 60.0, "angle_cyl_norm": 40.0},
        }
        self.assertTrue(
            decide_elong_switch(det, 45.0, ratio_key="whole", threshold=50.0)
        )
        self.assertFalse(
            decide_elong_switch(det, 45.0, ratio_key="whole", threshold=100.0)
        )


class GeometryIntegrationTests(unittest.TestCase):
    def test_lazy_normals_from_moge_gravity(self):
        mask, points, valid, _ = _rectangle_scene()
        est = object.__new__(MoGeGravity)
        est.points = points
        est.valid = valid
        est.normals = None
        est.normal_valid = None
        normals, normal_valid = est.ensure_normals()
        self.assertEqual(normals.shape, points.shape)
        self.assertEqual(normal_valid.shape, valid.shape)
        self.assertGreater(int(normal_valid.sum()), 0)

    def test_tipping_judge_geometry_method(self):
        mask, points, valid, normals = _rectangle_scene()
        est = _FakeEst(points, valid, normals, (0.0, -1.0, 0.0), 100.0)
        judge = TippingJudge(est, angle_thresh=45.0)
        result = judge.judge_by_geometry(mask, rule="2d")
        self.assertEqual(result["status"], "fallen")
        self.assertTrue(result["tipped"])

    def test_oxygen_strategy_uses_geometry_rule(self):
        mask, _, _, _ = _rectangle_scene()
        calls = {}

        class FakeJudge:
            def judge_by_geometry(self, got_mask, **kw):
                calls["mask"] = got_mask
                calls.update(kw)
                return {
                    "tipped": True,
                    "status": "fallen",
                    "reason": "fake geometry alarm",
                    "n_points": 600,
                }

        strategy = OxygenTank3DStrategy(
            geometry_rule="2d_cyl",
            geometry_min_points=77,
            geometry_min_whole_points=99,
            patrol_confirm_rounds=1,
        )
        pipe = (object(), object(), FakeJudge())
        detection = Detection(
            class_id=0,
            class_name="oxygen_tank",
            confidence=0.9,
            bbox=(0, 0, 100, 100),
        )
        verdict = strategy._judge_one(pipe, np.zeros((100, 100, 3), np.uint8),
                                      detection, mask=mask)
        self.assertTrue(verdict["tipped"])
        self.assertEqual(verdict["src"], "3D")
        self.assertIn("fake geometry alarm", verdict["reason"])
        self.assertEqual(calls["rule"], "2d_cyl")
        self.assertEqual(calls["min_points"], 77)
        self.assertEqual(calls["min_whole_points"], 99)

    def test_invalid_geometry_rule_rejected(self):
        with self.assertRaises(ValueError):
            OxygenTank3DStrategy(geometry_rule="unknown")


if __name__ == "__main__":
    unittest.main()
