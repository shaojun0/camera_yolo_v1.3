"""Live geometry judgement for one instance mask.

This module is the bridge between the feature extractor and the production
predictor.  It has no model dependency, so it can be tested on synthetic
points/masks and reused by the offline evaluator.
"""

from __future__ import annotations

from .features import detection_features
from .rules import (
    decide_2d,
    decide_2d_and_cyl,
    whole_n_points,
)


SUPPORTED_RULES = ("2d", "2d_cyl")


def _cylinder_angles(features: dict, min_points: int = 0) -> list[float]:
    values = []
    for cluster in features.get("clusters", []):
        if cluster.get("n_points", 0) < min_points:
            continue
        value = cluster.get("angle_cyl_norm")
        if value is not None:
            values.append(float(value))
    return values


def judge_mask_geometry(
    mask,
    points,
    valid,
    normals,
    gravity,
    focal,
    *,
    rule="2d_cyl",
    angle_threshold=45.0,
    min_points=50,
    min_whole_points=0,
    depth_margin=0.5,
    normal_valid=None,
    box=None,
):
    """Return a fall decision and enough diagnostics for one detection.

    Supported rules:

    ``2d``
        Alarm when the 2D minimum-area rectangle long axis exceeds the
        gravity-aligned threshold.
    ``2d_cyl``
        AND gate: a 2D alarm and at least one cluster (>= ``min_points``)
        whose normal-aware cylinder axis also exceeds the threshold.
        ``min_whole_points`` adds the global small-sample guard.
    """
    if rule not in SUPPORTED_RULES:
        raise ValueError(
            f"rule must be one of {SUPPORTED_RULES}, got {rule!r}"
        )

    thresholds = {
        "rule": rule,
        "angle_deg": float(angle_threshold),
        "min_points": int(min_points),
        "min_whole_points": int(min_whole_points),
        "depth_margin": float(depth_margin),
    }
    if mask is None:
        return {
            "status": "unknown",
            "tipped": False,
            "n_points": 0,
            "n_components": 0,
            "n_clusters": 0,
            "clusters": [],
            "reason": "no mask",
            "thresholds": thresholds,
        }

    mask = mask.astype(bool, copy=False)
    area = int(mask.sum())
    if area < 10:
        return {
            "status": "unknown",
            "tipped": False,
            "n_points": 0,
            "n_components": 0,
            "n_clusters": 0,
            "clusters": [],
            "reason": "mask too small for geometry judgement",
            "thresholds": thresholds,
        }

    need_cyl = rule == "2d_cyl"
    features = detection_features(
        mask,
        points,
        valid,
        normals,
        gravity,
        focal,
        box=box,
        normal_valid=normal_valid,
        depth_margin=depth_margin,
        do_mec=False,
        do_whole=True,
        do_cyl=need_cyl,
        whole_do_cyl=False,
        full=False,
    )
    n_whole = whole_n_points(features)

    if rule == "2d":
        fired = decide_2d(
            features,
            angle_threshold,
            angle_key="angle_2d_minrect",
            aspect_key="aspect_2d_minrect",
            aspect_min=0.0,
        )
    else:
        fired = decide_2d_and_cyl(
            features,
            angle_threshold,
            angle_key="angle_cyl_norm",
            min_points=min_points,
            min_whole_points=min_whole_points,
        )

    guard_failed = bool(min_whole_points and n_whole < int(min_whole_points))
    if guard_failed:
        status = "unknown"
        tipped = False
        reason = (
            f"global small-sample guard: {n_whole} < "
            f"{int(min_whole_points)} whole points"
        )
    elif fired:
        status = "fallen"
        tipped = True
        angle_2d = features.get("angle_2d_minrect")
        if rule == "2d":
            reason = (
                f"2D minrect angle {angle_2d:.2f}deg > "
                f"{angle_threshold:.2f}deg"
            )
        else:
            angles = _cylinder_angles(features, min_points=min_points)
            reason = (
                f"2D minrect {angle_2d:.2f}deg and cylinder "
                f"{max(angles):.2f}deg > {angle_threshold:.2f}deg"
            )
    else:
        status = "standing"
        tipped = False
        if rule == "2d":
            angle_2d = features.get("angle_2d_minrect")
            reason = (
                "2D minrect angle "
                + ("unavailable" if angle_2d is None else f"{angle_2d:.2f}deg")
                + f" <= {angle_threshold:.2f}deg or missing"
            )
        else:
            reason = (
                "2D/cylinder AND gate not satisfied "
                f"at {angle_threshold:.2f}deg"
            )

    return {
        "status": status,
        "tipped": tipped,
        "n_points": n_whole,
        "n_components": int(features.get("n_components", 0)),
        "n_clusters": int(features.get("n_clusters", 0)),
        "clusters": features.get("clusters", []),
        "geometry": features,
        "reason": reason,
        "thresholds": thresholds,
    }


__all__ = ["SUPPORTED_RULES", "judge_mask_geometry"]
