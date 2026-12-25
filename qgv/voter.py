"""Five-learner quality-gated role voter (QGV).

Each learner produces a signed geometry vote: +1 for a fallen vote and -1 for
an upright vote.  A quality gate controls whether the +1 vote is admitted:
inside the learner's domain, a failed gate still casts -1.  Only the domain
restriction produces abstention (0).  The five votes are combined with the
analytic weights (PCA, 2D, N, R, P) = (1, 4, 2, 2, 8) and threshold 2.

The public gate is det confidence >= 0.30 and whole-mask points >= 2000.
N/R are side-view learners (T > 7 deg), P is a top-view learner (T <= 7 deg),
2D/PCA are defined in all views, and PCA abstains when no candidate cluster
reaches elongation 20.  T is the camera downtilt to gravity.
"""
from __future__ import annotations

import numpy as np

# Public gate.
CONF_MIN = 0.30
WHOLE_POINTS_MIN = 2000

# View domains.
TOP_VIEW_MAX_DEG = 7.0

# Direction thresholds (degrees) and quality gates.
THRESHOLDS = {"pca": 40.0, "2d": 45.0, "normal": 40.5, "reg": 45.0, "proj": 6.45}
QUALITY_MIN = {"normal": 0.40, "reg": 0.06}
PCA_ELONG_MIN = 20.0

# Analytic role weights and global alarm threshold.
WEIGHTS = {"pca": 1, "2d": 4, "normal": 2, "reg": 2, "proj": 8}
TAU = 2
LEARNERS = ("pca", "2d", "normal", "reg", "proj")


def qgv_votes(
    *,
    conf,
    whole_points,
    camera_down,
    angle_2d,
    normal_angle,
    normal_q,
    reg_angle,
    reg_q,
    proj_ratio,
    pca_angle,
    pca_elong,
):
    """Cast the five signed votes and return ``(votes, score, alarm)``.

    All inputs are 1-D sequences of equal length.  ``pca_angle``/``pca_elong``
    describe the max-angle candidate cluster whose elongation already reached
    ``PCA_ELONG_MIN``; use NaN when no such candidate exists.
    """
    conf = np.asarray(conf, dtype=np.float64)
    whole_points = np.asarray(whole_points)
    angle_2d = np.asarray(angle_2d, dtype=np.float64)
    normal_angle = np.asarray(normal_angle, dtype=np.float64)
    normal_q = np.asarray(normal_q, dtype=np.float64)
    reg_angle = np.asarray(reg_angle, dtype=np.float64)
    reg_q = np.asarray(reg_q, dtype=np.float64)
    proj_ratio = np.asarray(proj_ratio, dtype=np.float64)
    pca_angle = np.asarray(pca_angle, dtype=np.float64)
    pca_elong = np.asarray(pca_elong, dtype=np.float64)
    top = np.asarray(camera_down, dtype=np.float64) <= TOP_VIEW_MAX_DEG
    side = ~top
    common = (conf >= CONF_MIN) & (whole_points >= WHOLE_POINTS_MIN)
    finite = np.isfinite

    votes = {name: np.zeros(conf.shape, dtype=np.int8) for name in LEARNERS}

    defined = common & finite(angle_2d)
    votes["2d"][defined] = np.where(angle_2d[defined] > THRESHOLDS["2d"], 1, -1)

    defined = (
        common & side & finite(normal_angle) & finite(normal_q)
    )
    votes["normal"][defined] = np.where(
        (normal_angle[defined] > THRESHOLDS["normal"])
        & (normal_q[defined] >= QUALITY_MIN["normal"]),
        1,
        -1,
    )

    defined = common & side & finite(reg_angle) & finite(reg_q)
    votes["reg"][defined] = np.where(
        (reg_angle[defined] > THRESHOLDS["reg"])
        & (reg_q[defined] >= QUALITY_MIN["reg"]),
        1,
        -1,
    )

    defined = common & top & finite(proj_ratio)
    votes["proj"][defined] = np.where(proj_ratio[defined] > THRESHOLDS["proj"], 1, -1)

    defined = (
        common
        & finite(pca_angle)
        & finite(pca_elong)
        & (pca_elong >= PCA_ELONG_MIN)
    )
    votes["pca"][defined] = np.where(pca_angle[defined] > THRESHOLDS["pca"], 1, -1)

    score = sum(WEIGHTS[name] * votes[name] for name in LEARNERS)
    alarm = common & (score > TAU)
    return votes, score, alarm


def qgv_metrics(*, alarm, event, conf, fallen_gt, standing_gt):
    """Return fallen/standing precision, recall and F1.

    Detection labels use 0 = fallen, 1 = standing, 2 = unknown.  ``fallen_gt``
    and ``standing_gt`` are the total ground-truth counts.  Predictions below
    ``CONF_MIN`` are outside the evaluated set and are ignored.
    """
    alarm = np.asarray(alarm, dtype=bool)
    event = np.asarray(event)
    keep = np.asarray(conf, dtype=np.float64) >= CONF_MIN
    alarm = alarm & keep

    tp = int(np.sum(alarm & (event == 0)))
    fp = int(np.sum(alarm & (event != 0)))
    fn = int(fallen_gt) - tp

    standing = (~alarm) & keep
    stp = int(np.sum(standing & (event == 1)))
    sfn = int(standing_gt) - stp
    sfp = int(np.sum(standing & (event != 1)))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "stp": stp,
        "sfp": sfp,
        "sfn": sfn,
        "fallen_precision": float(tp / max(tp + fp, 1)),
        "fallen_recall": float(tp / max(tp + fn, 1)),
        "fallen_f1": float(2 * tp / max(2 * tp + fp + fn, 1e-12)),
        "standing_f1": float(2 * stp / max(2 * stp + sfp + sfn, 1e-12)),
        "alarms": int(tp + fp),
    }
