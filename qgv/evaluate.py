"""Replay the five-learner role voter on the frozen feature tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .voter import CONF_MIN, qgv_metrics, qgv_votes

HERE = Path(__file__).resolve().parent
FEATURE_DIR = HERE / "features"
SPLITS = ("train", "v2")
FIELDS = (
    "conf",
    "whole_points",
    "camera_down",
    "angle_2d",
    "normal_angle",
    "normal_q",
    "reg_angle",
    "reg_q",
    "proj_ratio",
    "pca_angle",
    "pca_elong",
)


def load_features(split: str) -> dict[str, np.ndarray]:
    path = FEATURE_DIR / f"qgv_features_{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def evaluate_split(split: str) -> dict:
    features = load_features(split)
    _, _, alarm = qgv_votes(**{name: features[name] for name in FIELDS})
    metrics = qgv_metrics(
        alarm=alarm,
        event=features["event"],
        conf=features["conf"],
        fallen_gt=features["fallen_gt"],
        standing_gt=features["standing_gt"],
    )
    metrics["n"] = int(np.sum(features["conf"] >= CONF_MIN))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, action="append")
    args = parser.parse_args()
    splits = args.split or list(SPLITS)

    print(
        f"{'split':<5} {'N':>5} {'TP':>3} {'FP':>3} {'FN':>3} "
        f"{'P':>6} {'R':>6} {'F1':>6} {'standingF1':>10} {'alarms':>6}"
    )
    for split in splits:
        m = evaluate_split(split)
        print(
            f"{split:<5} {m['n']:>5} {m['tp']:>3} {m['fp']:>3} {m['fn']:>3} "
            f"{m['fallen_precision']:>6.4f} {m['fallen_recall']:>6.4f} "
            f"{m['fallen_f1']:>6.4f} {m['standing_f1']:>10.4f} {m['alarms']:>6}"
        )


if __name__ == "__main__":
    main()
