"""Surface normals for an organized MoGe point map.

MoGe returns a point map, not normals.  The geometry pipeline obtains normals
with central differences in the image plane, first used while building the
CylinDeRS feature cache:

    du = P[:, x + step] - P[:, x - step]
    dv = P[y + step, :] - P[y - step, :]
    n  = cross(du, dv)

Normals are unit length where neighbouring pixels are valid, and zero
elsewhere.  The sign is chosen so that normals point toward the camera
(``n . p <= 0``); the orientation estimators use absolute dot products, so
the sign convention is not critical.
"""

from __future__ import annotations

import numpy as np


def point_normals(
    points: np.ndarray,
    valid: np.ndarray,
    step: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(normals, normal_valid)`` for an organized point map.

    ``points`` has shape ``(H, W, 3)`` and ``valid`` has shape ``(H, W)``.
    Invalid points are treated as zeros; border pixels without a full
    ``step`` neighbourhood are marked invalid.
    """
    points = np.asarray(points, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"points must have shape (H, W, 3), got {points.shape}")
    if valid.shape != points.shape[:2]:
        raise ValueError(
            f"valid must have shape {points.shape[:2]}, got {valid.shape}"
        )

    p = np.nan_to_num(points, nan=0.0, posinf=0.0, neginf=0.0)
    normals = np.zeros_like(p)
    normals_valid = np.zeros(valid.shape, dtype=bool)
    h, w, _ = p.shape
    s = int(step)
    if s < 1 or h <= 2 * s or w <= 2 * s:
        return normals, normals_valid

    du = p[s : h - s, 2 * s :] - p[s : h - s, : w - 2 * s]
    dv = p[2 * s :, s : w - s] - p[: h - 2 * s, s : w - s]
    core = (
        valid[s : h - s, 2 * s :]
        & valid[s : h - s, : w - 2 * s]
        & valid[2 * s :, s : w - s]
        & valid[: h - 2 * s, s : w - s]
    )

    cross = np.cross(du, dv)
    length = np.linalg.norm(cross, axis=2)
    good = core & (length > 1e-9)
    centre = normals[s : h - s, s : w - s]
    centre[good] = cross[good] / length[good, None]

    # Point normals toward the camera.  This is the convention used by the
    # cached features; consumers use |n . d| so the sign is not important.
    flip = (normals * p).sum(axis=2) > 0
    normals[flip] = -normals[flip]
    normals_valid = np.linalg.norm(normals, axis=2) > 0.5
    return normals, normals_valid


__all__ = ["point_normals"]
