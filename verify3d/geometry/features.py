"""Per-detection geometry features from points, normals and a mask.

The feature record follows the layout used by the CylinDeRS geometry
experiments.  It is deliberately independent of MoGe and YOLO so the live
predictor and the offline evaluator share exactly the same geometry code.

``full=False`` computes only the fields needed by the supported production
rules (2D axes, cluster PCA, and optionally the normal-aware cylinder angle);
``full=True`` additionally emits the research diagnostics (trimmed PCA, OLS,
cap hypotheses, normal-side RANSAC, MEC and cylinder least squares).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import estimators as M

DEPTH_MARGIN = 0.5


def split_mask_components(mask, min_frac=0.12, min_px=300):
    m = np.ascontiguousarray(mask.astype(np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return [m.astype(bool)]
    area = int(m.sum())
    comps = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= min_px and a >= min_frac * area:
            comps.append(labels == i)
    return comps or [m.astype(bool)]


def depth_filter(pts, nrm=None, margin=DEPTH_MARGIN):
    if len(pts) <= 50:
        return pts, nrm
    z = pts[:, 2]
    zmed = float(np.median(z))
    keep = np.abs(z - zmed) < margin * max(zmed, 1e-6)
    if int(keep.sum()) < 50:
        return pts, nrm
    return pts[keep], (nrm[keep] if nrm is not None else None)


def merge_segments(segments, axis_par_deg=25.0, align_min=0.75):
    n = len(segments)
    if n <= 1:
        return list(segments)
    cos_par = math.cos(math.radians(axis_par_deg))
    cents, axes = [], []
    for seg in segments:
        pts = seg["pts"]
        cents.append(pts.mean(axis=0))
        axes.append(M.pca_axis(pts)[0])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            par = abs(float(axes[ri] @ axes[rj]))
            link = cents[rj] - cents[ri]
            norm = float(np.linalg.norm(link))
            align = (abs(float(link @ axes[ri])) / max(norm, 1e-9)
                     if norm > 1e-9 else 1.0)
            if par >= cos_par and align >= align_min:
                parent[rj] = ri
                members = [k for k in range(n) if find(k) == ri]
                allp = np.vstack([segments[k]["pts"] for k in members])
                alln = np.vstack([segments[k]["nrm"] for k in members])
                cents[ri] = allp.mean(axis=0)
                axes[ri] = M.pca_axis(allp)[0]
                segments[ri] = {}
                segments[ri]["pts"] = allp
                segments[ri]["nrm"] = alln
    groups = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(segments[k])
    return [
        {
            "pts": np.vstack([s["pts"] for s in g]),
            "nrm": np.vstack([s["nrm"] for s in g]),
        }
        for g in groups.values()
    ]


def angle_deg(axis, gravity):
    if axis is None or gravity is None:
        return None
    g = np.asarray(gravity, dtype=np.float64)
    n = float(np.linalg.norm(g))
    if n <= 1e-12:
        return None
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    return float(math.degrees(math.acos(min(abs(float(a @ (g / n))), 1.0))))


def estimate_focal(points, valid):
    h, w = valid.shape
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return 0.0
    P = points[ys, xs].astype(np.float64)
    z = P[:, 2]
    ok = np.abs(z) > 1e-6
    samples = []
    cx, cy = w / 2.0, h / 2.0
    dx = xs[ok] - cx
    m = np.abs(P[ok, 0]) > 0.05 * np.abs(z[ok])
    samples.append(dx[m] * z[ok][m] / P[ok, 0][m])
    dy = ys[ok] - cy
    m = np.abs(P[ok, 1]) > 0.05 * np.abs(z[ok])
    samples.append(dy[m] * z[ok][m] / P[ok, 1][m])
    arr = np.concatenate(samples)
    if len(arr) == 0:
        return 0.0
    return max(float(np.median(arr)), 1.0)


def up_2d(points, valid, mask, gravity, focal):
    m = mask.astype(bool) & valid
    if focal <= 0 or int(m.sum()) < 5:
        return None
    P = points[m].astype(np.float64)
    g = np.asarray(gravity, dtype=np.float64)
    Q = P + g
    h, w = valid.shape
    cx, cy = w / 2.0, h / 2.0

    def proj(V):
        zz = np.clip(V[:, 2], 1e-6, None)
        return np.stack((focal * V[:, 0] / zz + cx, focal * V[:, 1] / zz + cy), axis=1)

    d = proj(Q) - proj(P)
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    good = norm[:, 0] > 1e-9
    if not np.any(good):
        return None
    d = d[good] / norm[good]
    v = d.mean(axis=0)
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return None
    return v / n


def up_2d_center(points, valid, mask, gravity, focal):
    m = mask.astype(bool) & valid
    if focal <= 0 or int(m.sum()) < 5:
        return None
    ys, xs = np.nonzero(mask)
    cx0, cy0 = int(ys.mean()), int(xs.mean())
    if not (0 <= cy0 < valid.shape[0] and 0 <= cx0 < valid.shape[1]):
        return None
    if not valid[cy0, cx0]:
        return None
    P = points[cy0, cx0].astype(np.float64)
    Q = P + np.asarray(gravity, dtype=np.float64)
    h, w = valid.shape
    cx, cy = w / 2.0, h / 2.0

    def proj(V):
        zz = max(float(V[2]), 1e-6)
        return np.array([focal * V[0] / zz + cx, focal * V[1] / zz + cy])

    d = proj(Q) - proj(P)
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-9 else None


def axis_record(axis, gravity, angle=None):
    if axis is None:
        return None, None
    axis = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n <= 1e-12:
        return None, None
    axis = axis / n
    return [round(float(x), 5) for x in axis], (
        angle if angle is not None else angle_deg(axis, gravity)
    )


def cluster_features(
    pts,
    nrm,
    gravity,
    do_mec=True,
    do_cyl=False,
    full=True,
):
    out = {"n_points": int(len(pts))}
    # Point-only PCA + trimmed variants.
    w, v = M.pca_parts(pts)
    out["elong_pca"] = round(float(w[0] / max(w[1], 1e-12)), 3)
    out["planarity"] = round(float(w[2] / max(w[1], 1e-12)), 4)
    out["inplane_aspect"] = round(float(w[0] / max(w[1], 1e-12)), 3)
    ax_pca = M.unit(v[:, 0])
    out["axis_pca"], out["angle_pca"] = axis_record(ax_pca, gravity)
    ax_minor = M.unit(v[:, 2])
    out["axis_point_minor"], out["angle_point_minor"] = axis_record(ax_minor, gravity)
    if full:
        ta, te, keep = M.trimmed_pca_axis(pts)
        out["axis_trim"], out["angle_trim"] = axis_record(ta, gravity)
        out["elong_trim"] = round(te, 3)
        out["trim_keep"] = round(keep, 3)
        # Ordinary least-squares 3D line fits.  OLS needs one coordinate to be
        # chosen as the independent variable; test every camera axis plus two
        # automatic choices instead of hiding that choice.
        for key, indep in (
            ("x", 0),
            ("y", 1),
            ("z", 2),
            ("maxvar", "auto"),
            ("pcacomp", "pca"),
        ):
            lr = M.ols_line_axis(pts, independent=indep)
            if lr is None:
                out[f"axis_linreg_{key}"] = None
                out[f"angle_linreg_{key}"] = None
                continue
            out[f"axis_linreg_{key}"], out[f"angle_linreg_{key}"] = axis_record(
                lr["axis"], gravity)
            out[f"linreg_{key}_t"] = int(lr["independent"])
            out[f"linreg_{key}_r2"] = round(float(lr["r2"]), 4)
            out[f"linreg_{key}_var_frac"] = round(float(lr["ind_var_frac"]), 4)
    if do_cyl:
        # Normal-aware 3D cylinder fit: side normals must be both perpendicular
        # to the axis and radial relative to the fitted centre.  See
        # estimators.normal_cylinder_axis for why cap normals are excluded.
        cf = M.normal_cylinder_axis(
            pts, nrm, side_cos=0.45, center_mode="line",
            n_dirs=120, n_sample=3000, top_k=4)
        if cf is None:
            out["axis_cyl_norm"] = None
            out["angle_cyl_norm"] = None
        else:
            out["axis_cyl_norm"], out["angle_cyl_norm"] = axis_record(
                cf["axis"], gravity)
            out["cyl_norm_score"] = round(float(cf["score"]), 4)
            out["cyl_norm_align"] = round(float(cf["align"]), 4)
            out["cyl_norm_dispersion"] = round(float(cf["dispersion_ratio"]), 4)
            out["cyl_norm_side_frac"] = round(float(cf["side_frac"]), 4)
            out["cyl_norm_radius"] = round(float(cf["radius"]), 5)
        if full:
            # Ordinary lateral-only cylinder least squares, for comparison.
            cl = M.cylinder_ls_axis(pts, nrm)
            if cl is None:
                out["axis_cyl_ls"] = None
                out["angle_cyl_ls"] = None
            else:
                out["axis_cyl_ls"], out["angle_cyl_ls"] = axis_record(
                    cl["axis"], gravity)
                out["cyl_ls_radius"] = round(float(cl["radius"]), 5)
                out["cyl_ls_median_abs"] = round(float(cl["median_abs"]), 5)
                out["cyl_ls_cost"] = round(float(cl["cost"]), 4)
    if not full:
        return out
    # Point-based cap evidence (cap axis = plane minor axis, or mean normal).
    ce = M.cap_evidence(pts, nrm)
    out["cap_axis"], out["angle_cap_geom"] = axis_record(ce["cap_axis"], gravity)
    out["cap_geom_gate"] = bool(ce["cap_geom_gate"])
    out["cap_norm_gate"] = bool(ce["cap_norm_gate"])
    out["normal_concentration"] = round(float(ce.get("normal_concentration", 0.0)), 4)
    out["normal_align"] = round(float(ce.get("normal_align", 0.0)), 4)
    out["n_normals"] = int(ce.get("normal_n", 0))
    # Robust side axis from normals.
    ns = M.robust_normal_axis(nrm)
    if ns is not None:
        out["axis_normal_side"], out["angle_normal_side"] = axis_record(ns["axis"], gravity)
        out["normal_q"] = round(ns["q"], 4)
        out["normal_inlier_frac"] = round(ns["inlier_frac"], 4)
        out["normal_inliers"] = int(ns["n_inliers"])
    else:
        out["axis_normal_side"] = None
        out["angle_normal_side"] = None
    # Normal-mode cap hypotheses at three strictness levels.
    variants = {
        "nmcap_strict": dict(normal_conc_min=0.98, iso_max=4.0),
        "nmcap_mid": dict(normal_conc_min=0.97, iso_max=4.0),
        "nmcap_tight": dict(normal_conc_min=0.97, iso_max=2.5),
    }
    for key, kw in variants.items():
        cap = M.normal_mode_cap(pts, nrm, **kw)
        if cap is None:
            out[key] = None
        else:
            out[key] = {
                "axis": [round(float(x), 5) for x in cap["axis"]],
                "angle": round(angle_deg(cap["axis"], gravity), 3),
                "n_selected": cap["n_selected"],
                "fraction": round(cap["fraction"], 3),
                "normal_concentration": round(cap["normal_concentration"], 4),
                "inplane_aspect": round(cap["inplane_aspect"], 3),
                "planarity": round(cap["planarity"], 4),
            }
    # Axis chosen by a simple adaptive rule (kept so offline analysis is easy).
    if out.get("nmcap_mid") is not None:
        out["axis_adaptive"], out["angle_adaptive"] = (
            out["nmcap_mid"]["axis"], out["nmcap_mid"]["angle"])
        out["adaptive_mode"] = "cap"
    elif ns is not None:
        out["axis_adaptive"], out["angle_adaptive"] = (
            out["axis_normal_side"], out["angle_normal_side"])
        out["adaptive_mode"] = "normal_side"
    else:
        out["axis_adaptive"], out["angle_adaptive"] = out["axis_pca"], out["angle_pca"]
        out["adaptive_mode"] = "pca"
    if do_mec:
        me = M.mec_axis(pts)
        if me is not None:
            out["axis_mec"], out["angle_mec"] = axis_record(me["axis"], gravity)
            out["mec_aspect"] = round(float(me["aspect"]), 3)
            out["mec_near_peak"] = round(float(me["near_peak_frac"]), 3)
        else:
            out["axis_mec"] = None
            out["angle_mec"] = None
    return out


def detection_features(
    mask,
    points,
    valid,
    normals,
    gravity,
    focal,
    *,
    box=None,
    normal_valid=None,
    depth_margin=DEPTH_MARGIN,
    do_mec=True,
    do_whole=True,
    do_cyl=False,
    whole_do_cyl=None,
    full=True,
):
    """Build the geometry feature record for one YOLO instance mask.

    The cluster segmentation follows the existing detector chain: connected
    mask components, depth-band filtering, then collinear merging.  ``full``
    controls whether research diagnostics are computed.  The supported
    production rules only need ``full=False`` and ``do_cyl=True`` for the
    2D+normal-cylinder rule.
    """
    mask = np.asarray(mask, dtype=bool)
    points = np.asarray(points, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    normals = np.asarray(normals, dtype=np.float64)
    g = np.asarray(gravity, dtype=np.float64)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {mask.shape}")
    if points.shape != (*valid.shape, 3):
        raise ValueError(
            f"points must have shape {(*valid.shape, 3)}, got {points.shape}"
        )
    if normals.shape != points.shape:
        raise ValueError(
            f"normals must have shape {points.shape}, got {normals.shape}"
        )
    if mask.shape != valid.shape:
        raise ValueError(
            f"mask/valid shape mismatch: {mask.shape} vs {valid.shape}"
        )
    if normal_valid is None:
        normal_valid = np.linalg.norm(normals, axis=2) > 0.5
    else:
        normal_valid = np.asarray(normal_valid, dtype=bool)

    if box is None:
        ys, xs = np.nonzero(mask)
        if len(xs):
            box = [float(xs.min()), float(ys.min()),
                   float(xs.max() + 1), float(ys.max() + 1)]
        else:
            box = [0.0, 0.0, 0.0, 0.0]
    box = [float(x) for x in box]
    bw = max(box[2] - box[0], 1e-9)
    bh = max(box[3] - box[1], 1e-9)
    mask_area = int(mask.sum())

    out = {
        "box": box,
        "mask_area": mask_area,
        "mask_fill": round(float(mask_area / (bw * bh)), 3),
    }

    # 2D silhouette axes.  The gravity direction is projected into the image
    # plane from the point map, so the 2D rule still respects the 3D camera
    # geometry rather than assuming image-up is world-up.
    mp = M.mask_pca_axis_2d(mask)
    mr = M.mask_minrect_axis_2d(mask)
    up = up_2d(points, valid, mask, g, focal)
    up_c = up_2d_center(points, valid, mask, g, focal)
    if mp is not None:
        out["axis_2d_pca"] = [round(float(x), 5) for x in mp["axis"]]
        out["aspect_2d_pca"] = round(float(mp["aspect"]), 3)
        if up is not None:
            out["angle_2d_pca"] = round(angle_deg(mp["axis"], up), 3)
        if up_c is not None:
            out["angle_2d_pca_center"] = round(
                angle_deg(mp["axis"], up_c), 3)
    if mr is not None:
        out["axis_2d_minrect"] = [round(float(x), 5) for x in mr["axis"]]
        out["aspect_2d_minrect"] = round(float(mr["aspect"]), 3)
        if up is not None:
            out["angle_2d_minrect"] = round(angle_deg(mr["axis"], up), 3)
        if up_c is not None:
            out["angle_2d_minrect_center"] = round(
                angle_deg(mr["axis"], up_c), 3)
    if up is not None:
        out["up_2d"] = [round(float(x), 5) for x in up]

    # Baseline mask splitting / depth filtering / collinear merge.
    comps = split_mask_components(mask)
    out["n_components"] = int(len(comps))
    segs = []
    for comp in comps:
        m = comp.astype(bool) & valid
        if int(m.sum()) < 50:
            continue
        pts = points[m]
        nrm = np.where(normal_valid[m][:, None], normals[m], 0.0)
        pts, nrm = depth_filter(pts, nrm, margin=depth_margin)
        if len(pts) >= 50:
            segs.append({"pts": pts, "nrm": nrm})
    clusters = merge_segments(segs)
    out["n_clusters"] = int(len(clusters))
    out["clusters"] = [
        cluster_features(
            c["pts"], c["nrm"], g,
            do_mec=do_mec, do_cyl=do_cyl, full=full,
        )
        for c in clusters
    ]

    if do_whole:
        if whole_do_cyl is None:
            whole_do_cyl = do_cyl
        m = mask & valid
        pts = points[m]
        nrm = np.where(normal_valid[m][:, None], normals[m], 0.0)
        pts, nrm = depth_filter(pts, nrm, margin=depth_margin)
        if len(pts) >= 50:
            out["whole"] = cluster_features(
                pts, nrm, g,
                do_mec=False, do_cyl=whole_do_cyl, full=full,
            )
    return out


__all__ = [
    "DEPTH_MARGIN",
    "angle_deg",
    "axis_record",
    "cluster_features",
    "depth_filter",
    "detection_features",
    "estimate_focal",
    "merge_segments",
    "split_mask_components",
    "up_2d",
    "up_2d_center",
]
