"""2D/3D orientation estimators for one point-cloud cluster.

All estimators return an undirected axis (unit 3-vector).  The module keeps
the research implementations that were compared on the CylinDeRS validation
cache: PCA/trimmed PCA, OLS lines, normal-side RANSAC, normal-aware and
least-squares cylinders, end-cap hypotheses, minimum-enclosing-cylinder,
and 2D mask axes.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


EPS = 1e-12


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > EPS else v


def sym_eig(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, v = np.linalg.eigh(np.asarray(m, dtype=np.float64))
    order = np.argsort(w)[::-1]
    return w[order], v[:, order]


def pca_parts(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    x = pts - c
    return sym_eig(x.T @ x / max(len(x), 1))


def pca_axis(pts: np.ndarray) -> tuple[np.ndarray, float]:
    w, v = pca_parts(pts)
    return unit(v[:, 0]), float(w[0] / max(w[1], EPS))


def trimmed_pca_axis(
    pts: np.ndarray,
    trim: float = 0.10,
    iters: int = 3,
    min_points: int = 30,
) -> tuple[np.ndarray, float, float]:
    """Iteratively trim far-from-axis points and refit PCA.

    Returns (axis, elong, kept_fraction).  Trimming by distance to the current
    line is less biased than trimming by raw 3D distance, since the two ends of
    a long cylinder naturally have large norm.
    """
    cur = np.asarray(pts, dtype=np.float64)
    if len(cur) < min_points:
        a, e = pca_axis(cur)
        return a, e, 1.0
    keep_frac = 1.0
    for _ in range(max(1, iters)):
        w, v = pca_parts(cur)
        axis = v[:, 0]
        d = cur - cur.mean(axis=0)
        t = d @ axis
        perp = d - t[:, None] * axis
        res = np.linalg.norm(perp, axis=1)
        thresh = float(np.quantile(res, max(0.0, 1.0 - trim)))
        keep = res <= thresh
        if int(keep.sum()) < max(min_points, len(cur) // 2):
            break
        cur = cur[keep]
        keep_frac = len(cur) / max(len(pts), 1)
    w, v = pca_parts(cur)
    return unit(v[:, 0]), float(w[0] / max(w[1], EPS)), float(keep_frac)


def ols_line_axis(
    pts: np.ndarray,
    independent: int | str = "auto",
    min_points: int = 10,
) -> dict[str, Any] | None:
    """Ordinary least-squares 3D line, with one coordinate as independent.

    This is deliberately *not* PCA/TLS.  OLS chooses one coordinate ``t`` and
    minimizes squared residuals in the other two coordinates:

        x_j = a_j * t + b_j,   x_k = a_k * t + b_k

    so the fitted line has direction (a_j, 1, a_k) in the original frame.
    PCA instead minimizes the perpendicular distance to the line.

    ``independent`` is 0/1/2 for x/y/z, or:
      * ``"auto"``  -- coordinate with the largest variance
      * ``"pca"``   -- coordinate with the largest component of the PCA axis

    The coordinate choice is unavoidable for OLS and strongly affects the
    result when the cylinder is tilted between camera axes.
    """
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < max(min_points, 3):
        return None
    c = P.mean(axis=0)
    X = P - c
    var = X.var(axis=0)
    if independent == "auto":
        t = int(np.argmax(var))
    elif independent == "pca":
        w, v = sym_eig(X.T @ X / max(len(X), 1))
        t = int(np.argmax(np.abs(v[:, 0])))
    else:
        t = int(independent)
    if var[t] <= EPS:
        return None
    deps = [j for j in range(3) if j != t]
    # Centering makes the intercept zero; keep an explicit ones column so the
    # code is still correct if this is later run on uncentered points.
    A = np.column_stack((X[:, t], np.ones(len(X))))
    coef, *_ = np.linalg.lstsq(A, X[:, deps], rcond=None)
    axis = np.zeros(3, dtype=np.float64)
    axis[t] = 1.0
    axis[deps[0]] = float(coef[0, 0])
    axis[deps[1]] = float(coef[0, 1])
    axis = unit(axis)
    pred = A @ coef
    resid = X[:, deps] - pred
    rss = float(np.sum(resid * resid))
    tss = float(np.sum(X[:, deps] * X[:, deps]))
    r2 = 1.0 - rss / max(tss, EPS)
    return {
        "axis": axis,
        "independent": t,
        "r2": float(r2),
        "ind_var_frac": float(var[t] / max(float(var.max()), EPS)),
        "slopes": [float(coef[0, 0]), float(coef[0, 1])],
    }


def point_shape(pts: np.ndarray) -> dict[str, float]:
    w, v = pca_parts(pts)
    return {
        "w0": float(w[0]),
        "w1": float(w[1]),
        "w2": float(w[2]),
        "planarity": float(w[2] / max(w[1], EPS)),
        "inplane_aspect": float(w[0] / max(w[1], EPS)),
        "elong": float(w[0] / max(w[1], EPS)),
        "axis_major": v[:, 0].copy(),
        "axis_middle": v[:, 1].copy(),
        "axis_minor": v[:, 2].copy(),
    }


def normal_parts(normals: np.ndarray) -> dict[str, Any] | None:
    n = np.asarray(normals, dtype=np.float64)
    if n.ndim != 2 or n.shape[1] != 3:
        return None
    L = np.linalg.norm(n, axis=1)
    n = n[L > 0.5]
    if len(n) < 10:
        return None
    mean = n.mean(axis=0)
    mean_len = float(np.linalg.norm(mean))
    w, v = sym_eig(n.T @ n / len(n))
    return {
        "n": int(len(n)),
        "mean": mean,
        "concentration": mean_len,
        "cap_axis": unit(v[:, 0]),
        "side_axis_raw": unit(v[:, 2]),
        "w": [float(x) for x in w],
        "cap_conc_ratio": float(w[0] / max(w[1], EPS)),
        "side_plane_ratio": float(w[1] / max(w[0], EPS)),
        "normal_rank_q": float(w[1] / max(w[0], EPS)),
    }


def _normal_line_center(
    pts: np.ndarray,
    normals: np.ndarray,
    axis: np.ndarray,
    *,
    ridge: float = 1e-2,
    iters: int = 3,
) -> np.ndarray:
    """Estimate the cylinder center from radial normals in the axis plane.

    For a lateral cylinder point, the projected surface normal points along
    ``p - c``.  In the plane perpendicular to the axis this is one linear
    equation in the two unknown center coordinates:

        (p_x - c_x) n_y - (p_y - c_y) n_x = 0

    The equations are solved with a small ridge towards the mean and a few
    IRLS reweighting steps.  This uses normals as well as positions; it is the
    piece that makes a top-view standing cylinder distinguishable from a
    lateral PCA axis whose normals are also perpendicular, but not radial.
    """
    d = unit(axis)
    u, v = _orth_basis(d)
    P2 = np.stack((pts @ u, pts @ v), axis=1).astype(np.float64)
    N2 = np.stack((normals @ u, normals @ v), axis=1).astype(np.float64)
    ln = np.linalg.norm(N2, axis=1)
    good = ln > 1e-4
    if int(good.sum()) < 2:
        return P2.mean(axis=0) @ np.asarray([u, v]) if len(P2) else np.zeros(3)
    P2, N2 = P2[good], N2[good] / ln[good, None]
    # (-n_y) cx + (n_x) cy = -(p_x n_y - p_y n_x)
    A = np.stack((-N2[:, 1], N2[:, 0]), axis=1)
    b = -(P2[:, 0] * N2[:, 1] - P2[:, 1] * N2[:, 0])
    mean = P2.mean(axis=0)
    w = np.ones(len(A), dtype=np.float64)
    c = mean.copy()
    for _ in range(max(1, iters)):
        Aw = A * w[:, None]
        bw = b * w
        reg = math.sqrt(ridge) * np.eye(2)
        Ar = np.vstack((Aw, reg))
        br = np.concatenate((bw, reg @ mean))
        c = np.linalg.lstsq(Ar, br, rcond=None)[0]
        res = np.abs(A @ c - b)
        scale = max(float(np.median(res)), 1e-4)
        w = 1.0 / (1.0 + (res / (2.0 * scale)) ** 2)
    return (c[0] * u + c[1] * v).astype(np.float64)


def _normal_cylinder_score(
    pts: np.ndarray,
    normals: np.ndarray,
    axis: np.ndarray,
    side_cos: float,
    center_mode: str,
    min_side: int,
) -> dict[str, Any] | None:
    """Score one candidate axis for a normal-consistent cylinder fit."""
    d = unit(axis)
    dot = np.abs(normals @ d)
    sel = dot < side_cos
    n_side = int(sel.sum())
    if n_side < max(min_side, 2):
        return None
    Q = pts[sel]
    Ns = normals[sel]
    if center_mode == "line":
        c = _normal_line_center(Q, Ns, d)
    else:
        c = Q.mean(axis=0)
    q = Q - c
    radial = q - (q @ d)[:, None] * d
    rn = np.linalg.norm(radial, axis=1)
    n_perp = Ns - (Ns @ d)[:, None] * d
    nn = np.linalg.norm(n_perp, axis=1)
    good = (rn > 1e-9) & (nn > 1e-9)
    if int(good.sum()) < max(2, min_side // 2):
        return None
    rhat = radial[good] / rn[good, None]
    nhat = n_perp[good] / nn[good, None]
    align = np.abs(np.sum(rhat * nhat, axis=1))
    align_mean = float(align.mean())
    radius = float(np.median(rn[good])) if np.any(good) else 0.0
    radial_mad = float(np.median(np.abs(rn[good] - radius))) if np.any(good) else 0.0
    disp_ratio = radial_mad / max(radius, 1e-9)
    radial_consistency = 1.0 / (1.0 + disp_ratio / 0.25)
    # The side fraction prevents a direction that is perpendicular to every
    # normal (i.e. a degenerate plane) from winning with no real side support.
    side_frac = float(n_side / max(len(pts), 1))
    return {
        # A top-view disk can make a lateral-looking direction win on normal
        # alignment alone (its normals point along the axis, which is
        # perpendicular to many wrong directions), but its projected radii
        # vary from zero to the disk radius.  The radial dispersion term is the
        # geometric part of the fit: lateral points must share one radius.
        "score": float(side_frac * align_mean * align_mean * radial_consistency),
        "align": align_mean,
        "radial_consistency": radial_consistency,
        "dispersion_ratio": disp_ratio,
        "side_frac": side_frac,
        "n_side": n_side,
        "center": c,
        "radius": radius,
    }


def normal_cylinder_axis(
    pts: np.ndarray,
    normals: np.ndarray,
    *,
    side_cos: float = 0.45,
    center_mode: str = "line",
    n_dirs: int = 120,
    n_sample: int = 4000,
    min_side: int = 12,
    top_k: int = 4,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """Fit a cylinder axis using points, normals and their radial relation.

    This is a normal-aware cylinder fit.  A lateral cylinder surface has
    normals perpendicular to the axis and pointing radially away from it.
    A cap has normals parallel to the axis.  A top-view standing cylinder is
    therefore hard for a lateral-only point fit: its cap and short body can
    make a radial direction look like the principal axis.  Here we evaluate
    candidate axes by the fraction of side-like points (small ``|n . d|``)
    times how well those normals line up with the radial direction from the
    fitted center.  Cap normals are excluded from the radial test.

    The returned axis is the best of a Fibonacci direction search plus a
    coordinate-descent refinement.  The center and radius are diagnostics; the
    axis does not depend on gravity.
    """
    P = np.asarray(pts, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or N.shape != P.shape:
        return None
    ln = np.linalg.norm(N, axis=1)
    ok = ln > 0.5
    P, N = P[ok], N[ok] / ln[ok, None]
    if len(P) < max(min_side, 20):
        return None
    rng = np.random.default_rng(seed)
    if len(P) > n_sample:
        idx = rng.choice(len(P), n_sample, replace=False)
        P, N = P[idx], N[idx]
    w, v = pca_parts(P)
    cands = [unit(v[:, i]) for i in range(3)]
    nf = normal_parts(N)
    if nf is not None:
        cands.extend([unit(nf["cap_axis"]), unit(nf["side_axis_raw"])])
    cands.extend([unit(x) for x in _sphere_dirs(n_dirs)])
    min_side_eff = max(8, min(min_side, len(P) // 10))

    def evaluate(d: np.ndarray) -> dict[str, Any] | None:
        return _normal_cylinder_score(
            P, N, d, side_cos, center_mode, min_side_eff)

    scored = []
    for d in cands:
        r = evaluate(d)
        if r is not None:
            scored.append((r["score"], unit(d), r))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])

    def refine(d0: np.ndarray, s0: float, r0: dict[str, Any]) -> tuple:
        d, s, rbest = unit(d0), float(s0), r0
        for step_deg in (8.0, 4.0, 2.0, 1.0, 0.5):
            step = math.radians(step_deg)
            while True:
                improved = False
                u, vv = _orth_basis(d)
                for base in (u, vv):
                    for ang in (step, -step):
                        cand = unit(d + math.tan(ang) * base)
                        r = evaluate(cand)
                        if r is not None and r["score"] > s + 1e-10:
                            d, s, rbest = cand, float(r["score"]), r
                            improved = True
                            break
                    if improved:
                        break
                if not improved:
                    break
        return d, s, rbest

    best = None
    # Refine several peaks; the sphere grid can have a wrong local maximum at
    # coarse resolution and a slightly lower peak in the true basin.
    for s, d, r in scored[: max(1, top_k)]:
        dr, sr, rr = refine(d, s, r)
        if best is None or sr > best[0]:
            best = (sr, dr, rr)
    if best is None:
        return None
    sr, dr, rr = best
    return {
        "axis": dr,
        "score": float(sr),
        "align": float(rr["align"]),
        "radial_consistency": float(rr["radial_consistency"]),
        "dispersion_ratio": float(rr["dispersion_ratio"]),
        "side_frac": float(rr["side_frac"]),
        "n_side": int(rr["n_side"]),
        "center": np.asarray(rr["center"], dtype=np.float64),
        "radius": float(rr["radius"]),
        "side_cos": float(side_cos),
        "center_mode": center_mode,
    }


def cylinder_ls_axis(
    pts: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    max_points: int = 2500,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """Robust least-squares fit of an infinite lateral cylinder.

    This is the ordinary geometric cylinder fit: minimize
    ``(radial_distance - radius)^2`` over axis direction, a point on the axis
    and radius, with a soft-L1 loss.  It intentionally uses points only.  An
    end-cap view has most of its points on a disk, which is an outlier to a
    lateral cylinder; that limitation is part of what this experiment tests.
    """
    try:
        from scipy.optimize import least_squares
    except Exception:
        return None
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 20:
        return None
    rng = np.random.default_rng(seed)
    if len(P) > max_points:
        P = P[rng.choice(len(P), max_points, replace=False)]
    c0 = P.mean(axis=0)
    w, v = pca_parts(P)
    inits = [(unit(v[:, 0]), c0)]
    if normals is not None:
        ns = robust_normal_axis(np.asarray(normals, dtype=np.float64))
        if ns is not None:
            inits.append((unit(ns["axis"]), c0))

    def radial(D: np.ndarray, C: np.ndarray) -> np.ndarray:
        q = P - C
        t = q @ D
        return np.linalg.norm(q - t[:, None] * D, axis=1)

    best = None
    for d0, cinit in inits:
        r0 = float(np.median(radial(d0, cinit)))
        f_scale = max(0.10 * r0, 0.005)
        x0 = np.concatenate((d0, cinit, [r0]))

        def fun(x: np.ndarray) -> np.ndarray:
            d = unit(x[:3])
            return radial(d, x[3:6]) - x[6]

        try:
            res = least_squares(
                fun, x0, loss="soft_l1", f_scale=f_scale,
                max_nfev=80, xtol=1e-7, ftol=1e-7, gtol=1e-7,
            )
        except Exception:
            continue
        d = unit(res.x[:3])
        rad = radial(d, res.x[3:6])
        r = float(res.x[6])
        cost = float(res.cost)
        cand = (cost, d, res.x[3:6], r, rad)
        if best is None or cost < best[0]:
            best = cand
    if best is None:
        return None
    cost, d, c, r, rad = best
    return {
        "axis": d,
        "center": np.asarray(c, dtype=np.float64),
        "radius": float(r),
        "cost": float(cost),
        "rms": float(np.sqrt(np.mean((rad - r) ** 2))),
        "median_abs": float(np.median(np.abs(rad - r))),
    }


def robust_normal_axis(
    normals: np.ndarray,
    *,
    tol: float = 0.30,
    iters: int = 80,
    max_eval: int = 512,
    min_q: float = 0.05,
    min_in: int = 40,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """RANSAC a plane through the origin in normal space.

    The plane normal is the cylinder axis; side normals are inliers and cap
    normals are outliers.  Mirrors the previous normal-axis experiment.
    """
    n = np.asarray(normals, dtype=np.float64)
    L = np.linalg.norm(n, axis=1)
    n = n[L > 0.5]
    if len(n) < max(min_in, 10):
        return None
    rng = np.random.default_rng(seed)
    ns = n if len(n) <= max_eval else n[rng.choice(len(n), max_eval, replace=False)]
    # Candidate directions: normal covariance minor axis + pairwise crosses.
    _, v = sym_eig(ns.T @ ns)
    cands = [unit(v[:, 2])]
    if len(ns) >= 2:
        idx = rng.integers(0, len(ns), size=(iters, 2))
        for i, j in idx:
            if i == j:
                continue
            a = np.cross(ns[i], ns[j])
            ln = float(np.linalg.norm(a))
            if ln > 0.2:
                cands.append(a / ln)
    if not cands:
        return None
    A = np.asarray(cands, dtype=np.float64)
    counts = (np.abs(A @ ns.T) < tol).sum(axis=1)
    order = np.argsort(-counts)
    best = None
    for k in order[: min(40, len(order))]:
        if counts[k] < min_in:
            break
        ni = ns[np.abs(ns @ A[k]) < tol]
        if len(ni) < min_in:
            continue
        w, vi = sym_eig(ni.T @ ni)
        q = float(w[1] / max(w[0], EPS))
        if q < min_q:
            continue
        if best is None or counts[k] > best[0]:
            best = (int(counts[k]), unit(vi[:, 2]), q)
    if best is None:
        return None
    axis = best[1]
    for _ in range(3):
        inl = np.abs(n @ axis) < tol
        if int(inl.sum()) < min_in:
            return None
        w, vi = sym_eig(n[inl].T @ n[inl])
        axis = unit(vi[:, 2])
    inl = np.abs(n @ axis) < tol
    if int(inl.sum()) < min_in:
        return None
    w, vi = sym_eig(n[inl].T @ n[inl])
    axis = unit(vi[:, 2])
    q = float(w[1] / max(w[0], EPS))
    return {
        "axis": axis,
        "q": q,
        "inlier_frac": float(inl.mean()),
        "n_inliers": int(inl.sum()),
        "n": int(len(n)),
        "cap_axis": None,
    }


def cap_evidence(
    pts: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    planarity_max: float = 0.12,
    iso_max: float = 2.5,
    normal_conc_min: float = 0.80,
    normal_align_min: float = 0.80,
) -> dict[str, Any]:
    """Heuristic for an end-cap view (a planar disk with concentrated normals).

    A flat disk's PCA major axis is arbitrary; its cylinder axis is the plane
    normal.  Requiring both point-cloud planarity and normal concentration
    keeps a narrow visible side strip from being mistaken for a cap.
    """
    ps = point_shape(pts)
    out: dict[str, Any] = {
        "planarity": ps["planarity"],
        "inplane_aspect": ps["inplane_aspect"],
        "point_axis_minor": ps["axis_minor"],
        "point_elong": ps["elong"],
    }
    npf = normal_parts(normals) if normals is not None else None
    if npf is not None:
        align = abs(float(npf["cap_axis"] @ ps["axis_minor"]))
        out.update(
            normal_n=npf["n"],
            normal_mean=npf["mean"],
            normal_cap_axis=npf["cap_axis"],
            normal_concentration=npf["concentration"],
            normal_cap_conc_ratio=npf["cap_conc_ratio"],
            normal_side_plane_ratio=npf["side_plane_ratio"],
            normal_align=align,
        )
        conc_ok = npf["concentration"] >= normal_conc_min
        align_ok = align >= normal_align_min
    else:
        conc_ok = False
        align_ok = False
    geom_ok = (
        ps["planarity"] <= planarity_max
        and ps["inplane_aspect"] <= iso_max
    )
    norm_ok = conc_ok and align_ok
    out["cap_geom_gate"] = bool(geom_ok)
    out["cap_norm_gate"] = bool(geom_ok and norm_ok)
    out["cap_gate"] = bool(geom_ok and norm_ok)
    out["cap_axis"] = (
        unit(npf["mean"]) if npf is not None and float(np.linalg.norm(npf["mean"])) > 1e-9
        else unit(ps["axis_minor"])
    )
    return out


# ---------------------------------------------------------------------------
# Minimum-enclosing-cylinder axis (a robust extremal-geometry alternative)
# ---------------------------------------------------------------------------

def _sphere_dirs(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    return np.stack(
        (np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)),
        axis=1,
    )


def _orth_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = unit(d)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = unit(np.cross(ref, d))
    v = unit(np.cross(d, u))
    return u, v


def _mec_score(P: np.ndarray, d: np.ndarray) -> tuple[float, float, float]:
    u, v = _orth_basis(d)
    proj = np.stack((P @ u, P @ v), axis=1).astype(np.float32)
    _, radius = cv2.minEnclosingCircle(proj)
    t = P @ d
    lo = float(np.quantile(t, 0.02))
    hi = float(np.quantile(t, 0.98))
    length = max(hi - lo, 0.0)
    radius = max(float(radius), 1e-9)
    return length / radius, length, radius


def _rotate_dir(d: np.ndarray, u: np.ndarray, v: np.ndarray,
                angle: float) -> np.ndarray:
    return unit(d * math.cos(angle) + u * math.sin(angle))


def _normals_with_valid(normals: np.ndarray, points: np.ndarray):
    n = np.asarray(normals, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    L = np.linalg.norm(n, axis=1)
    ok = L > 0.5
    return p[ok], n[ok] / L[ok, None]


def normal_mode_cap(
    pts: np.ndarray,
    normals: np.ndarray,
    *,
    cone_deg: float = 35.0,
    planarity_max: float = 0.15,
    iso_max: float = 2.5,
    min_selected: int = 50,
    min_fraction: float = 0.05,
    normal_conc_min: float = 0.97,
    mode_samples: int = 120,
    mode_iters: int = 12,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """Detect a planar circular end-cap as a subset of points with a common normal.

    A cylinder side has normals on a plane and projects to an elongated strip;
    a cap has normals clustered along the cylinder axis and its points form an
    isotropic disk.  We test the dominant normal modes by selecting points
    whose normals lie within a cone around the mode, then checking that the
    selected points are planar and in-plane isotropic.  This catches end-cap
    views even when the cap is only a small fraction of the visible mask.
    """
    p, n = _normals_with_valid(normals, pts)
    if len(p) < max(min_selected, 20):
        return None
    if len(p) > 3000:
        idx = np.random.default_rng(seed).choice(len(p), 3000, replace=False)
        p, n = p[idx], n[idx]
    # Coarse mode candidates.  Evaluating every normal against a sample is
    # cheap; deduplicate modes separated by more than 30 degrees.
    rng = np.random.default_rng(seed + 1)
    ns = n if len(n) <= 500 else n[rng.choice(len(n), 500, replace=False)]
    modes = []
    if len(n):
        modes.append(unit(n.mean(axis=0)))
    _, vn = sym_eig(n.T @ n / len(n))
    modes.extend([unit(vn[:, i]) for i in range(3)])
    # Point-mean-normal modes: for cylinder sides these are radial directions;
    # for caps the mean normal is already the cap normal.
    for _ in range(mode_iters if len(ns) else 0):
        j = int(rng.integers(0, len(ns)))
        modes.append(unit(ns[j]))
    # Greedy support score for candidate directions (cone degree 30).
    cos_cone = math.cos(math.radians(30.0))
    keep_modes = []
    for d in modes:
        if not np.all(np.isfinite(d)) or np.linalg.norm(d) < 0.5:
            continue
        if any(abs(float(d @ q)) >= math.cos(math.radians(30.0)) for q in keep_modes):
            continue
        keep_modes.append(d)
    # Rank modes by support.
    scored = []
    for d in keep_modes:
        cnt = int((np.abs(n @ d) >= cos_cone).sum())
        scored.append((cnt, d))
    scored.sort(key=lambda x: -x[0])
    cos_select = math.cos(math.radians(cone_deg))
    for _, d in scored[:8]:
        sel = np.abs(n @ d) >= cos_select
        if int(sel.sum()) < max(min_selected, int(min_fraction * len(p))):
            continue
        sel_n = n[sel]
        sel_mean = sel_n.mean(axis=0)
        sel_conc = float(np.linalg.norm(sel_mean))
        if sel_conc < normal_conc_min:
            continue
        ps = point_shape(p[sel])
        if ps["planarity"] > planarity_max:
            continue
        if ps["inplane_aspect"] > iso_max:
            continue
        align = abs(float(d @ ps["axis_minor"]))
        if align < 0.80:
            continue
        return {
            "axis": unit(ps["axis_minor"]),
            "normal_mode": d,
            "n_selected": int(sel.sum()),
            "fraction": float(sel.mean()),
            "planarity": ps["planarity"],
            "inplane_aspect": ps["inplane_aspect"],
            "align": align,
            "normal_concentration": sel_conc,
        }
    return None


def normal_mode_patch(
    pts: np.ndarray,
    normals: np.ndarray,
    *,
    cone_deg: float = 30.0,
    normal_conc_min: float = 0.88,
    elong_max: float = 2.2,
    min_selected: int = 50,
    min_fraction: float = 0.05,
    mode_iters: int = 12,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """Detect a compact, normal-coherent patch (e.g. a domed end face).

    Unlike normal_mode_cap this does not require the patch to be planar.  A
    standing cylinder seen from above can expose a curved top shoulder whose
    normals point along the cylinder axis; the patch is compact and normal-
    coherent but not flat.  Cylinder-side patches selected by one normal
    direction are elongated along the cylinder axis and are rejected by the
    point-elongation test.
    """
    p, n = _normals_with_valid(normals, pts)
    if len(p) < max(min_selected, 20):
        return None
    if len(p) > 3000:
        idx = np.random.default_rng(seed).choice(len(p), 3000, replace=False)
        p, n = p[idx], n[idx]
    rng = np.random.default_rng(seed + 1)
    ns = n if len(n) <= 500 else n[rng.choice(len(n), 500, replace=False)]
    modes = []
    if len(n):
        modes.append(unit(n.mean(axis=0)))
    _, vn = sym_eig(n.T @ n / len(n))
    modes.extend([unit(vn[:, i]) for i in range(3)])
    for _ in range(mode_iters if len(ns) else 0):
        modes.append(unit(ns[int(rng.integers(0, len(ns)))]))
    cos_cone = math.cos(math.radians(30.0))
    keep = []
    for d in modes:
        if not np.all(np.isfinite(d)) or np.linalg.norm(d) < 0.5:
            continue
        if any(abs(float(d @ q)) >= math.cos(math.radians(30.0)) for q in keep):
            continue
        keep.append(d)
    scored = [(int((np.abs(n @ d) >= cos_cone).sum()), d) for d in keep]
    scored.sort(key=lambda x: -x[0])
    cos_select = math.cos(math.radians(cone_deg))
    for _, d in scored[:8]:
        sel = np.abs(n @ d) >= cos_select
        if int(sel.sum()) < max(min_selected, int(min_fraction * len(p))):
            continue
        sel_n = n[sel]
        sel_mean = sel_n.mean(axis=0)
        sel_conc = float(np.linalg.norm(sel_mean))
        if sel_conc < normal_conc_min:
            continue
        ps = point_shape(p[sel])
        if ps["elong"] > elong_max:
            continue
        return {
            "axis": unit(sel_mean),
            "normal_mode": unit(d),
            "n_selected": int(sel.sum()),
            "fraction": float(sel.mean()),
            "normal_concentration": sel_conc,
            "elong": ps["elong"],
            "planarity": ps["planarity"],
        }
    return None


def mec_axis(
    pts: np.ndarray,
    *,
    n_dirs: int = 320,
    n_sample: int = 320,
    top_k: int = 5,
    seed: int = 20261218,
) -> dict[str, Any] | None:
    """Minimum-enclosing-cylinder axis by direction search.

    For each direction, points are projected onto the perpendicular plane; the
    cylinder radius is the minimum enclosing circle of that projection.  The
    axis maximizes robust length / radius.  A coarse Fibonacci search is
    refined with coordinate descent around its best candidates.
    """
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 20:
        return None
    rng = np.random.default_rng(seed)
    if len(p) > n_sample:
        p = p[rng.choice(len(p), n_sample, replace=False)]
    # Include the PCA directions among the coarse candidates.
    _, v = sym_eig((p - p.mean(0)).T @ (p - p.mean(0)))
    cands = [unit(v[:, i]) for i in range(3)]
    dirs = _sphere_dirs(n_dirs)
    # Cheap orientation dedup is unnecessary: score is sign-invariant.
    all_dirs = np.vstack((np.asarray(cands), dirs))
    scores = np.empty(len(all_dirs), dtype=np.float64)
    for i, d in enumerate(all_dirs):
        scores[i] = _mec_score(p, d)[0]
    order = np.argsort(-scores)
    best_i = int(order[0])
    best_d = unit(all_dirs[best_i])
    best_score = float(scores[best_i])

    # Refine several coarse peaks.  Coordinate descent uses tangent-plane
    # neighbors at shrinking angular steps.
    for k in order[: min(top_k, len(order))]:
        d = unit(all_dirs[int(k)])
        s = float(scores[int(k)])
        for step_deg in (8.0, 4.0, 2.0, 1.0, 0.5):
            step = math.radians(step_deg)
            u, vv = _orth_basis(d)
            improved = True
            while improved:
                improved = False
                for ang in (0.0, step, -step):
                    # Explore the two tangent axes.
                    for base in (u, vv):
                        cand = unit(d + math.tan(ang) * base)
                        cs = _mec_score(p, cand)[0]
                        if cs > s + 1e-9:
                            d, s = cand, cs
                            improved = True
                            break
                    if improved:
                        break
                if not improved:
                    break
        if s > best_score:
            best_score, best_d = s, d

    # Ambiguity: fraction of coarse directions close to the best score.
    near = float(np.mean(scores >= 0.98 * max(best_score, 1e-9)))
    return {
        "axis": best_d,
        "aspect": float(best_score),
        "near_peak_frac": near,
        "n_dirs": int(len(all_dirs)),
    }


# ---------------------------------------------------------------------------
# 2D silhouette estimators
# ---------------------------------------------------------------------------

def mask_pca_axis_2d(mask: np.ndarray) -> dict[str, Any] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    pts = np.stack((xs, ys), axis=1).astype(np.float64)
    w, v = sym_eig(np.cov(pts.T, bias=True))
    aspect = float(math.sqrt(max(w[0], 0.0) / max(w[1], EPS)))
    axis = v[:, 0]
    return {"axis": axis, "aspect": aspect}


def mask_minrect_axis_2d(mask: np.ndarray) -> dict[str, Any] | None:
    m = np.asarray(mask, dtype=np.uint8)
    if int(m.sum()) < 10:
        return None
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Use the convex hull of all pixels: fragmented/occluded masks still get
    # one enclosed rectangle instead of an arbitrary largest fragment.
    all_pts = np.stack((np.nonzero(m)[1], np.nonzero(m)[0]), axis=1)
    hull = cv2.convexHull(all_pts.astype(np.float32))
    if len(hull) < 3:
        return None
    rect = cv2.minAreaRect(hull)
    corners = cv2.boxPoints(rect).astype(np.float64)
    e0 = corners[1] - corners[0]
    e1 = corners[2] - corners[1]
    l0 = float(np.linalg.norm(e0))
    l1 = float(np.linalg.norm(e1))
    if max(l0, l1) <= 1e-9:
        return None
    axis = e0 if l0 >= l1 else e1
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    return {
        "axis": axis,
        "aspect": float(max(l0, l1) / max(min(l0, l1), 1e-9)),
        "long_side": float(max(l0, l1)),
        "short_side": float(min(l0, l1)),
    }


def mask_symmetry_axis_2d(
    mask: np.ndarray,
    *,
    n_angles: int = 90,
) -> dict[str, Any] | None:
    """Bilateral-symmetry axis of a 2D mask (max reflection IoU)."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    pts = np.stack((xs, ys), axis=1).astype(np.float64)
    c = pts.mean(axis=0)
    q = pts - c
    # Work on a bounded crop so reflections are cheap.
    x0, x1 = max(0, xs.min() - 2), min(m.shape[1] - 1, xs.max() + 2)
    y0, y1 = max(0, ys.min() - 2), min(m.shape[0] - 1, ys.max() + 2)
    crop = m[y0:y1 + 1, x0:x1 + 1]
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    ptsc = np.stack((xx.ravel(), yy.ravel()), axis=1).astype(np.float64)
    vals = crop.ravel().astype(bool)
    best_iou = -1.0
    scores = []
    for k in range(n_angles):
        ang = math.pi * k / n_angles
        # reflect query points across the line through the crop centroid
        u = np.array([math.cos(ang), math.sin(ang)])
        n = np.array([-u[1], u[0]])
        qp = ptsc - ptsc[vals].mean(axis=0)
        refl = qp - 2.0 * (qp @ n)[:, None] * n
        # map reflected point back to nearest pixel
        rx = np.rint(refl[:, 0] + ptsc[vals].mean(axis=0)[0]).astype(int)
        ry = np.rint(refl[:, 1] + ptsc[vals].mean(axis=0)[1]).astype(int)
        ok = (rx >= 0) & (rx < crop.shape[1]) & (ry >= 0) & (ry < crop.shape[0])
        hit = np.zeros(len(rx), dtype=bool)
        hit[ok] = crop[ry[ok], rx[ok]]
        iou = float(hit.sum()) / max(int(vals.sum()), 1)
        scores.append(iou)
        if iou > best_iou:
            best_iou = iou
            best_ang = ang
    # Two-axis ambiguity: the perpendicular direction is equally symmetric for
    # a rectangle, so this score alone cannot choose long vs short axis.
    scores = np.asarray(scores)
    # Confidence of a dominant orientation over its perpendicular partner.
    k = int(round(best_ang / (math.pi / n_angles)))
    partner = (k + n_angles // 2) % n_angles
    margin = float(best_iou - scores[partner])
    axis = np.array([math.cos(best_ang), math.sin(best_ang)])
    return {
        "axis": axis,
        "iou": float(best_iou),
        "margin": margin,
    }


__all__ = [
    "cap_evidence",
    "cylinder_ls_axis",
    "mask_minrect_axis_2d",
    "mask_pca_axis_2d",
    "mask_symmetry_axis_2d",
    "normal_mode_cap",
    "normal_mode_patch",
    "normal_cylinder_axis",
    "mec_axis",
    "normal_parts",
    "ols_line_axis",
    "pca_axis",
    "pca_parts",
    "point_shape",
    "robust_normal_axis",
    "trimmed_pca_axis",
]
