"""Decision rules that turn geometry features into a fall alarm.

These are the rules compared in the CylinDeRS geometry experiments.  The
production rule used by :meth:`verify3d.tipping.TippingJudge.judge_by_geometry`
is ``decide_2d_and_cyl``: the 2D minimum-area-rectangle long axis and a 3D
normal-aware cylinder must both exceed the angle threshold.
"""

from __future__ import annotations


def _any(det, fn):
    return any(fn(c) for c in det.get("clusters", []))


def _gt_angle(cluster, key):
    value = cluster.get(key)
    return None if value is None else float(value)


def _cap_angle(cluster, key):
    cap = cluster.get(key)
    if not isinstance(cap, dict):
        return None
    return cap.get("angle")


def whole_n_points(det) -> int:
    """Number of depth-filtered points in the whole instance mask."""
    whole = det.get("whole")
    if not isinstance(whole, dict):
        return 0
    return int(whole.get("n_points", 0) or 0)


def decide_pca(det, angle_thr, **kw):
    return _any(
        det,
        lambda c: (
            c.get("n_points", 0) >= kw.get("min_points", 50)
            and c.get("elong_pca", 0) >= kw.get("min_elong", 2.0)
            and (_gt_angle(c, "angle_pca") or -1) > angle_thr
        ),
    )


def decide_trim(det, angle_thr, **kw):
    return _any(
        det,
        lambda c: (
            c.get("n_points", 0) >= kw.get("min_points", 50)
            and c.get("elong_trim", 0) >= kw.get("min_elong", 2.0)
            and (_gt_angle(c, "angle_trim") or -1) > angle_thr
        ),
    )


def decide_linreg(det, angle_thr, angle_key="angle_linreg_maxvar", **kw):
    """3D OLS line fit; no elongation gate because OLS is not PCA-shaped."""
    return _any(
        det,
        lambda c: (
            c.get("n_points", 0) >= kw.get("min_points", 50)
            and (_gt_angle(c, angle_key) or -1) > angle_thr
        ),
    )


def decide_cyl(det, angle_thr, angle_key="angle_cyl_norm", **kw):
    """3D cylinder axis; the fit itself defines the reliable support."""
    return _any(
        det,
        lambda c: (
            c.get("n_points", 0) >= kw.get("min_points", 50)
            and (_gt_angle(c, angle_key) or -1) > angle_thr
        ),
    )


def decide_pca_cap(
    det,
    angle_thr,
    gate_key="cap_geom_gate",
    cap_angle_key="angle_cap_geom",
    **kw,
):
    def f(c):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            return False
        if c.get(gate_key):
            angle = _gt_angle(c, cap_angle_key)
            return angle is not None and angle > angle_thr
        return (
            c.get("elong_pca", 0) >= kw.get("min_elong", 2.0)
            and (_gt_angle(c, "angle_pca") or -1) > angle_thr
        )

    return _any(det, f)


def decide_normal_side(
    det,
    angle_thr,
    qmin=0.05,
    fmin=0.5,
    fallback=False,
    **kw,
):
    def f(c):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            return False
        ok = (
            c.get("axis_normal_side") is not None
            and c.get("normal_q", 0) >= qmin
            and c.get("normal_inlier_frac", 0) >= fmin
        )
        if ok:
            return (_gt_angle(c, "angle_normal_side") or -1) > angle_thr
        if fallback:
            return (
                c.get("elong_pca", 0) >= kw.get("min_elong", 2.0)
                and (_gt_angle(c, "angle_pca") or -1) > angle_thr
            )
        return False

    return _any(det, f)


def decide_adaptive(det, angle_thr, cap_key="nmcap_mid", qmin=0.05,
                    fmin=0.5, **kw):
    def f(c):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            return False
        cap_a = _cap_angle(c, cap_key)
        if cap_a is not None:
            return cap_a > angle_thr
        ok = (
            c.get("axis_normal_side") is not None
            and c.get("normal_q", 0) >= qmin
            and c.get("normal_inlier_frac", 0) >= fmin
        )
        if ok:
            return (_gt_angle(c, "angle_normal_side") or -1) > angle_thr
        return (
            c.get("elong_pca", 0) >= kw.get("min_elong", 2.0)
            and (_gt_angle(c, "angle_pca") or -1) > angle_thr
        )

    return _any(det, f)


def decide_adaptive_cap_only(det, angle_thr, cap_key="nmcap_mid", **kw):
    def f(c):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            return False
        angle = _cap_angle(c, cap_key)
        if angle is not None:
            return angle > angle_thr
        return (
            c.get("elong_pca", 0) >= kw.get("min_elong", 2.0)
            and (_gt_angle(c, "angle_pca") or -1) > angle_thr
        )

    return _any(det, f)


def decide_mec(det, angle_thr, cap_key=None, aspect_min=2.0, **kw):
    def f(c):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            return False
        if cap_key:
            angle = _cap_angle(c, cap_key)
            if angle is not None:
                return angle > angle_thr
        return (
            c.get("mec_aspect", 0) >= aspect_min
            and (_gt_angle(c, "angle_mec") or -1) > angle_thr
        )

    return _any(det, f)


def decide_2d(det, angle_thr, angle_key="angle_2d_minrect",
              aspect_key="aspect_2d_minrect", aspect_min=0.0, **kw):
    angle = det.get(angle_key)
    if angle is None:
        return False
    if det.get(aspect_key, 0) < aspect_min:
        return False
    return float(angle) > angle_thr


def decide_2d_and(
    det,
    angle_thr,
    angle_key="angle_2d_minrect",
    aspect_key="aspect_2d_minrect",
    aspect_min=0.0,
    base="pca",
    base_cap_key=None,
    **kw,
):
    angle = det.get(angle_key)
    if angle is None or float(angle) <= angle_thr:
        return False
    if det.get(aspect_key, 0) < aspect_min:
        return False
    if base == "pca":
        return decide_pca(det, angle_thr, **kw)
    if base == "trim":
        return decide_trim(det, angle_thr, **kw)
    if base == "normal":
        return decide_normal_side(det, angle_thr, fallback=False, **kw)
    if base == "adaptive":
        return decide_adaptive(
            det, angle_thr, cap_key=base_cap_key or "nmcap_mid", **kw
        )
    if base == "whole_normal":
        return wrap_whole(decide_normal_side)(det, angle_thr, fallback=False, **kw)
    if base == "whole_adaptive":
        return wrap_whole(decide_adaptive)(
            det, angle_thr, cap_key=base_cap_key or "nmcap_mid", **kw
        )
    raise ValueError(base)


def decide_2d_fallback_3d(
    det,
    angle_thr,
    angle_key="angle_2d_minrect",
    aspect_key="aspect_2d_minrect",
    aspect_max=1.5,
    base="adaptive",
    **kw,
):
    """Use 2D when the silhouette has enough aspect; otherwise fall back to 3D."""
    if det.get(aspect_key, 0) >= aspect_max:
        angle = det.get(angle_key)
        return angle is not None and float(angle) > angle_thr
    if base == "pca":
        return decide_pca(det, angle_thr, **kw)
    if base == "trim":
        return decide_trim(det, angle_thr, **kw)
    if base == "normal":
        return decide_normal_side(det, angle_thr, fallback=False, **kw)
    if base == "adaptive":
        return decide_adaptive(det, angle_thr, **kw)
    if base == "whole_normal":
        return wrap_whole(decide_normal_side)(det, angle_thr, fallback=False, **kw)
    raise ValueError(base)


def decide_2d_and_2d(
    det,
    angle_thr,
    angle_keys=(),
    aspect_keys=(),
    aspect_min=0.0,
    base=None,
    base_cap_key=None,
    **kw,
):
    for key in angle_keys:
        angle = det.get(key)
        if angle is None or float(angle) <= angle_thr:
            return False
    for key in aspect_keys:
        if det.get(key, 0) < aspect_min:
            return False
    if base is None:
        return True
    if base == "pca":
        return decide_pca(det, angle_thr, **kw)
    if base == "trim":
        return decide_trim(det, angle_thr, **kw)
    if base == "normal":
        return decide_normal_side(det, angle_thr, fallback=False, **kw)
    if base == "whole_normal":
        return wrap_whole(decide_normal_side)(det, angle_thr, fallback=False, **kw)
    if base == "adaptive":
        return decide_adaptive(
            det, angle_thr, cap_key=base_cap_key or "nmcap_mid", **kw
        )
    raise ValueError(base)


def decide_2d_and_linreg(det, angle_thr, angle_key="angle_linreg_y",
                         whole=False, **kw):
    """Require both the 2D silhouette alarm and a 3D OLS alarm."""
    angle = det.get("angle_2d_minrect")
    if angle is None or float(angle) <= angle_thr:
        return False
    if whole:
        w = det.get("whole")
        if not isinstance(w, dict):
            return False
        value = w.get(angle_key)
        return value is not None and float(value) > angle_thr
    for c in det.get("clusters", []):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            continue
        value = c.get(angle_key)
        if value is not None and float(value) > angle_thr:
            return True
    return False


def decide_2d_and_cyl(
    det,
    angle_thr,
    angle_key="angle_cyl_norm",
    whole=False,
    **kw,
):
    """Require both the 2D silhouette alarm and a 3D cylinder alarm.

    ``min_whole_points`` optionally applies the global small-sample guard
    used by the final operating point: if the whole mask has fewer than that
    many depth-filtered points, no alarm is raised.
    """
    min_whole = int(kw.get("min_whole_points", 0) or 0)
    if min_whole and whole_n_points(det) < min_whole:
        return False
    angle = det.get("angle_2d_minrect")
    if angle is None or float(angle) <= angle_thr:
        return False
    if whole:
        w = det.get("whole")
        if not isinstance(w, dict):
            return False
        value = w.get(angle_key)
        return value is not None and float(value) > angle_thr
    for c in det.get("clusters", []):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            continue
        value = c.get(angle_key)
        if value is not None and float(value) > angle_thr:
            return True
    return False


def decide_elong_switch(
    det,
    angle_thr,
    *,
    ratio_key="whole",
    threshold=50.0,
    high="pca",
    low="2d_cyl",
    **kw,
):
    """Choose a branch from the point-cloud eigenvalue ratio.

    This reproduces the 2026-12-21 switching experiment.  ``ratio_key`` is
    either ``whole`` (whole mask ``elong_pca``) or ``cluster`` (maximum
    ``elong_pca`` among clusters with enough points).  ``high`` is the rule
    used when the ratio is at least ``threshold`` and ``low`` otherwise.
    The branches are ``pca`` (pure 3D PCA) and ``2d_cyl`` (2D minrect AND
    normal-cylinder).
    """
    min_whole = int(kw.get("min_whole_points", 0) or 0)
    if min_whole and whole_n_points(det) < min_whole:
        return False

    if ratio_key == "whole":
        whole = det.get("whole")
        ratio = float(whole.get("elong_pca", 0.0)) if isinstance(whole, dict) else 0.0
    elif ratio_key == "cluster":
        ratio = 0.0
        min_points = int(kw.get("min_points", 50))
        for cluster in det.get("clusters", []):
            if cluster.get("n_points", 0) >= min_points:
                ratio = max(ratio, float(cluster.get("elong_pca", 0.0) or 0.0))
    else:
        raise ValueError("ratio_key must be 'whole' or 'cluster'")

    branches = {"pca": decide_pca, "2d_cyl": decide_2d_and_cyl}
    if high not in branches or low not in branches:
        raise ValueError("branch rules must be 'pca' or '2d_cyl'")
    decision = branches[high] if ratio >= threshold else branches[low]
    return bool(decision(det, angle_thr, **kw))


def decide_veto(
    det,
    angle_thr,
    use_normal=True,
    use_cap=True,
    cap_key="cap_norm_gate",
    cap_angle_key="angle_cap_geom",
    require_2d=False,
    angle2d_key="angle_2d_minrect",
    angle2d_thr=None,
    **kw,
):
    """Conservative rule: a reliable side/cap axis may veto a PCA alarm."""

    def f(c):
        if c.get("n_points", 0) < kw.get("min_points", 50):
            return False
        pca_ok = (
            c.get("elong_pca", 0) >= kw.get("min_elong", 2.0)
            and (_gt_angle(c, "angle_pca") or -1) > angle_thr
        )
        if not pca_ok:
            return False
        if use_cap and c.get(cap_key):
            cap_angle = _gt_angle(c, cap_angle_key)
            if cap_angle is not None and cap_angle <= angle_thr:
                return False
        if use_normal and c.get("axis_normal_side") is not None:
            nq = c.get("normal_q", 0)
            nin = c.get("normal_inlier_frac", 0)
            if nq >= kw.get("qmin", 0.05) and nin >= kw.get("fmin", 0.5):
                normal_angle = _gt_angle(c, "angle_normal_side")
                if normal_angle is not None and normal_angle <= angle_thr:
                    return False
        return True

    if require_2d:
        angle = det.get(angle2d_key)
        limit = angle2d_thr if angle2d_thr is not None else angle_thr
        if angle is None or float(angle) <= limit:
            return False
    return _any(det, f)


def decide_2d_with_cluster_gate(
    det,
    angle_thr,
    angle_key="angle_2d_minrect",
    cluster_min_points=50,
    min_elong=None,
    **kw,
):
    angle = det.get(angle_key)
    if angle is None or float(angle) <= angle_thr:
        return False
    for c in det.get("clusters", []):
        if c.get("n_points", 0) < cluster_min_points:
            continue
        if min_elong is not None and c.get("elong_pca", 0) < min_elong:
            continue
        return True
    return False


def wrap_whole(decide_fn):
    def f(det, angle_thr, **kw):
        whole = det.get("whole")
        if not isinstance(whole, dict):
            return False
        return decide_fn({"clusters": [whole]}, angle_thr, **kw)

    return f


__all__ = [
    "decide_2d",
    "decide_2d_and",
    "decide_2d_and_2d",
    "decide_2d_and_cyl",
    "decide_2d_and_linreg",
    "decide_2d_fallback_3d",
    "decide_2d_with_cluster_gate",
    "decide_elong_switch",
    "decide_adaptive",
    "decide_adaptive_cap_only",
    "decide_cyl",
    "decide_linreg",
    "decide_mec",
    "decide_normal_side",
    "decide_pca",
    "decide_pca_cap",
    "decide_trim",
    "decide_veto",
    "whole_n_points",
    "wrap_whole",
]
