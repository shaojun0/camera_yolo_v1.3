"""RANSAC 圆柱拟合:矮胖瓶的轴向估计(实验分支专用,生产 judge_by_3d 不受影响)。

背景:CylinDeRS 公开集里大量矮胖瓶(长径比 L/(2r) ≈ 1),点云覆盖侧面+两端端面时
PCA 最大方差方向落在"瓶底缘-瓶头顶"的对角线上,轴向偏差可达 45-80°,是误报主源
(缓存抽样实测:L1/L2≈1.1-1.3 的瓶 PCA 角 41-88°)。圆柱拟合直接对"侧面点到轴
等距"的几何建模,不依赖方差最大化,对矮胖瓶天然免疫。

法向来源:MoGe 点图 (H,W,3) 中心差分叉积(fp16 量化下 step=2 实测中位噪声 ~7°,
只用于 RANSAC 假设生成;最终轴向由内点法向协方差最小特征向量给出,千点平均后误差 <<1°)。
"""

import numpy as np


def point_map_normals(points, valid, step=2):
    """逐像素表面法向:点图中心差分 → 叉积,并统一朝向相机一侧。

    points: (H,W,3) float;valid: (H,W) bool;step: 差分半窗(像素,≥2)。
    返回 (normals (H,W,3) float64, ok (H,W) bool)。无效像素法向为 0 向量。
    朝向约定:可见表面法向朝向相机(n·p<0,p 为相机系位置)⇒ 对外侧面即"外法向"。
    """
    P = np.nan_to_num(np.asarray(points, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    V = np.asarray(valid, bool)
    H, W, _ = P.shape
    N = np.zeros((H, W, 3), np.float64)
    s = int(step)
    if s < 1 or H <= 2 * s or W <= 2 * s:
        return N, np.zeros((H, W), bool)
    du = P[s:H - s, 2 * s:] - P[s:H - s, :W - 2 * s]
    dv = P[2 * s:, s:W - s] - P[:H - 2 * s, s:W - s]
    core_ok = (V[s:H - s, 2 * s:] & V[s:H - s, :W - 2 * s]
               & V[2 * s:, s:W - s] & V[:H - 2 * s, s:W - s])
    n = np.cross(du, dv)
    ln = np.linalg.norm(n, axis=2)
    good = core_ok & (ln > 1e-9)
    N[s:H - s, s:W - s][good] = n[good] / ln[good][:, None]
    flip = (N * P).sum(axis=2) > 0  # 定向:朝向相机(相机在原点)
    N[flip] = -N[flip]
    return N, np.linalg.norm(N, axis=2) > 0


def pca_axis(pts):
    """PCA 主轴与伸长比(与 tipping.judge_by_3d 同式)。返回 (axis, elong)。"""
    c = pts.mean(axis=0)
    eigval, eigvec = np.linalg.eigh(np.cov((pts - c).T))
    axis = eigvec[:, int(np.argmax(eigval))]
    elong = float(eigval[-1] / max(eigval[-2], 1e-12))
    return axis / np.linalg.norm(axis), elong


def _radius_peak(dist, bins=32):
    """径向距离直方图峰 → 半径估计。侧面+瓶口缘在 r 处成尖峰;端面摊在 [0,r] 是背景台。"""
    hi = float(dist.max())
    if hi <= 0:
        return None
    hist, edges = np.histogram(dist, bins=bins, range=(0.0, hi * 1.05 + 1e-9))
    k = int(np.argmax(hist))
    w = edges[1] - edges[0]
    sel = dist[(dist >= max(edges[k] - w, 0.0)) & (dist <= edges[k + 1] + w)]
    return float(np.median(sel)) if len(sel) else None


def fit_cylinder(pts, normals, rng=None, iters=300, min_inlier=0.35,
                 tol_frac=0.15, sub_hyp=4000, sub_inl=6000, body_trim=0.2,
                 debug=False):
    """RANSAC 圆柱拟合(瓶身中段)。

    pts: (N,3) float64;normals: (N,3) 与 pts 对齐(已定向,无效点可为 0 向量)。
    返回 dict(axis, point, radius, inlier_ratio, inlier, span, normal_consistency)
    或 None(拟合失败)。
    流程:RANSAC 假设(轴=法向叉积,位/r=4x4 线性解,半径直方图峰) → 法向协方差
    精炼 + (X⊥,r) 联合最小二乘(只接受不变差的状态) → 瓶身截取:内点沿轴向两端
    各裁 body_trim(头锥/瓶底缘出局,只用中段圆柱) → 终门禁。
    否决门:内点率 < min_inlier / 法向-径向一致性 < 0.8(平面伪圆柱出局) /
    轴向瓶身跨度 < 1.1r(斜看薄盘、退化团块)。
    已知限制:局部呈圆柱带的曲面(球)可通过全部门禁——真实输入(SAM3 气瓶 mask)
    不存在该形态,不做专项防御。
    """
    pts = np.ascontiguousarray(pts, np.float64)
    normals = np.ascontiguousarray(normals, np.float64)
    n_all = len(pts)
    if n_all < 200 or rng is None:
        return None
    ok = np.linalg.norm(normals, axis=1) > 1e-6
    idx_ok = np.nonzero(ok)[0]
    if len(idx_ok) < 100:
        return None
    sub = idx_ok if len(idx_ok) <= sub_hyp else rng.choice(idx_ok, sub_hyp, replace=False)
    sub_in = sub if len(sub) <= sub_inl else rng.choice(sub, sub_inl, replace=False)
    pts_in = pts[sub_in]
    extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

    def _dist_axis(P, d, X):
        rel = P - X
        t = rel @ d
        return np.linalg.norm(rel - np.outer(t, d), axis=1)

    best = None  # (score, r, d, X)
    for _ in range(iters):
        i, j, k = rng.choice(sub, 3, replace=False)
        d = np.cross(normals[i], normals[j])
        nd = float(np.linalg.norm(d))
        if nd < 0.2:  # 法向近平行 → 平面/噪声
            continue
        d /= nd
        # 线性解 [X(3), r]: n·X + r = n·p(三点等半径);d·X = d·p_k(固定轴向位置)
        A = np.zeros((4, 4))
        A[:3, :3] = (normals[i], normals[j], normals[k])
        A[:3, 3] = 1.0
        A[3, :3] = d
        b = np.array([normals[i] @ pts[i], normals[j] @ pts[j],
                      normals[k] @ pts[k], d @ pts[k]])
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(sol)) or sol[3] <= 1e-6:
            continue
        dist_h = _dist_axis(pts_in, d, sol[:3])
        r0 = _radius_peak(dist_h)
        if r0 is None or r0 <= 1e-6 or 2.0 * r0 > extent:
            continue  # 半径超过点云最大弦一半=几何不可能(近并行法向解出的准平面病态解)
        tol = max(tol_frac * r0, 1e-3)
        score = int((np.abs(dist_h - r0) < tol).sum())
        if best is None or score > best[0]:
            best = (score, r0, d.copy(), sol[:3].copy())
    if best is None:
        return None

    def _full_state(d_, X_, r_):
        """全量点上的内点数与掩码(假设/精炼状态统一在全量口径下比较)。"""
        tol_ = max(tol_frac * r_, 1e-3)
        inl_ = np.abs(_dist_axis(pts, d_, X_) - r_) < tol_
        return int(inl_.sum()), inl_

    # 精炼:轴 = 内点法向协方差最小特征向量(侧面法向 ⊥ 轴);
    # 轴位置 = 弧均值位移修正:X⊥ = 质心⊥ − r·平均法向⊥(半弧表面点质心沿径向
    # 偏离轴线约 2r/π,表面法向均值正好指向该偏移方向,直接减掉)。
    # 护栏:每轮只在内点数超过历史最优时才接受新状态——精炼不得劣化初始假设。
    _, r, d, X = best
    score0, inl0 = _full_state(d, X, r)
    best_state = (score0, d, X, r, inl0)
    for _ in range(3):
        inl_ = best_state[4]
        sel = inl_ & ok
        nv = normals[sel]
        if len(nv) < 50:
            break
        w, V = np.linalg.eigh(np.cov(nv.T))
        d_new = V[:, int(np.argmin(w))]
        # 联合最小二乘重估 (X⊥, r): n̂⊥·X⊥ + r = n̂⊥·p ——法向给的轴向可靠,
        # 与轴位置/半径联合求解,病态大半径假设(轴对/X 偏/r 虚大)可一步逃回真解。
        nvh = nv / np.linalg.norm(nv, axis=1, keepdims=True)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(d_new[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(d_new, tmp)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d_new, e1)
        A = np.column_stack((nvh @ e1, nvh @ e2, np.ones(len(nvh))))
        b = np.einsum("ij,ij->i", nvh, pts[sel])
        try:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        X_new = sol[0] * e1 + sol[1] * e2
        r_new = max(float(sol[2]), 1e-6)
        s_new, inl_new = _full_state(d_new, X_new, r_new)
        if debug:
            print(f"    精炼: r={r_new:.4f} d={np.round(d_new, 3)} 全量内点={s_new} (best={best_state[0]})")
        if s_new >= best_state[0]:  # 平局也接受:收敛中的等分状态往往几何更优
            best_state = (s_new, d_new, X_new, r_new, inl_new)
        else:
            break
    score_best, d, X, r, inl = best_state

    # 瓶身截取:氧气瓶上半是头锥(法向不⊥轴、半径递减)、瓶底缘曲率大,
    # 内点沿轴向两端各裁 body_trim,只用中段圆柱重拟合(轴对全瓶一致)。
    if body_trim > 0 and int(inl.sum()) >= 200:
        t_all = (pts[inl] - X) @ d
        lo, hi = np.percentile(t_all, [100 * body_trim, 100 * (1 - body_trim)])
        body = inl & (((pts - X) @ d >= lo) & ((pts - X) @ d <= hi))
        nv = normals[body & ok]
        if len(nv) >= 50:
            w2, V2 = np.linalg.eigh(np.cov(nv.T))
            d2 = V2[:, int(np.argmin(w2))]
            nvh = nv / np.linalg.norm(nv, axis=1, keepdims=True)
            tmp2 = np.array([1.0, 0.0, 0.0]) if abs(d2[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(d2, tmp2)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(d2, e1)
            A = np.column_stack((nvh @ e1, nvh @ e2, np.ones(len(nvh))))
            b = np.einsum("ij,ij->i", nvh, pts[body & ok])
            try:
                sol2 = np.linalg.lstsq(A, b, rcond=None)[0]
                X2 = sol2[0] * e1 + sol2[1] * e2
                r2 = max(float(sol2[2]), 1e-6)
                s2, inl2 = _full_state(d2, X2, r2)
                if s2 >= 50:
                    d, X, r, inl = d2, X2, r2, inl2
            except np.linalg.LinAlgError:
                pass

    ratio = float(inl.sum()) / n_all
    if debug:
        ax_ = (pts[inl] - X) @ d
        print(f"    终态: r={r:.4f} ratio={ratio:.2%} span={float(np.percentile(ax_, 99) - np.percentile(ax_, 1)):.3f} extent={extent:.3f}")
    if ratio < min_inlier or r <= 1e-6:
        return None
    # 法向-径向一致性:真圆柱内点法向必沿径向(指离轴线);平面伪圆柱≈0。
    rel = pts[inl] - X
    t = rel @ d
    radial = rel - np.outer(t, d)
    ln = np.linalg.norm(radial, axis=1)
    good = ln > 1e-9
    if good.sum() < 50:
        return None
    cos_r = np.abs((normals[inl][good] * radial[good]).sum(axis=1) / ln[good])
    consistency = float(np.median(cos_r))
    if consistency < 0.8:  # 真瓶(含法向噪声)≥0.95;同心病态大半径≈0.7
        return None
    # 方位覆盖:内点绕轴方位跨度 ≥90°(真实可见圆柱半视角≈180°);
    # 平面切向伪圆柱的内点集中在切点附近(≈74°)——切点处径向≡法向,一致性门拦不住
    tmp3 = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1a = np.cross(d, tmp3)
    e1a /= np.linalg.norm(e1a)
    e2a = np.cross(d, e1a)
    az = np.sort(np.arctan2(radial[good] @ e2a, radial[good] @ e1a))
    gaps = np.diff(np.concatenate([az, [az[0] + 2 * np.pi]]))
    coverage = float(np.degrees(2 * np.pi - gaps.max()))
    if coverage < 90.0:
        return None
    ax = (pts[inl] - X) @ d
    span = float(np.percentile(ax, 99) - np.percentile(ax, 1))
    if span < 1.1 * r or r > 2.0 * extent:
        # 瓶身跨度门:杀斜看薄盘/退化团块;真实矮胖瓶 L≈2r → 瓶身段 span/r≈1.2+ 通过
        return None
    return {"axis": d / max(float(np.linalg.norm(d)), 1e-12), "point": X, "radius": r,
            "inlier_ratio": ratio, "inlier": inl, "span": span, "extent": extent,
            "normal_consistency": consistency, "azimuth_coverage": coverage}


def decide_axis(pts, nrm, gravity, rng, min_inlier=0.35,
                cap_view_cos=0.7, cap_view_frac=0.6,
                pca_conf_elong=3.0, axis_disagree_max=25.0, span_ratio_min=1.3):
    """单簇轴向决策(唯一规则源,axis_from_map 与缓存评测共用):

    1) RANSAC 圆柱拟合(瓶身中段);
    2) span/r 门:瓶身段轴向跨度/拟合半径 <span_ratio_min → 弃用(真瓶 L/r≥2,
       瓶身段 span≈0.6-1.0L ⇒ span/r≥1.2 硬下限;伪圆柱实测中位 1.33、真躺倒 3.06);
    3) 轴一致性:PCA 高置信(elong≥pca_conf_elong)时圆柱轴与 PCA 轴夹角须
       ≤axis_disagree_max,否则弃用圆柱解(防大半径伪圆柱,148 FP 实证);
    4) 拟合失败才判顶视角 cap_view(躺倒瓶俯拍法向也大量对齐重力,前置会误杀——
       12 TP 实证;真端面盘拟合天然失败,后置判据两全);
    5) 否则退 PCA。
    返回 (axis, mode, info);mode ∈ {"cyl","pca","cap_view"}。
    """
    axis_pca, elong = pca_axis(pts)
    g_unit = None
    if gravity is not None:
        g_unit = np.asarray(gravity, np.float64)
        g_unit = g_unit / max(float(np.linalg.norm(g_unit)), 1e-12)

    fit = fit_cylinder(pts, nrm, rng=rng, min_inlier=min_inlier)
    if fit is not None:
        ratio = fit["span"] / max(fit["radius"], 1e-6)
        if ratio < span_ratio_min:
            return axis_pca, "pca", {"elong": round(elong, 2),
                                     "cyl_rejected": f"span_ratio_{ratio:.2f}",
                                     "cyl_radius": round(fit["radius"], 4),
                                     "cyl_span": round(fit["span"], 3)}
        if g_unit is not None and elong >= pca_conf_elong:
            dev = float(np.degrees(np.arccos(min(abs(float(fit["axis"] @ axis_pca)), 1.0))))
            if dev > axis_disagree_max:
                return axis_pca, "pca", {"elong": round(elong, 2),
                                         "cyl_rejected": f"axis_disagree_{dev:.0f}deg",
                                         "cyl_radius": round(fit["radius"], 4),
                                         "cyl_span": round(fit["span"], 3)}
        fit["elong"] = round(elong, 2)
        return fit["axis"], "cyl", fit

    if g_unit is not None:
        nlen = np.linalg.norm(nrm, axis=1)
        ok_n = nlen > 1e-6
        if ok_n.sum() >= 30:
            gn = np.abs(nrm[ok_n] @ g_unit)
            if float((gn > cap_view_cos).mean()) >= cap_view_frac:
                return None, "cap_view", {"cap_frac": float((gn > cap_view_cos).mean()),
                                          "elong": round(elong, 2)}
    return axis_pca, "pca", {"elong": round(elong, 2)}


def axis_from_map(points_map, valid, mask, gravity=None, step=2, normal_cache=None,
                  rng=None):
    """聚类点集 → 轴向:取点+法向后走 decide_axis(规则见其 docstring)。

    返回 (axis, mode, info);normal_cache: dict,同一张图的法向跨聚类复用(键=step)。
    """
    m = np.asarray(mask, bool) & np.asarray(valid, bool)
    if m.sum() < 50:
        return None, None, {"reason": "点太少"}
    pts = points_map[m].astype(np.float64)
    if normal_cache is None:
        normal_cache = {}
    if step not in normal_cache:
        normal_cache[step] = point_map_normals(points_map, valid, step)
    nrm_map, _ok_map = normal_cache[step]
    return decide_axis(pts, nrm_map[m], gravity, rng or np.random.default_rng(0))


def axis_from_map(points_map, valid, mask, gravity=None, step=2, normal_cache=None,
                  rng=None):
    """聚类点集 → 轴向:取点+法向后走 decide_axis(规则见其 docstring)。

    返回 (axis, mode, info);normal_cache: dict,同一张图的法向跨聚类复用(键=step)。
    """
    m = np.asarray(mask, bool) & np.asarray(valid, bool)
    if m.sum() < 50:
        return None, None, {"reason": "点太少"}
    pts = points_map[m].astype(np.float64)
    if normal_cache is None:
        normal_cache = {}
    if step not in normal_cache:
        normal_cache[step] = point_map_normals(points_map, valid, step)
    nrm_map, _ok_map = normal_cache[step]
    return decide_axis(pts, nrm_map[m], gravity, rng or np.random.default_rng(0))
