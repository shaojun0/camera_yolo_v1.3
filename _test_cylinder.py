# _test_cylinder.py RANSAC 圆柱拟合单测(合成点云,纯 numpy,无 torch)。
# 运行: D:/anaconda/envs/camera/python.exe _test_cylinder.py

import sys

import numpy as np

sys.path.insert(0, ".")
from verify3d.cylinder import axis_from_map, fit_cylinder, pca_axis, point_map_normals


def _basis(axis):
    a = np.asarray(axis, np.float64)
    a /= np.linalg.norm(a)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, tmp)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return a, u, v


def make_cylinder(axis, center, r, L, rng, n_side=6000, n_cap=2500,
                  noise=0.002, n_noise_deg=10.0, camera_facing=True):
    """圆柱点云(侧面+双端面)+外法向;camera_facing 时只留朝向相机(原点)的可见半边。"""
    a, u, v = _basis(axis)
    t = rng.uniform(-L / 2, L / 2, n_side)
    phi = rng.uniform(0, 2 * np.pi, n_side)
    radial = np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v
    pts_s = center + np.outer(t, a) + r * radial
    nrm_s = radial + rng.normal(0, np.radians(n_noise_deg), (n_side, 3))

    pts_c, nrm_c = [], []
    for sign in (-1.0, 1.0):
        rr = r * np.sqrt(rng.uniform(0, 1, n_cap))
        phi2 = rng.uniform(0, 2 * np.pi, n_cap)
        rad2 = np.cos(phi2)[:, None] * u + np.sin(phi2)[:, None] * v
        pts_c.append(center + sign * (L / 2) * a + rr[:, None] * rad2)
        nrm_c.append(np.tile(sign * a, (n_cap, 1)))
    pts = np.vstack([pts_s] + pts_c) + rng.normal(0, noise, (n_side + 2 * n_cap, 3))
    nrm = np.vstack([nrm_s] + nrm_c)
    if camera_facing:
        keep = (nrm * pts).sum(axis=1) < -0.05  # n·p<0: 朝向相机
        pts, nrm = pts[keep], nrm[keep]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return pts, nrm


def ang(a, b):
    return float(np.degrees(np.arccos(min(abs(float(np.dot(a, b))), 1.0))))


def check(name, cond, detail=""):
    print(f"  [{'过' if cond else '挂'}] {name} {detail}")
    return cond


def main():
    rng = np.random.default_rng(42)
    up = np.array([0.0, -1.0, 0.0])  # 相机系重力向上
    ok = True

    # 1 矮胖站立瓶:r=0.15 L=0.30 (长径比 L/(2r)=1.0,用户定义的"矮胖")
    axis_t = up.copy()
    pts, nrm = make_cylinder(axis_t, np.array([0.0, 0.0, 3.0]), 0.15, 0.30, rng)
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    err_c = ang(fit["axis"], axis_t) if fit else 999
    err_p = ang(pca_axis(pts)[0], axis_t)
    ok &= check("矮胖站立:圆柱轴误差<5°", err_c < 5,
                f"err={err_c:.1f}° inl={fit['inlier_ratio']:.0%} cons={fit['normal_consistency']:.2f}" if fit else "None")
    ok &= check("矮胖站立:PCA轴病理存在(>15°)", err_p > 15, f"pca_err={err_p:.1f}°")

    # 2 矮胖躺倒瓶
    axis_t = np.array([1.0, 0.0, 0.0])
    pts, nrm = make_cylinder(axis_t, np.array([0.0, -0.2, 2.5]), 0.15, 0.30, rng)
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    err_c = ang(fit["axis"], axis_t) if fit else 999
    ok &= check("矮胖躺倒:圆柱轴误差<5°", err_c < 5, f"err={err_c:.1f}°" if fit else "None")

    # 3 细长站立瓶(PCA 本来就对,圆柱应同样好)
    axis_t = up.copy()
    pts, nrm = make_cylinder(axis_t, np.array([0.1, 0.0, 2.8]), 0.05, 1.2, rng)
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    err_c = ang(fit["axis"], axis_t) if fit else 999
    ok &= check("细长站立:圆柱轴误差<3°", err_c < 3, f"err={err_c:.1f}°" if fit else "None")

    # 4 fp16 式量化(1mm 网格)后的矮胖瓶
    pts, nrm = make_cylinder(up, np.array([0.0, 0.0, 3.0]), 0.12, 0.24, rng)
    pts = np.round(pts / 0.001) * 0.001
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    err_c = ang(fit["axis"], axis_t) if fit else 999
    ok &= check("量化1mm矮胖站立:误差<5°", err_c < 5, f"err={err_c:.1f}°" if fit else "None")

    # 5 平面 → 拒绝(法向-径向一致性≈0)
    n = 3000
    xy = rng.uniform(-0.5, 0.5, (n, 2))
    pts = np.column_stack([xy, np.full(n, 3.0)]) + rng.normal(0, 0.002, (n, 3))
    nrm = np.tile(np.array([0.0, 0.0, -1.0]), (n, 1)) + rng.normal(0, 0.05, (n, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    ok &= check("平面:拒绝(None)", fit is None, str("fit" if fit else "None"))

    # 6 球 → 已知限制(局部圆柱带可通过门禁),只打印不断言
    phi = rng.uniform(0, np.pi, 6000)
    th = rng.uniform(0, 2 * np.pi, 6000)
    pts = np.array([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)]).T * 0.2 + np.array([0, 0, 3])
    nrm = pts - np.array([0, 0, 3])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    pts += rng.normal(0, 0.002, pts.shape)
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    print(f"  [限制] 球(局部圆柱带): {'拟合成功(已知限制,真实输入不存在此形态)' if fit else '拒绝'}")

    # 7 点太少 → None
    pts, nrm = make_cylinder(up, np.array([0, 0, 3]), 0.15, 0.30, rng, n_side=100, n_cap=30)
    fit = fit_cylinder(pts, nrm, rng=np.random.default_rng(0))
    ok &= check("小点云(<200):None", fit is None, str("fit" if fit else "None"))

    # 8 point_map_normals: 球面点图法向应指向外侧(与真法向夹角小)
    R, N = 100, 100
    yy, xx = np.mgrid[:N, :N]
    z = np.sqrt(np.clip(R * R - (yy - 50.0) ** 2 - (xx - 50.0) ** 2, 0, None))
    P = np.stack([xx - 50.0, yy - 50.0, z + 10.0], axis=2).astype(np.float32)
    V = z > 4
    Nm, okm = point_map_normals(P, V, step=2)
    truth = P - np.array([0.0, 0.0, 10.0])
    truth /= np.linalg.norm(truth, axis=2, keepdims=True)
    sel = okm & (np.linalg.norm(truth, axis=2) > 0.99)
    dev = np.degrees(np.arccos(np.abs((Nm[sel] * truth[sel]).sum(-1)).clip(0, 1)))
    ok &= check("点图法向:球面中位偏差<10°", float(np.median(dev)) < 10,
                f"med={np.median(dev):.1f}° p90={np.percentile(dev, 90):.1f}°")

    # 9 顶视角(只拍到端面圆)→ cap_view(unk)
    N2 = 70
    yy2, xx2 = np.mgrid[:N2, :N2]
    disk = ((xx2 - 35.0) ** 2 + (yy2 - 35.0) ** 2) < 20.0 ** 2
    P2 = np.stack([xx2.astype(float), np.zeros((N2, N2)), yy2.astype(float)], axis=2)  # y=0 平面盘
    V2m = disk.copy()
    mask2 = disk.copy()
    axis_out, mode, info = axis_from_map(P2, V2m, mask2, gravity=up)
    ok &= check("顶视角端面盘:cap_view(unk)", mode == "cap_view", f"mode={mode} info={info}")

    print("\n结果:", "全部通过" if ok else "存在失败")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
