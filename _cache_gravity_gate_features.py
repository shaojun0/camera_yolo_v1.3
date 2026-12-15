# _cache_gravity_gate_features.py 双路重力门控的逐图特征缓存。
# 路一(场景平面): 在缓存点云上重跑生产 fit_ground_gravity(bare 实例,不加载模型),
#   可用性与重力均以本次拟合为准——不用缓存 ground_fit_ok(粘滞)也不用缓存 gravity3d
#   (兜底图那其实是 ParamNet 的输出)。附 15 维几何质量描述子(对错平面 AUC~0.78)。
# 路二(透视场): PerspectiveFields 推理一次,取标量姿态角构造 3D 重力,另算 3 个
#   场一致性描述子: c1 消失点汇聚残差 / c2 场方向与全局重力投影的偏差 / c3 场幅值。
# 输出: eval_work/gate_features_{tag}.json, 每行:
#   {stem, g_a, g_b, plane_available, angle_a_b, feats_a{...}, feats_b{...}}
# 运行(项目根, camera env, GPU ~0.2s/图: cyl ~5min exp ~3min):
#   D:/anaconda/envs/camera/python.exe _cache_gravity_gate_features.py --tag cyl
#   D:/anaconda/envs/camera/python.exe _cache_gravity_gate_features.py --tag exp

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np

CACHE_DIRS = {
    "cyl": r"F:\project\camera_yolo_v1.3\cache_cylinders_val_gt",
    "exp": r"F:\project\camera_yolo_v1.3\cache_experiment_gt",
}
IMG_DIRS = {
    "cyl": r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\images",
    "exp": r"D:\PycharmProjects\yolo_26\ultralytics\datasets\experiment\val\images",
}
OUT_DIR = r"F:\project\camera_yolo_v1.3\eval_work"
EXTS = (".png", ".jpg", ".jpeg", ".webp")
BOTTOM_FRAC = 0.45  # 与生产 fit_ground_gravity 同区域


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def norm3(v):
    v = np.asarray(v, np.float64).reshape(-1)
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(float(norm3(a) @ norm3(b))), -1, 1))))


def route_a_descriptors(points, valid):
    """生产平面拟合 + 几何质量描述子。返回 (gravity|None, feats dict)。"""
    from verify3d.gravity import MoGeGravity

    est = object.__new__(MoGeGravity)  # 只借 fit_ground_gravity 方法本体
    h, w = valid.shape
    ys, xs = np.nonzero(valid)
    keep = ys > int(h * (1.0 - BOTTOM_FRAC))
    ys, xs = ys[keep], xs[keep]
    n_bottom = int(len(ys))
    base = {"n_bottom": n_bottom, "bottom_frac": n_bottom / max(int(valid.sum()), 1)}
    try:
        g = est.fit_ground_gravity(points.astype(np.float32), valid, bottom_frac=BOTTOM_FRAC)
    except RuntimeError:
        return None, base
    pc = np.asarray(est.plane_center, np.float64)
    Q = points[ys, xs].astype(np.float64)
    tol = 0.02 * float(np.median(Q[:, 2])) + 1e-4
    d = np.abs((Q - pc) @ g)
    inl = d < tol
    if inl.sum() < 200:
        return g, {**base, "inlier_ratio": float(inl.mean())}
    Zi, yi, xi = Q[inl, 2], ys[inl].astype(float), xs[inl].astype(float)
    idx = np.random.default_rng(0).choice(len(Zi), size=min(len(Zi), 20000), replace=False)
    corr = 0.0
    if Zi[idx].std() > 1e-9 and yi[idx].std() > 1e-9:
        corr = float(np.corrcoef(yi[idx], Zi[idx])[0, 1])
    zm = float(np.median(Q[:, 2]))
    feats = {
        "n_bottom": n_bottom,
        "bottom_frac": base["bottom_frac"],
        "inlier_ratio": float(inl.mean()),
        "depth_range": float((np.percentile(Zi, 90) - np.percentile(Zi, 10)) / zm),
        "depth_min_ratio": float(Zi.min() / zm),
        "depth_max_ratio": float(Zi.max() / zm),
        "bbox_area": float((xi.max() - xi.min() + 1) * (yi.max() - yi.min() + 1) / (h * w)),
        "row_spread": float((np.percentile(yi, 90) - np.percentile(yi, 10)) / h),
        "col_spread": float((np.percentile(xi, 90) - np.percentile(xi, 10)) / w),
        "row_mean": float(yi.mean() / h),
        "top_half": float((yi < h / 2).mean()),
        "row_depth_corr": corr,
        "resid": float(d[inl].std() / zm),
        "plane_depth": float(np.linalg.norm(pc) / zm),
        "pitch": float(np.degrees(np.arccos(np.clip(-g[1], -1, 1)))),
        "roll": float(abs(np.degrees(np.arctan2(g[0], -g[1])))),
    }
    return g, feats


def route_b_run(model, img_bgr, points, valid, focal, cx, cy):
    """透视场推理 → (3D 重力 g_b, 场一致性描述子)。"""
    pred = model.inference(img_bgr=img_bgr)
    p = np.radians(float(pred["pred_pitch"]))
    r = -np.radians(float(pred["pred_roll"]))  # 符号约定同 verify3d.gravity.paramnet_gravity_3d(实测标定)
    g = np.array([0.0, -np.cos(p), np.sin(p)])
    cr, sr = np.cos(r), np.sin(r)
    g = np.array([g[0] * cr - g[1] * sr, g[0] * sr + g[1] * cr, g[2]])
    g = norm3(g)

    field = pred["pred_gravity"].float().cpu().numpy()  # (2,320,320) 图像坐标 y 向下
    fh, fw = field.shape[1:]
    uu, vv = field[0], field[1]
    mag = np.hypot(uu, vv)
    good = mag > 0.3
    c1 = c2 = None
    if good.sum() >= 50:
        sel = np.argwhere(good)
        step = max(1, len(sel) // 200)
        sel = sel[::step]
        # 归一化像素坐标与单位方向
        Puv = sel[:, ::-1].astype(np.float64) / np.array([fw, fh])  # (x, y) in [0,1]
        Duv = np.stack([uu[sel[:, 0], sel[:, 1]], vv[sel[:, 0], sel[:, 1]]], axis=1)
        Duv /= np.linalg.norm(Duv, axis=1, keepdims=True)
        # c1: 各像素"上"方向所在直线应汇聚于同一竖直消失点; 最小二乘求点, 残差即不一致度
        N = np.stack([-Duv[:, 1], Duv[:, 0]], axis=1)  # 直线法向
        b = (N * Puv).sum(axis=1)
        v, *_ = np.linalg.lstsq(N, b, rcond=None)
        c1 = float(np.mean(np.abs((N @ v - b))))  # 平均点线距(归一化坐标)
        # c2: 场方向与全局重力投影的偏差(仅在缓存点云有效像素上,投影用生产同式)
        if points is not None and focal:
            dev = []
            for y, x in sel:
                if not valid[y, x]:
                    continue
                Pw = points[y, x].astype(np.float64)
                Qw = Pw + g

                def proj(V):
                    zz = max(V[2], 1e-6)
                    return np.array([focal * V[0] / zz + cx, focal * V[1] / zz + cy])

                dv = proj(Qw) - proj(Pw)
                nn = np.linalg.norm(dv)
                if nn < 1e-9:
                    continue
                dv /= nn
                fu = np.array([uu[y, x], vv[y, x]])
                fu /= max(np.linalg.norm(fu), 1e-9)
                dev.append(np.degrees(np.arccos(np.clip(abs(float(dv @ fu)), -1, 1))))
            if dev:
                c2 = float(np.median(dev))
    c3 = float(np.mean(mag))  # 场幅值全局均值(320×320 场自身范围)
    feats = {"vanish_resid": c1, "field_global_dev": c2, "field_mag": c3,
             "pred_pitch": p, "pred_roll": float(pred["pred_roll"]),
             "pred_vfov": float(pred["pred_vfov"])}
    return g, feats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", choices=("cyl", "exp"), required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--images", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cache = args.cache or CACHE_DIRS[args.tag]
    img_dir = args.images or IMG_DIRS[args.tag]
    out_path = args.out or os.path.join(OUT_DIR, f"gate_features_{args.tag}.json")

    ext_by_stem = {}
    for name in os.listdir(img_dir):
        s, e = os.path.splitext(name)
        if e.lower() in EXTS:
            ext_by_stem[s] = os.path.join(img_dir, name)
    files = sorted(glob.glob(os.path.join(cache, "*.npz")))
    if args.limit:
        files = files[: args.limit]
    print(f"缓存 {len(files)} 张, 图片命中 {len(ext_by_stem)}")

    from verify3d.gravity import PerspectiveFields, DEFAULT_VERSION, resolve_device
    model = PerspectiveFields(version=DEFAULT_VERSION).eval().to(resolve_device())

    rows, n_miss, n_a_ok = [], 0, 0
    t0 = time.time()
    for fi, fpath in enumerate(files):
        stem = os.path.basename(fpath)[:-4]
        img_path = ext_by_stem.get(stem)
        if img_path is None:
            n_miss += 1
            continue
        img = imread_unicode(img_path)
        if img is None:
            n_miss += 1
            print(f"[缺图] {stem}")
            continue
        with np.load(fpath) as z:
            points = z["points"].astype(np.float32)
            valid = z["valid"]
            focal = float(z["focal"]) if "focal" in z.files else None
            cx, cy = (float(z["cx_cy"][0]), float(z["cx_cy"][1])) if "cx_cy" in z.files else (None, None)
        g_a, feats_a = route_a_descriptors(points, valid)
        g_b, feats_b = route_b_run(model, img, points, valid, focal, cx, cy)
        if g_a is not None:
            n_a_ok += 1
        rows.append({
            "stem": stem,
            "g_a": g_a.tolist() if g_a is not None else None,
            "g_b": g_b.tolist(),
            "plane_available": g_a is not None,
            "angle_a_b": round(angle_deg(g_a, g_b), 3) if g_a is not None else None,
            "feats_a": feats_a,
            "feats_b": feats_b,
        })
        if (fi + 1) % 100 == 0 or fi == len(files) - 1:
            el = time.time() - t0
            eta = el / (fi + 1) * (len(files) - fi - 1)
            print(f"[{fi + 1}/{len(files)}] 已用 {el:.0f}s 预计剩余 {eta / 60:.1f}min "
                  f"(路一可用 {n_a_ok}/{len(rows)})")

    json.dump(rows, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n完成 {len(rows)} 张 (缺图 {n_miss}): 路一可用 {n_a_ok} ({n_a_ok / max(len(rows), 1):.1%})")
    print(f"输出 → {out_path}  耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
