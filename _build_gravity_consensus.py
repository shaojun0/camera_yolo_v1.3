# _build_gravity_consensus.py 独立重力参考: 同图内标注为"站立"的瓶身点云轴向共识。
# 参考 = 各站立瓶 PCA 轴(伸长比>=3, 深度带过滤)的主特征向量(无向);
# 要求 >=2 轴且两两夹角 <=10° 才给参考——不依赖任何重力来源, 作门控的独立测试基准。
# 输出: eval_work/consensus_{tag}.json, 每行 {stem, axis, n_standing, spread, usable}
# 运行(项目根, camera env, CPU: cyl ~3min exp ~1.5min):
#   D:/anaconda/envs/camera/python.exe _build_gravity_consensus.py --tag cyl
#   D:/anaconda/envs/camera/python.exe _build_gravity_consensus.py --tag exp

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import numpy as np

CACHE_DIRS = {
    "cyl": r"F:\project\camera_yolo_v1.3\cache_cylinders_val_gt",
    "exp": r"F:\project\camera_yolo_v1.3\cache_experiment_gt",
}
OUT_DIR = r"F:\project\camera_yolo_v1.3\eval_work"
CLS_STANDING = 1
AGREE_MAX = 10.0   # 轴间一致门(度)
ELONG_MIN = 3.0    # 2026-11-23 实测: 真瓶簇 κ>=4.1, 噪声段<=2.45, 3.0 干净分开


def axis_of(points, mask, valid, rng):
    m = mask.astype(bool) & valid
    if m.sum() < 300:
        return None
    pts = points[m].astype(np.float64)
    z = pts[:, 2]
    zmed = np.median(z)
    p = pts[np.abs(z - zmed) < 0.5 * zmed]  # 深度带过滤, 与 points_in_mask 同式
    if len(p) < 300:
        return None
    if len(p) > 20000:
        p = p[rng.choice(len(p), size=20000, replace=False)]
    p = p - p.mean(0)
    try:
        _, s, vt = np.linalg.svd(p, full_matrices=False)
    except Exception:
        return None
    if s[1] <= 1e-12 or s[0] / s[1] < ELONG_MIN:
        return None
    return vt[0].astype(np.float64)


def uangle(a, b):
    t = float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), -1, 1))))
    return min(t, 180.0 - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", choices=("cyl", "exp"), required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache = args.cache or CACHE_DIRS[args.tag]
    out_path = args.out or os.path.join(OUT_DIR, f"consensus_{args.tag}.json")
    files = sorted(glob.glob(os.path.join(cache, "*.npz")))
    print(f"缓存 {len(files)} 张")

    rng = np.random.default_rng(0)
    rows, n_usable = [], 0
    t0 = time.time()
    for fi, fpath in enumerate(files):
        stem = os.path.basename(fpath)[:-4]
        with np.load(fpath) as z:
            n = int(z["n_boxes"])
            axes = []
            if n > 0:
                P = z["points"].astype(np.float32)
                V = z["valid"]
                for k in range(n):
                    if f"cls_{k}" not in z.files or int(z[f"cls_{k}"]) != CLS_STANDING:
                        continue
                    if f"mask_{k}" not in z.files:
                        continue
                    a = axis_of(P, z[f"mask_{k}"], V, rng)
                    if a is not None:
                        axes.append(a)
        rec = {"stem": stem, "n_standing_axes": len(axes), "usable": False}
        if len(axes) >= 2:
            A = np.stack(axes)
            M = A.T @ A
            _, ev = np.linalg.eigh(M)
            c = ev[:, -1]  # 主特征向量(无向)
            pair = [uangle(A[i], A[j]) for i in range(len(A)) for j in range(i + 1, len(A))]
            spread = float(np.median(pair))
            rec.update(axis=c.tolist(), spread=round(spread, 2),
                       usable=bool(spread <= AGREE_MAX))
            if rec["usable"]:
                n_usable += 1
        rows.append(rec)
        if (fi + 1) % 200 == 0 or fi == len(files) - 1:
            print(f"[{fi + 1}/{len(files)}] {time.time() - t0:.0f}s, 可用 {n_usable}")

    json.dump(rows, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n完成: 共识参考可用 {n_usable}/{len(rows)} 张 → {out_path}  耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
