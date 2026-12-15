# _cache_paramnet_gravity.py 逐图跑 ParamNet 重力,存成 _eval_cylinders_cached.py
# --gravity-source paramnet / --subset plane_covered 需要的行文件。
#   每行: {stem, gravity_paramnet, gravity_cached, angle_gf_pn, plane_available}
#   plane_available 判据 = 缓存重力与 ParamNet 向量不相同(逐位相同即兜底图)。
#   不能用缓存 npz 的 ground_fit_ok——calibrate 兜底时不复位,标记粘滞(实测
#   cache_cylinders_val_gt 显示 99.7% 成功,真实兜底 63.9%)。
# 输出: eval_work/paramnet_gravity_{tag}.json (eval_work 已 gitignore)
# 运行(项目根, camera env, GPU ~2min/数据集):
#   D:/anaconda/envs/camera/python.exe _cache_paramnet_gravity.py --tag cyl
#   D:/anaconda/envs/camera/python.exe _cache_paramnet_gravity.py --tag exp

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


def imread_unicode(path):
    """Windows 长路径/中文名安全读图。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", choices=("cyl", "exp"), required=True)
    ap.add_argument("--cache", default=None, help="覆盖默认缓存目录")
    ap.add_argument("--images", default=None, help="覆盖默认图片目录")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cache = args.cache or CACHE_DIRS[args.tag]
    img_dir = args.images or IMG_DIRS[args.tag]
    out_path = args.out or os.path.join(OUT_DIR, f"paramnet_gravity_{args.tag}.json")

    from verify3d.gravity import paramnet_gravity_3d  # 延迟导入:加载 PerspectiveFields 权重

    ext_by_stem = {}
    for name in os.listdir(img_dir):
        s, e = os.path.splitext(name)
        if e.lower() in EXTS:
            ext_by_stem[s] = os.path.join(img_dir, name)

    files = sorted(glob.glob(os.path.join(cache, "*.npz")))
    if args.limit:
        files = files[: args.limit]
    print(f"缓存 {len(files)} 张, 图片目录命中 {len(ext_by_stem)} 张")

    rows, n_miss = [], 0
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
            g_cached = np.asarray(z["gravity3d"], np.float64).reshape(-1)
        g_pn = np.asarray(paramnet_gravity_3d(img), np.float64).reshape(-1)
        ang = float(np.degrees(np.arccos(np.clip(
            g_cached @ g_pn / (np.linalg.norm(g_cached) * np.linalg.norm(g_pn)), -1, 1))))
        rows.append({
            "stem": stem,
            "gravity_paramnet": g_pn.tolist(),
            "gravity_cached": g_cached.tolist(),
            "angle_gf_pn": round(ang, 3),
            # 逐位相同 = 该图缓存重力本来就是 ParamNet 算的(兜底图)
            "plane_available": bool(not np.array_equal(g_cached, g_pn)),
        })
        if (fi + 1) % 100 == 0 or fi == len(files) - 1:
            el = time.time() - t0
            eta = el / (fi + 1) * (len(files) - fi - 1)
            print(f"[{fi + 1}/{len(files)}] 已用 {el:.0f}s 预计剩余 {eta / 60:.1f}min")

    n_plane = sum(r["plane_available"] for r in rows)
    json.dump(rows, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n完成 {len(rows)} 张 (缺图 {n_miss}): 平面拟合可用 {n_plane} "
          f"({n_plane / max(len(rows), 1):.1%}), ParamNet兜底 {len(rows) - n_plane}")
    print(f"输出 → {out_path}  耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
