# _rebuild_cache_gt.py 从检测框口径缓存重建 GT 框口径缓存。
# 复用旧 npz 的图像级数据(MoGe 点云/valid/重力/2D场/内参——与框提示无关),
# 只用 GT 框重新提示 SAM3 生成 mask(论文同款 GT 裁图协议)。
# 运行(项目根, camera env, 需 GPU):
#   D:/anaconda/envs/camera/python.exe _rebuild_cache_gt.py --limit 5          # 冒烟
#   D:/anaconda/envs/camera/python.exe _rebuild_cache_gt.py                    # 全量,约1-1.5h
# 产出: cache_cylinders_val_gt/  (键结构与 _cache_cylinders_clouds.py 完全一致,评测脚本直接可用)

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np

SRC_CACHE = r"F:\project\camera_yolo_v1.3\cache_cylinders_val"
IMG_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\images"
LBL_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\labels"
OUT_DIR = r"F:\project\camera_yolo_v1.3\cache_cylinders_val_gt"


def list_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return sorted(p for p in glob.glob(os.path.join(root, "*")) if p.lower().endswith(exts))


def load_gt_boxes(lbl_dir, stem, w, h):
    """YOLO 归一化 HBB (cls cx cy w h) → [(cls, xyxy 像素)]。"""
    out = []
    lbl = os.path.join(lbl_dir, stem + ".txt")
    if os.path.exists(lbl):
        with open(lbl, encoding="utf-8") as fh:
            for line in fh:
                p = line.split()
                if len(p) != 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:])
                out.append((int(p[0]), (int((cx - bw / 2) * w), int((cy - bh / 2) * h),
                                        int((cx + bw / 2) * w), int((cy + bh / 2) * h))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=SRC_CACHE)
    ap.add_argument("--images", default=IMG_DIR)
    ap.add_argument("--labels", default=LBL_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    src_files = sorted(glob.glob(os.path.join(args.src, "*.npz")))
    if args.limit:
        src_files = src_files[: args.limit]
    print(f"源缓存 {len(src_files)} 个 npz → {args.out}")

    # 直接从子模块导入,绕过 verify3d/__init__ 的 gravity 链——云端轻量环境无需 MoGe/perspective2d
    from verify3d.sam3_seg import Sam3Segmenter

    seg = None
    t0 = time.time()
    done = skipped = failed = 0
    manifest = []

    for fi, src_path in enumerate(src_files):
        d = np.load(src_path, allow_pickle=False)
        stem = str(d["stem"])
        out_path = os.path.join(args.out, stem + ".npz")
        if os.path.exists(out_path):
            skipped += 1
            continue

        img_path = os.path.join(args.images, stem + ".jpg")
        if not os.path.exists(img_path):  # 后缀探测
            cands = [p for p in list_images(args.images)
                     if os.path.splitext(os.path.basename(p))[0] == stem]
            img_path = cands[0] if cands else None
        frame = cv2.imread(img_path) if img_path else None
        if frame is None:
            print(f"[失败] 读不到原图: {stem}")
            failed += 1
            continue

        H, W = frame.shape[:2]
        gts = load_gt_boxes(args.labels, stem, W, H)
        boxes = [b for _, b in gts]

        if seg is None:
            print("加载 SAM3 ...")
            seg = Sam3Segmenter()
        try:
            masks = seg.masks_for_boxes(frame, boxes) if boxes else []
        except Exception:
            masks = [None] * len(boxes)

        # 图像级数据原样复制,框/mask 换 GT 口径
        payload = {
            "points": d["points"], "valid": d["valid"],
            "gravity3d": d["gravity3d"], "ground_fit_ok": d["ground_fit_ok"],
            "focal": d["focal"], "cx_cy": d["cx_cy"], "image_shape": d["image_shape"],
            "n_boxes": np.array(len(boxes)), "stem": np.array(stem),
        }
        if "plane_center" in d.files:
            payload["plane_center"] = d["plane_center"]
        if "field" in d.files:
            payload["field"] = d["field"]
        for k, (cls_id, box) in enumerate(gts):
            payload[f"box_{k}"] = np.array(box, dtype=np.float64)
            payload[f"conf_{k}"] = np.float64(1.0)
            payload[f"cls_{k}"] = np.array(cls_id)
            mk = masks[k] if k < len(masks) else None
            if mk is not None and mk.any():
                payload[f"mask_{k}"] = mk

        try:
            np.savez_compressed(out_path, **payload)
            done += 1
            manifest.append({"stem": stem, "n_boxes": len(boxes)})
        except Exception as e:
            failed += 1
            print(f"[失败] {stem}: {e}")

        if done % 50 == 0 or fi == len(src_files) - 1:
            el = time.time() - t0
            eta = el / max(done, 1) * max(len(src_files) - done - skipped, 0)
            print(f"[{fi + 1}/{len(src_files)}] 完成 {done} 跳过 {skipped} 失败 {failed} "
                  f"| 已用 {el / 60:.1f}min 预计剩余 {eta / 60:.1f}min")

    with open(os.path.join(args.out, "manifest.jsonl"), "a", encoding="utf-8") as fh:
        for line in manifest:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"\n完成: 新建 {done} 跳过 {skipped} 失败 {failed} → {args.out}")


if __name__ == "__main__":
    main()
