# _cache_cylinders_clouds.py 批量缓存 CylinDeRS val 的检测框 + SAM3 mask + MoGe 点云。
# 目的: 判定方案迭代时不再重跑 YOLO/SAM3/MoGe(最贵的三步),直接读缓存纯 numpy 迭代。
#
# 每图一个压缩 .npz,键说明:
#   points      (H,W,3) float16   MoGe 点云(相机系,已含度量尺度)
#   valid       (H,W)   bool       MoGe 有效掩码
#   field       (2,H,W) float16   2D 重力场(逐像素"上"方向,judge_by_mask 降级用)
#   gravity3d   (3,)    float      3D 重力单位向量(地面拟合或 ParamNet 兜底)
#   ground_fit_ok        bool       重力来源: True=地面拟合 False=ParamNet
#   plane_center (3,)   float      地面拟合质心(ground_fit_ok 时有效)
#   focal / cx_cy        float      内参(build_2d_field 反推)
#   n_boxes     int                检出框数
#   box_k / conf_k / cls_k     第 k 框的 xyxy、置信度、类名索引
#   mask_k      (H,W)   bool       第 k 框的 SAM3 mask(缺则无此键)
#
# 已存在的 .npz 自动跳过 → 中断后重跑同命令即可续跑。
#
# 运行(项目根, camera env):
# D:\anaconda\envs\camera\python.exe _cache_cylinders_clouds.py 
# --images "D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\images" 
# --yolo "F:\project\camera_yolo_v1.3\models\sensors-25-01016-v3-best.pt" 
# --cls gas_cylinder --conf 0.4 --out cache_cylinders_val --limit 20
 
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np

IMG_DIR_DEFAULT = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\images"
MODEL_DEFAULT = r"F:\project\camera_yolo_v1.3\models\sensors-25-01016-v3-best.pt"


def list_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return sorted(p for p in glob.glob(os.path.join(root, "*")) if p.lower().endswith(exts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", default=IMG_DIR_DEFAULT, help="图片目录")
    ap.add_argument("--yolo", default=MODEL_DEFAULT, help="检测模型(sensors HBB 或 自训 OBB)")
    ap.add_argument("--gt-labels", default="",
                    help="GT 标签目录(YOLO 归一化 HBB);设置后跳过检测器,用 GT 框做提示(论文同款口径)")
    ap.add_argument("--cls", default="", help="只保留该类名检出(空=不过滤;GT 模式下忽略)")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--out", default="cache_cylinders_val", help="缓存输出目录")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张(冒烟用),0=全部")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = list_images(args.images)
    if args.limit:
        paths = paths[: args.limit]
    total = len(paths)
    print(f"共 {total} 张图 → {args.out}"
          + (f" (GT框口径, 标签: {args.gt_labels})" if args.gt_labels else ""))

    from ultralytics import YOLO
    from verify3d import MoGeGravity, Sam3Segmenter

    model = None if args.gt_labels else YOLO(args.yolo)
    est = None
    seg = None
    t0 = time.time()
    done = skipped = failed = 0
    manifest = []

    for idx, img_path in enumerate(paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(args.out, stem + ".npz")
        if os.path.exists(out_path):
            skipped += 1
            continue
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[跳过] 读不到: {img_path}")
            failed += 1
            continue

        if est is None:
            print("加载 MoGe/SAM3 ...")
            est = MoGeGravity()
            seg = Sam3Segmenter()

        # 检测框:GT 口径读标签(归一化 cx cy w h → 像素 xyxy,conf=1.0);否则跑模型
        boxes, confs, clss, obbs = [], [], [], []
        if args.gt_labels:
            h, w = frame.shape[:2]
            lbl = os.path.join(args.gt_labels, stem + ".txt")
            if os.path.exists(lbl):
                with open(lbl, encoding="utf-8") as fh:
                    for line in fh:
                        p = line.split()
                        if len(p) != 5:
                            continue
                        cx, cy, bw, bh = (float(v) for v in p[1:])
                        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                        boxes.append((int(x1), int(y1), int(x2), int(y2)))
                        confs.append(1.0)
                        clss.append(int(p[0]))
                        obbs.append(None)
        else:
            result = model.predict(frame, conf=args.conf, iou=0.45, verbose=False)[0]
            if result.obb is not None:
                polys = result.obb.xyxyxyxy.cpu().numpy()
                confs_l = result.obb.conf.cpu().numpy()
                clss_l = result.obb.cls.cpu().numpy().astype(int)
                xw = result.obb.xywhr.cpu().numpy()
                for pts, cf, cl, x in zip(polys, confs_l, clss_l, xw):
                    name = result.names[int(cl)]
                    if args.cls and name != args.cls:
                        continue
                    x1, y1 = pts.min(axis=0)
                    x2, y2 = pts.max(axis=0)
                    boxes.append(tuple(map(int, (x1, y1, x2, y2))))
                    confs.append(float(cf))
                    clss.append(int(cl))
                    obbs.append(tuple(float(v) for v in x))
            else:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs_l = result.boxes.conf.cpu().numpy()
                clss_l = result.boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), cf, cl in zip(xyxy, confs_l, clss_l):
                    name = result.names[int(cl)]
                    if args.cls and name != args.cls:
                        continue
                    boxes.append(tuple(map(int, (x1, y1, x2, y2))))
                    confs.append(float(cf))
                    clss.append(int(cl))
                    obbs.append(None)

        # SAM3 逐框 mask
        try:
            masks = seg.masks_for_boxes(frame, boxes) if boxes else []
        except Exception:
            masks = [None] * len(boxes)

        # MoGe 点云 + 重力(每图独立地面拟合/ParamNet 兜底,与评测口径一致)
        est.calibrate([frame])
        pts, valid = est.points, est.valid

        payload = {
            "points": pts.astype(np.float16),
            "valid": valid,
            "gravity3d": est.gravity3d,
            "ground_fit_ok": np.array(bool(est.ground_fit_ok)),
            "focal": np.float64(est.focal if est.focal else 0.0),
            "cx_cy": np.array([est.cx if est.cx else 0.0, est.cy if est.cy else 0.0]),
            "image_shape": np.array(frame.shape),
            "n_boxes": np.array(len(boxes)),
            "stem": np.array(stem),
        }
        if getattr(est, "plane_center", None) is not None and est.ground_fit_ok:
            payload["plane_center"] = est.plane_center
        if getattr(est, "field", None) is not None:
            payload["field"] = est.field.astype(np.float16)
        for k in range(len(boxes)):
            payload[f"box_{k}"] = np.array(boxes[k], dtype=np.float64)
            payload[f"conf_{k}"] = np.float64(confs[k])
            payload[f"cls_{k}"] = np.array(clss[k])
            if obbs[k] is not None:
                payload[f"obb_{k}"] = np.array(obbs[k], dtype=np.float64)
            mk = masks[k] if k < len(masks) else None
            if mk is not None and mk.any():
                payload[f"mask_{k}"] = mk

        try:
            np.savez_compressed(out_path, **payload)
            done += 1
            manifest.append({"stem": stem, "n_boxes": len(boxes),
                             "ground_fit_ok": bool(est.ground_fit_ok),
                             "source": os.path.basename(img_path)})
        except Exception as e:
            failed += 1
            print(f"[失败] {stem}: {e}")

        if done % 20 == 0 or idx == total - 1:
            el = time.time() - t0
            eta = el / max(done, 1) * max(total - done - skipped, 0)
            print(f"[{idx + 1}/{total}] 完成 {done} 跳过 {skipped} 失败 {failed} "
                  f"| 已用 {el / 60:.1f}min 预计剩余 {eta / 60:.1f}min")

    with open(os.path.join(args.out, "manifest.jsonl"), "a", encoding="utf-8") as fh:
        for line in manifest:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"\n完成: 新缓存 {done} 张, 已存在跳过 {skipped}, 失败 {failed} → {args.out}")
    print(f"判定迭代时读取: d = np.load('<npz>'); points = d['points'].astype(np.float32)")


if __name__ == "__main__":
    main()
