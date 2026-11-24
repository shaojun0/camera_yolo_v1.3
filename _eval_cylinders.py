# _eval_cylinders.py CylinDeRS 公开数据集对比实验（判定层：论文 ResNet 引用 vs 三速几何链实测）
# 数据: D:\PycharmProjects\yolo_26\ultralytics\datasets\yolo_orientation\test
#       711 图 + 19 背景, 2227 框(fallen 101/standing 2126), HBB 4 值标签, 0=fallen 1=standing
# 检测器: F:\project\camera_yolo_v1.3\models\sensors-25-01016-v3-best.pt (单类 gas_cylinder HBB, 内网复现)
# 子命令:
#   detect                          单类 AP@50 + 背景误检统计（对比论文 test 0.910）
#   tipping --boxes gt|det          几何链六方法判定 vs GT 姿态（fallen 为正类）
#     --boxes gt:  GT 框做提示(oracle 口径, 对齐 ResNet 真值裁图协议)
#     --boxes det: 检测框做提示(部署口径); 检测框与 GT 按 IoU>=0.5 匹配后判定
# 输出: eval_work/cylinders_{detect,tipping_gt,tipping_det}.json

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np

IMG_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\yolo_orientation\test\images"
LBL_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\yolo_orientation\test\labels"
MODEL = r"F:\project\camera_yolo_v1.3\models\sensors-25-01016-v3-best.pt"
OUT_DIR = r"F:\project\camera_yolo_v1.3\eval_work"
FALLEN_CLS = 0  # 0=fallen 1=standing


def list_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    return sorted(p for p in glob.glob(os.path.join(root, "*")) if p.lower().endswith(exts))


def load_gt(labels_dir, stem, img_shape):
    """YOLO HBB 标签(cls cx cy w h 归一化) → [(cls, (cx,cy,w,h), 轴对齐多边形(4,2))]"""
    cands = glob.glob(os.path.join(labels_dir, stem + ".*"))
    if not cands:
        return []
    h, w = img_shape[:2]
    out = []
    with open(cands[0], encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in p[1:])
            cx, cy, bw, bh = cx * w, cy * h, bw * w, bh * h
            poly = np.array([[cx - bw/2, cy - bh/2], [cx + bw/2, cy - bh/2],
                             [cx + bw/2, cy + bh/2], [cx - bw/2, cy + bh/2]])
            out.append((int(p[0]), (cx, cy, bw, bh), poly))
    return out


def poly_iou(a, b):
    a = np.ascontiguousarray(a.astype(np.float32))
    b = np.ascontiguousarray(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    if inter <= 0:
        return 0.0
    area = lambda p: abs(cv2.contourArea(p))
    union = area(a) + area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def hbb_to_obb(cx, cy, w, h):
    """轴对齐框 = 旋转角为 0 的合法 OBB。"""
    return (float(cx), float(cy), float(w), float(h), 0.0)


def aabb_of_poly(poly):
    x1, y1 = poly.min(axis=0)
    x2, y2 = poly.max(axis=0)
    return int(x1), int(y1), int(x2), int(y2)


# ---------------- detect ----------------

def cmd_detect(args):
    from ultralytics import YOLO
    model = YOLO(args.model)
    paths = list_images(IMG_DIR)
    ranked, n_gt, per_img, fp_frames, fp_dets = [], 0, [], 0, 0
    t0 = time.time()
    for img_path in paths:
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt = [poly for c, _, poly in load_gt(LBL_DIR, stem, frame.shape)]
        n_gt += len(gt)
        result = model.predict(frame, conf=args.conf, iou=0.45, verbose=False)[0]
        if result.obb is not None:
            polys = result.obb.xyxyxyxy.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
        else:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            polys = [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) for x1, y1, x2, y2 in xyxy]
        dets = sorted(((float(c), p) for c, p in zip(confs, polys)), key=lambda x: -x[0])
        matched = [False] * len(gt)
        n_tp = 0
        for cf, dpts in dets:
            best_iou, best_j = 0.0, -1
            for j, gpts in enumerate(gt):
                if matched[j]:
                    continue
                iou = poly_iou(dpts, gpts)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            tp = best_iou >= 0.5
            if tp:
                matched[best_j] = True
            ranked.append((cf, tp))
            n_tp += tp
        n_fp = len(dets) - n_tp
        if len(gt) == 0:
            fp_frames += (len(dets) > 0)
            fp_dets += len(dets)
        per_img.append({"image": os.path.basename(img_path), "n_gt": len(gt),
                        "n_det": len(dets), "n_tp": n_tp})
    ranked.sort(key=lambda x: -x[0])
    tp_cum = fp_cum = 0
    prec, rec = [], []
    for cf, tp in ranked:
        tp_cum += tp
        fp_cum += (not tp)
        prec.append(tp_cum / max(tp_cum + fp_cum, 1))
        rec.append(tp_cum / max(n_gt, 1))
    ap, prev_r = 0.0, 0.0
    for p, r in zip(prec, rec):
        if r > prev_r:
            ap += p * (r - prev_r)
            prev_r = r
    out = {"model": args.model, "split": "yolo_orientation test", "conf": args.conf,
           "n_images": len(paths), "n_gt": n_gt, "AP50": round(ap, 4),
           "bg_frames": 19, "bg_frames_with_det": fp_frames, "bg_dets": fp_dets,
           "elapsed_s": round(time.time() - t0, 1), "per_image": per_img}
    out_path = os.path.join(OUT_DIR, "cylinders_detect.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[detect] AP@50={ap:.4f} (GT {n_gt} 框/{len(paths)} 图) | "
          f"背景帧误检: {fp_frames} 帧 {fp_dets} 框 → {out_path}")


# ---------------- tipping ----------------

def cmd_tipping(args):
    from ultralytics import YOLO
    from verify3d import (MoGeGravity, Sam3Segmenter, TippingJudge,
                          merge_collinear_segments, seg_quality_gate, split_mask_components)

    model = YOLO(args.model)
    conf_det = args.conf
    paths = list_images(IMG_DIR)

    est = None
    seg = None
    judge = None
    methods = ("bbox", "2d", "3d_base", "3d_gate", "3d_merge", "3d_full")
    stats = {m: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for m in methods}
    gstats = {"ground_fit": 0, "paramnet": 0, "gate_reject": 0, "n3d": 0,
              "low_elong_win": 0, "images": 0}
    per_img = []

    def max_angle_chain(m, use_merge, elong_filter):
        if m is None or m.sum() < 10:
            return None, None, None
        segments = []
        for comp in split_mask_components(m.astype(np.uint8)):
            pts = est.points_in_mask(comp.astype(bool), margin=0.5)
            if len(pts) >= 50:
                segments.append(np.asarray(pts, dtype=np.float64))
        clusters = merge_collinear_segments(segments) if use_merge else segments
        best, n_low = None, 0
        for pts in clusters:
            t3, a3, e3 = judge.judge_by_3d(pts, elongation_min=2.0)
            if t3 is None:
                continue
            if elong_filter and e3 < 2.0:
                n_low += 1
                continue
            if best is None or a3 > best[0]:
                best = (a3, e3, t3)
        if best is not None:
            return bool(best[2]), best[0], best[1]
        if elong_filter:
            t2m, a2m, _ = judge.judge_by_mask(m)
            if t2m is not None:
                return bool(t2m), a2m, None
        return None, None, None

    def four_verdicts(box, obb5, mask):
        x1, y1, x2, y2 = box
        ratio = (y2 - y1) / max(x2 - x1, 1e-6)
        v_bbox = ratio < 0.5
        cx, cy, bw, bh, r = obb5
        d = (np.cos(r), np.sin(r)) if bw >= bh else (-np.sin(r), np.cos(r))
        up = est.up_at(cx, cy)
        a2 = float(np.degrees(np.arccos(min(abs(d[0] * up[0] + d[1] * up[1]), 1.0))))
        v_2d = a2 > 45.0
        ang_win = el_win = None
        gated, note = False, ""
        v3b, _, _ = max_angle_chain(mask, use_merge=False, elong_filter=False)
        v_3d = v_2d if v3b is None else v3b
        v_3dg = v_mg = v_full = v_2d
        if mask is not None and mask.sum() >= 10:
            gstats["n3d"] += 1
            ok, ginfo = seg_quality_gate(mask, obb5, 25.0, 0.4)
            if ok:
                cm = ginfo["mask"]
                v4, _, _ = max_angle_chain(cm, use_merge=False, elong_filter=False)
                v_3dg = v_2d if v4 is None else v4
                v5, _, _ = max_angle_chain(cm, use_merge=True, elong_filter=False)
                v_mg = v_2d if v5 is None else v5
                v6, a6, e6 = max_angle_chain(cm, use_merge=True, elong_filter=True)
                v_full = v_2d if v6 is None else v6
                if a6 is not None:
                    ang_win, el_win = a6, e6
                    if el_win is not None and el_win < 2.0:
                        gstats["low_elong_win"] += 1
            else:
                v_3dg = v_mg = v_full = v_2d
                gated = True
                note = ginfo.get("reason", "")
        return (v_bbox, v_2d, v_3d, v_3dg, v_mg, v_full), ang_win, el_win, gated, note

    def accumulate(gt_tipped, verdicts, img_flags, pr):
        for m, v in zip(methods, verdicts):
            s = stats[m]
            if gt_tipped and v:
                s["tp"] += 1
            elif gt_tipped and not v:
                s["fn"] += 1
            elif not gt_tipped and v:
                s["fp"] += 1
            else:
                s["tn"] += 1
        img_flags["pairs"].append(pr)

    t0 = time.time()
    for img_path in paths:
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt = load_gt(LBL_DIR, stem, frame.shape)
        if not gt:
            continue  # 背景帧无姿态真值,不入判定表
        result = model.predict(frame, conf=conf_det, iou=0.45, verbose=False)[0]
        dets = []
        if result.obb is not None:
            polys = result.obb.xyxyxyxy.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
            xywhr = result.obb.xywhr.cpu().numpy()
            for pts, cf, xw in zip(polys, confs, xywhr):
                dets.append((float(cf), pts, tuple(float(v) for v in xw)))
        else:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), cf in zip(xyxy, confs):
                poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                dets.append((float(cf), poly, hbb_to_obb((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)))
        gt_obbs = [hbb_to_obb(*g[1]) for g in gt]

        pairs = []  # (gt_idx, box, obb5, conf|None)
        if args.boxes == "gt":
            for j, g in enumerate(gt):
                pairs.append((j, aabb_of_poly(g[2]), gt_obbs[j], None))
        else:
            matched = {}
            for cf, dpts, xw in sorted(dets, key=lambda x: -x[0]):
                best_iou, best_j = 0.0, -1
                for j, g in enumerate(gt):
                    if j in matched:
                        continue
                    iou = poly_iou(dpts, g[2])
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.5:
                    matched[best_j] = (cf, xw, aabb_of_poly(dpts))
            for j, (cf, xw, box) in sorted(matched.items(), key=lambda kv: -kv[1][0]):
                pairs.append((j, box, xw, cf))
        if not pairs:
            continue

        if est is None:
            print("加载 MoGe/SAM3/TippingJudge ...")
            est = MoGeGravity()
            seg = Sam3Segmenter()
        est.calibrate([frame])
        gstats["ground_fit" if est.ground_fit_ok else "paramnet"] += 1
        gstats["images"] += 1
        judge = TippingJudge(est, 45.0)
        boxes = [p[1] for p in pairs]
        try:
            masks = seg.masks_for_boxes(frame, boxes)
        except Exception:
            masks = [None] * len(boxes)

        stem = os.path.splitext(os.path.basename(img_path))[0]
        img_flags = {"image": stem, "source": args.boxes, "pairs": []}
        for k, (j, box, obb5, cf) in enumerate(pairs):
            mask = masks[k] if masks[k] is not None else None
            verdicts, ang3, el3, gated, note = four_verdicts(box, obb5, mask)
            gt_tipped = bool(gt[j][0] == FALLEN_CLS)
            pr = {"gt_tipped": gt_tipped, "conf": round(cf, 3) if cf is not None else None,
                  "angle3d": round(ang3, 1) if ang3 is not None else None,
                  "elong": round(el3, 1) if el3 is not None else None}
            for m, v in zip(methods, verdicts):
                pr[m] = bool(v)
            if gated:
                pr["gate"] = note
                gstats["gate_reject"] += 1
            accumulate(gt_tipped, verdicts, img_flags, pr)
        per_img.append(img_flags)
        print(f"  [{args.boxes}] {stem}: 判定 {len(pairs)} 框")

    summary = {}
    for m, s in stats.items():
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        summary[m] = {**s, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    out = {"model": args.model, "boxes": args.boxes, "confidence": conf_det,
           "gravity": gstats,
           "summary": summary, "per_image": per_img,
           "elapsed_s": round(time.time() - t0, 1)}
    out_path = os.path.join(OUT_DIR, f"cylinders_tipping_{args.boxes}.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[六方法消融] (倒伏为正类, boxes={args.boxes})")
    for m, s in summary.items():
        print(f"  {m:8s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
              f"(tp{s['tp']} fp{s['fp']} fn{s['fn']} tn{s['tn']})")
    print(f"重力来源: 地面拟合 {gstats['ground_fit']} 图 / ParamNet {gstats['paramnet']} 图 | "
          f"门禁拒判 {gstats['gate_reject']} | 获胜簇低伸长比 {gstats['low_elong_win']}")
    print(f"→ {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("detect")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--conf", type=float, default=0.25)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("tipping")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--boxes", choices=["gt", "det"], required=True)
    p.add_argument("--conf", type=float, default=0.4, help="检测置信度(det 口径)")
    p.set_defaults(func=cmd_tipping)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
