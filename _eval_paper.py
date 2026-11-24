# _eval_paper.py 论文消融评测: 检测层 AP/误报 + 判定层四方法混淆矩阵 + GT 叠加图生成
# 三个子命令(均需在项目根目录、camera env 运行):
#   overlay: 给含 tank 真值的 val 图画 GT 框+序号,供人工标注倒伏状态
#     python _eval_paper.py overlay --dataset D:/PycharmProjects/yolo_26/ultralytics/datasets/gas_obb_v2_1109 --out eval_work/overlays
#   detect:  新旧模型检测层对比(tank AP@50 + 指定目录误报统计),出表1数据
#     python _eval_paper.py detect --model F:/project/paramnet_yolo/models/best.pt \
#         --dataset .../gas_obb_v2_1109 --split val --extra-dirs "D:/PycharmProjects/yolo_26/ultralytics/test_image" \
#         --extra-glob "*_mq.jpg;1520.jpg;54_mq.jpg" --out eval_work/detect_new.json
#   tipping: 四方法(bbox/2D OBB/3D无门禁/3D+门禁)在倒伏真值上跑混淆矩阵,出表2数据
#     python _eval_paper.py tipping --model .../best.pt --dataset .../gas_obb_v2_1109 --split val \
#         --tipping eval_work/gt_tipping.json --out eval_work/tipping.json

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np


# ---------------- GT 解析 ----------------

def load_gt(labels_dir, image_stem, img_shape):
    """按图名 stem 找标签文件并反归一化为像素多边形。返回 [(cls, (4,2))];无标签返回 []。"""
    cands = glob.glob(os.path.join(labels_dir, image_stem + ".*")) or \
        glob.glob(os.path.join(labels_dir, image_stem + "_*.*"))
    if not cands:
        return []
    h, w = img_shape[:2]
    out = []
    with open(cands[0], encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) != 9:
                continue
            pts = np.array(list(map(float, p[1:])), np.float64).reshape(4, 2)
            pts[:, 0] *= w
            pts[:, 1] *= h
            out.append((int(p[0]), pts))
    return out


def poly_iou(a, b):
    """两个凸四边形 IoU(cv2.intersectConvexConvex)。"""
    a = np.ascontiguousarray(a.astype(np.float32))
    b = np.ascontiguousarray(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    if inter <= 0:
        return 0.0
    area = lambda p: abs(cv2.contourArea(p))
    union = area(a) + area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def list_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    return sorted(p for p in glob.glob(os.path.join(root, "*")) if p.lower().endswith(exts))


# ---------------- overlay: GT 框索引叠加 ----------------

def cmd_overlay(args):
    from ultralytics import YOLO  # noqa: F401  仅确保环境可用
    import yaml

    ds = args.dataset
    split = args.split
    img_dir = os.path.join(ds, split, "images")
    lbl_dir = os.path.join(ds, split, "labels")
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    names = {0: "oxygen_tank", 1: "person"}
    try:
        with open(os.path.join(ds, "data.yaml"), encoding="utf-8") as fh:
            names = yaml.safe_load(fh)["names"]
    except Exception:
        pass

    made = 0
    for img_path in list_images(img_dir):
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt = load_gt(lbl_dir, stem, frame.shape)
        tanks = [(i, pts) for i, (c, pts) in enumerate(gt) if c == 0]
        if not tanks:
            continue
        for j, (gi, pts) in enumerate(tanks):
            poly = pts.astype(np.int32)
            cv2.polylines(frame, [poly], True, (0, 200, 0), 2)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(frame, f"T{j}", (c[0] - 12, c[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        persons = sum(1 for c, _ in gt if c == 1)
        cv2.putText(frame, f"{os.path.basename(img_path)} tanks={len(tanks)} person={persons}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, stem + ".jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        made += 1
    print(f"overlay 完成: {made} 张含 tank 真值的图 → {out_dir}")


# ---------------- detect: 检测层 AP + 误报统计(表1) ----------------

def eval_detect(model, img_paths, lbl_dir, conf_thres):
    """返回 (per-image 记录, AP@50, 全局 GT 框数)。仅评 oxygen_tank(cls 0)。"""
    recs, ranked, n_gt_total = [], [], 0
    for img_path in img_paths:
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt = [pts for c, pts in load_gt(lbl_dir, stem, frame.shape) if c == 0]
        n_gt_total += len(gt)
        result = model.predict(frame, conf=conf_thres, iou=0.45, verbose=False)[0]
        dets = []
        if result.obb is not None:
            polys = result.obb.xyxyxyxy.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
            clss = result.obb.cls.cpu().numpy().astype(int)
            for pts, cf, cl in zip(polys, confs, clss):
                if cl == 0:
                    dets.append((float(cf), pts))
        matched = [False] * len(gt)
        dets_sorted = sorted(dets, key=lambda x: -x[0])
        tp_flags = []
        for cf, dpts in dets_sorted:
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
            tp_flags.append((float(cf), bool(tp)))
        recs.append({"image": os.path.basename(img_path), "n_gt": len(gt),
                     "n_det": len(dets), "dets": tp_flags})
    # AP: 按 conf 降序累计
    ranked.sort(key=lambda x: -x[0])
    tp_cum, fp_cum, prec, rec = 0, 0, [], []
    for cf, tp in ranked:
        tp_cum += tp
        fp_cum += (not tp)
        prec.append(tp_cum / max(tp_cum + fp_cum, 1))
        rec.append(tp_cum / max(n_gt_total, 1))
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(prec, rec):  # 逐点插值(增量召回段取最大精度)
        if r > prev_r:
            ap += p * (r - prev_r)
            prev_r = r
    return recs, ap, n_gt_total


def cmd_detect(args):
    from ultralytics import YOLO

    ds, split = args.dataset, args.split
    img_dir = os.path.join(ds, split, "images")
    lbl_dir = os.path.join(ds, split, "labels")
    paths = list_images(img_dir)
    extra = []
    if args.extra_dirs:
        pats = [s.strip() for s in args.extra_glob.split(";") if s.strip()]
        for d in args.extra_dirs.split(";"):
            d = d.strip()
            if not d:
                continue
            if pats:
                for pat in pats:
                    extra += glob.glob(os.path.join(d, pat))
            else:
                extra += list_images(d)
        extra = sorted(set(p for p in extra if os.path.basename(p) not in
                           {os.path.basename(x) for x in paths}))
    model = YOLO(args.model)
    t0 = time.time()
    recs_val, ap, n_gt = eval_detect(model, paths, lbl_dir, args.conf)
    recs_extra, ap_x, n_gt_x = ([], 0.0, 0) if not extra else \
        eval_detect(model, extra, os.path.join(ds, split, "labels"), args.conf)
    fp_frames = sum(1 for r in recs_extra if r["n_det"] > 0)
    fp_dets = sum(r["n_det"] for r in recs_extra)
    out = {
        "model": args.model,
        "split": f"{ds}:{split}",
        "n_images": len(paths), "n_gt_tank": n_gt, "AP50": round(ap, 4),
        "extra_dirs": args.extra_dirs, "n_extra": len(extra),
        "extra_frames_with_tank_det": fp_frames, "extra_tank_dets": fp_dets,
        "per_image": recs_val + recs_extra,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"[detect] AP@50={ap:.4f} (GT {n_gt} 框/{len(paths)} 图) | "
          f"额外目录 {len(extra)} 图: 有 tank 检出的帧 {fp_frames}, tank 检出 {fp_dets} → {args.out}")


# ---------------- tipping: 四方法消融(表2) ----------------

def obb_long_dir(cx, cy, w, h, r):
    from math import cos, sin
    return (np.array([cos(r), sin(r)]) if w >= h else np.array([-sin(r), cos(r)]))


def cmd_tipping(args):
    from ultralytics import YOLO
    from verify3d import (
        MoGeGravity,
        Sam3Segmenter,
        TippingJudge,
        merge_collinear_segments,
        seg_quality_gate,
        split_mask_components,
    )

    with open(args.tipping, encoding="utf-8") as fh:
        gt_tipping = json.load(fh)  # {stem: [tipped(0/1), ...] 与标签文件中 tank 框顺序一致}
    extras = []
    if args.extras:
        with open(args.extras, encoding="utf-8") as fh:
            extras = json.load(fh)  # [{image, boxes(4点多边形), flags}, ...] 人工核对的场景补充集

    ds, split = args.dataset, args.split
    img_dir = os.path.join(ds, split, "images")
    lbl_dir = os.path.join(ds, split, "labels")
    model = YOLO(args.model)
    conf_gate = args.confidence

    est = None
    judge = None
    stats = {m: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "skip3d": 0, "n3d": 0}
             for m in ("bbox", "2d", "3d_base", "3d_gate", "3d_merge", "3d_full")}
    per_img = []

    def max_angle_chain(m, use_merge, elong_filter):
        """给定 mask 的 3D 链:连通域拆分(→共线段合并)→逐簇判→最大夹角。

        use_merge: 共线段合并(遮挡隔断防御);elong_filter: 伸长比<2 的团状簇
        不参与定论,且全为团状时降级 2D mask 轴向(生产语义)。
        返回 (verdict|None, angle|None, elong|None)。
        """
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
            # 生产链: 3D 无定论(点不足/全团状) → 2D mask 轴向降级
            t2m, a2m, _ = judge.judge_by_mask(m)
            if t2m is not None:
                return bool(t2m), a2m, None
        return None, None, None

    def four_verdicts(box, obb5, mask):
        """递增式消融(镜像生产链):
        M1 bbox 宽高比;M2 2D OBB 轴向;
        M3 3d_base: 拆分+逐块最大夹角(无门禁/合并/伸长比过滤,旧链);
        M4 3d_gate: +门禁(失败退 2D 哨兵);
        M5 3d_merge: +共线段合并;
        M6 3d_full: +伸长比预过滤与 2D mask 降级(完整生产链)。
        返回 (v1..v6, ang_win, elong_win, gated, note),ang/elong 为 M6 获胜簇读数。
        """
        x1, y1, x2, y2 = box
        ratio = (y2 - y1) / max(x2 - x1, 1e-6)
        v_bbox = ratio < 0.5
        cx, cy, bw, bh, r = obb5
        long_dir = obb_long_dir(cx, cy, bw, bh, r)
        up = est.up_at(cx, cy)
        a2 = float(np.degrees(np.arccos(min(abs(float(np.dot(long_dir, up))), 1.0))))
        v_2d = a2 > 45.0
        ang_win = el_win = None
        gated, note = False, ""

        v3b, _, _ = max_angle_chain(mask, use_merge=False, elong_filter=False)
        v_3d = v_2d if v3b is None else v3b

        v_3dg = v_mg = v_full = v_2d
        if mask is not None and mask.sum() >= 10:
            stats["3d_base"]["n3d"] += 1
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
            else:
                gated = True
                note = ginfo.get("reason", "")
        return v_bbox, v_2d, v_3d, v_3dg, v_mg, v_full, ang_win, el_win, gated, note

    def accumulate(gt_tipped, verdicts, img_flags, pr):
        for m, v in zip(("bbox", "2d", "3d_base", "3d_gate", "3d_merge", "3d_full"), verdicts):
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
    # ---------- 数据集 val 划分 ----------
    for img_path in list_images(img_dir):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        flags = gt_tipping.get(stem)
        if flags is None:
            continue  # 未标注倒伏真值的图不进表2
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        gt = [pts for c, pts in load_gt(lbl_dir, stem, frame.shape) if c == 0]
        if len(gt) != len(flags):
            print(f"[跳过] {stem}: GT {len(gt)} 框与真值 {len(flags)} 条不一致")
            continue
        result = model.predict(frame, conf=conf_gate, iou=0.45, verbose=False)[0]
        dets = []
        if result.obb is not None:
            polys = result.obb.xyxyxyxy.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
            clss = result.obb.cls.cpu().numpy().astype(int)
            xywhr = result.obb.xywhr.cpu().numpy()
            for pts, cf, cl, xw in zip(polys, confs, clss, xywhr):
                if cl == 0:
                    dets.append((float(cf), pts, tuple(map(float, xw))))
        matched = {}
        for cf, dpts, xw in sorted(dets, key=lambda x: -x[0]):
            best_iou, best_j = 0.0, -1
            for j, gpts in enumerate(gt):
                if j in matched:
                    continue
                iou = poly_iou(dpts, gpts)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.5:
                matched[best_j] = (cf, xw)
        if not matched:
            continue

        if est is None:
            print("加载 MoGe/SAM3/TippingJudge ...")
            est = MoGeGravity()
            seg = Sam3Segmenter()
        est.calibrate([frame])
        judge = TippingJudge(est, 45.0)
        det_items = sorted(matched.items(), key=lambda x: -x[1][0])
        boxes = []
        for j, (cf, xw) in det_items:
            g = gt[j]
            x1, y1 = g.min(axis=0)
            x2, y2 = g.max(axis=0)
            boxes.append(tuple(map(int, (x1, y1, x2, y2))))
        try:
            masks = seg.masks_for_boxes(frame, boxes)
        except Exception:
            masks = [None] * len(boxes)

        img_flags = {"image": stem, "source": "val", "pairs": []}
        for k, (j, (cf, xw)) in enumerate(det_items):
            mask = masks[k] if masks[k] is not None else None
            g = gt[j]
            x1, y1 = g.min(axis=0)
            x2, y2 = g.max(axis=0)
            vb, v2, v3b, v3g, v3m, v3f, ang3, el3, gated, note = four_verdicts(
                tuple(map(int, (x1, y1, x2, y2))), xw, mask)
            pr = {"gt_tipped": bool(flags[j]), "bbox": vb, "2d": v2,
                  "3d_base": v3b, "3d_gate": v3g, "3d_merge": v3m, "3d_full": v3f,
                  "conf": round(cf, 3)}
            if ang3 is not None:
                pr["angle3d"] = round(ang3, 1)
                if el3 is not None:
                    pr["elong"] = round(el3, 1)
            if note:
                pr["gate"] = note
            accumulate(bool(flags[j]), (vb, v2, v3b, v3g, v3m, v3f), img_flags, pr)
        per_img.append(img_flags)
        print(f"  [val] {stem}: 匹配 {len(det_items)} 对")

    # ---------- 实际场景补充集(人工核对真值) ----------
    seg_ready = est is not None
    for item in extras:
        img_path = item["image"]
        flags = item["flags"]
        gt = [np.array(b, np.float64) for b in item["boxes"]]
        frame = cv2.imread(img_path)
        if frame is None or len(gt) != len(flags):
            print(f"[跳过extra] {img_path}")
            continue
        result = model.predict(frame, conf=conf_gate, iou=0.45, verbose=False)[0]
        dets = []
        if result.obb is not None:
            polys = result.obb.xyxyxyxy.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
            clss = result.obb.cls.cpu().numpy().astype(int)
            xywhr = result.obb.xywhr.cpu().numpy()
            for pts, cf, cl, xw in zip(polys, confs, clss, xywhr):
                if cl == 0:
                    dets.append((float(cf), pts, tuple(map(float, xw))))
        matched = {}
        for cf, dpts, xw in sorted(dets, key=lambda x: -x[0]):
            best_iou, best_j = 0.0, -1
            for j, gpts in enumerate(gt):
                if j in matched:
                    continue
                iou = poly_iou(dpts, gpts)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.5:
                matched[best_j] = (cf, xw)
        if not matched:
            print(f"[extra无匹配] {os.path.basename(img_path)}")
            continue
        if not seg_ready:
            print("加载 MoGe/SAM3/TippingJudge ...")
            est = MoGeGravity()
            seg = Sam3Segmenter()
            seg_ready = True
        est.calibrate([frame])
        judge = TippingJudge(est, 45.0)
        det_items = sorted(matched.items(), key=lambda x: -x[1][0])
        boxes = []
        for j, (cf, xw) in det_items:
            g = gt[j]
            boxes.append(tuple(map(int, g.min(axis=0))) + tuple(map(int, g.max(axis=0))))
        try:
            masks = seg.masks_for_boxes(frame, boxes)
        except Exception:
            masks = [None] * len(boxes)
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img_flags = {"image": stem, "source": "extra", "pairs": []}
        for k, (j, (cf, xw)) in enumerate(det_items):
            mask = masks[k] if masks[k] is not None else None
            g = gt[j]
            box = tuple(map(int, g.min(axis=0))) + tuple(map(int, g.max(axis=0)))
            vb, v2, v3b, v3g, v3m, v3f, ang3, el3, gated, note = four_verdicts(box, xw, mask)
            pr = {"gt_tipped": bool(flags[j]), "bbox": vb, "2d": v2,
                  "3d_base": v3b, "3d_gate": v3g, "3d_merge": v3m, "3d_full": v3f,
                  "conf": round(cf, 3)}
            if ang3 is not None:
                pr["angle3d"] = round(ang3, 1)
                if el3 is not None:
                    pr["elong"] = round(el3, 1)
            if note:
                pr["gate"] = note
            accumulate(bool(flags[j]), (vb, v2, v3b, v3g, v3m, v3f), img_flags, pr)
        per_img.append(img_flags)
        print(f"  [extra] {stem}: 匹配 {len(det_items)} 对")

    summary = {}
    for m, s in stats.items():
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        summary[m] = {**s, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    out = {"model": args.model, "confidence": conf_gate,
           "n_images": len(per_img), "summary": summary, "per_image": per_img,
           "elapsed_s": round(time.time() - t0, 1)}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\n[四方法消融] (倒伏为正类)")
    for m, s in summary.items():
        print(f"  {m:8s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
              f"(tp{ s['tp']} fp{ s['fp']} fn{ s['fn']} tn{ s['tn']})")
    print(f"→ {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("overlay")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--out", default="eval_work/overlays")
    p.set_defaults(func=cmd_overlay)

    p = sub.add_parser("detect")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--extra-dirs", default="", help="分号分隔的额外图目录(误报集)")
    p.add_argument("--extra-glob", default="", help="分号分隔的文件名模式")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("tipping")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--tipping", required=True, help="倒伏真值 json: {stem: [0/1,...]}")
    p.add_argument("--extras", default="", help="实际场景补充集 json(extras_gt.json)")
    p.add_argument("--confidence", type=float, default=0.75)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_tipping)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
