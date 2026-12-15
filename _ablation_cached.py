# _ablation_cached.py 判定层递增消融(读点云缓存,CPU,不加载检测/分割/几何模型)。
# 与 _eval_paper.py tipping 的 four_verdicts/max_angle_chain 同语义,去掉依赖检测器旋转框的门禁行;
# 行按最终流程的执行顺序递进,每行在上一行基础上叠加一个组件(倒伏为正类,阈值 45°):
#   bbox   水平框宽高比(高/宽 < 0.5)
#   2d     二维旋转框轴向:旋转框长轴与该处二维重力向上向量的夹角(旋转框取掩码最小外接矩形)
#   3d     基线:连通域拆分 → 深度带取点 → 逐段 PCA 取最大夹角;无定论时退 2d
#   sor    3d + 统计离群剔除(合并且在合并之前,与 run_image.py 顺序一致)
#   merge  sor + 共线段合并
#   full   merge + 团状簇(伸长比 < 2)不参与定论,全团状退二维掩码轴向   ← 带 SOR 的完整方法
# 另给不带 SOR 的 merge0 / full0:full0 = 论文链(_eval_cylinders_cached.py 的 pca 行),须复现表 1 / 表 2。
# 子命令:
#   run    读缓存逐框算 → eval_work/ablation_{exp,cyl}.json
#   table  读两个 JSON 出论文 Markdown 表、配对不一致数、触发统计、置信区间、阈值扫描
# 运行(项目根, camera env;run 启动时 import sor_denoise 需约 30s 加载 torch):
#   D:/anaconda/envs/camera/python.exe _ablation_cached.py run --dataset exp --limit 150 --verify-against eval_work/experiment_eval_gt.json   # 冒烟
#   D:/anaconda/envs/camera/python.exe -u _ablation_cached.py run --dataset exp    # 全量,约 10min
#   D:/anaconda/envs/camera/python.exe -u _ablation_cached.py run --dataset cyl    # 全量,约 25min
#   D:/anaconda/envs/camera/python.exe _ablation_cached.py table

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, r"F:\project\paramnet_yolo")  # sor_denoise 的源头仓库,只 import 不另抄一份

import cv2
import numpy as np

from _eval_cylinders_cached import (
    CLS_FALLEN,
    CLS_STANDING,
    CLS_UNKNOWN,
    hbb_poly,
    load_gt,
    poly_iou,
)
from verify3d.cylinder import pca_axis
from verify3d.tipping import mask_long_axis, merge_collinear_segments, split_mask_components

BASE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(BASE, "eval_work")
DATASETS = {
    "exp": {"name": "自建评测集", "cache": os.path.join(BASE, "cache_experiment_gt"),
            "labels": r"D:\PycharmProjects\yolo_26\ultralytics\datasets\experiment\val\labels",
            "out": os.path.join(EVAL, "ablation_exp.json"), "ref": "experiment_eval_gt.json"},
    "cyl": {"name": "CylinDeRS 验证集", "cache": os.path.join(BASE, "cache_cylinders_val_gt"),
            "labels": r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\labels",
            "out": os.path.join(EVAL, "ablation_cyl.json"), "ref": "cylinders_cached_eval_gt.json"},
}
ASPECT_MAX = 0.5   # 水平框宽高比判据:高/宽低于该值判倒伏(与 _eval_paper.py 同)
MIN_PTS = 50       # 段/簇参与 PCA 的点数下限(同 judge_by_3d)
ROWS_NO_SOR = ("bbox", "2d", "3d", "merge0", "full0")
ROWS_SOR = ("bbox", "2d", "3d", "sor", "merge", "full")
ROW_NAME = {"bbox": "水平框宽高比", "2d": "二维旋转框轴向夹角", "3d": "三维点云主轴夹角(基线)",
            "sor": "基线+统计离群剔除", "merge": "上行+共线段合并", "full": "完整方法(上行+团状簇预过滤)",
            "merge0": "基线+共线段合并(无SOR)", "full0": "完整方法(无SOR)"}
SWEEP = (30, 35, 40, 45, 50, 55, 60, 65, 70, 75)


# ---------------- 单框几何(全部与生产链同式) ----------------

def segments_of(mask, points, valid, margin):
    """掩码 → 点云段列表。与 _eval_cylinders_cached.chain_verdict 的分段取点逐式相同
    (连通域拆分 → 有效点 → 深度带 → 点数下限);full0 行能否复现论文链取决于此。"""
    segs = []
    for comp in split_mask_components(mask.astype(np.uint8)):
        m = comp.astype(bool) & valid
        if m.sum() < MIN_PTS:
            continue
        pts = points[m].astype(np.float64)
        if len(pts) > MIN_PTS and margin is not None:  # 深度带过滤(与 points_in_mask 同式)
            z = pts[:, 2]
            zmed = np.median(z)
            pts = pts[np.abs(z - zmed) < margin * max(zmed, 1e-6)]
        if len(pts) >= MIN_PTS:
            segs.append(pts)
    return segs


def seg_pca(pts, gravity):
    """单段/单簇的 PCA:(夹角, 伸长比);点数不足返回 None(同 judge_by_3d)。"""
    if len(pts) < MIN_PTS:
        return None
    axis, elong = pca_axis(pts)
    angle = float(np.degrees(np.arccos(min(abs(float(axis @ gravity)), 1.0))))
    return angle, elong


def angle_to_up(direction, up):
    cos = abs(float(direction @ up))
    return float(np.degrees(np.arccos(min(cos, 1.0))))


def field_up(field, cx, cy):
    """二维重力向上向量在该像素处的单位向量(同 up_at);场不可用返回 None。"""
    if field is None:
        return None
    v = field[:, int(cy), int(cx)].astype(np.float64)
    nn = float(np.linalg.norm(v))
    return v / nn if nn > 1e-6 else None


def rot_box_angle(mask, box, field):
    """二维旋转框轴向夹角(同 judge_by_obb 的式)。真值框协议下没有检测器旋转框,
    有掩码时取掩码最小外接旋转矩形的长轴,无掩码时退水平框长轴。"""
    if mask is not None and mask.sum() >= 10:
        ys, xs = np.nonzero(mask)
        rect = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
        corners = cv2.boxPoints(rect)
        cx, cy = rect[0]
    else:
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
    up = field_up(field, cx, cy)
    if up is None:
        return None
    edges = np.roll(corners, -1, axis=0) - corners  # 取最长边方向,不依赖 minAreaRect 的角度约定
    long_dir = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    return angle_to_up(long_dir / np.linalg.norm(long_dir), up)


def chain_fallback(mask, box, field):
    """论文链在无合格三维簇时的二维回退(chain_verdict 同式):掩码主轴 → 水平框长轴。
    返回 (夹角, 来源);场不可用返回 (None, None)。"""
    if field is None:
        return None, None
    if mask is not None and mask.sum() >= 10:
        axis2 = mask_long_axis(mask.astype(np.uint8))
        if axis2 is not None:
            ys, xs = np.nonzero(mask)
            up = field_up(field, xs.mean(), ys.mean())
            if up is not None:
                return angle_to_up(axis2, up), "2d_mask"
    x1, y1, x2, y2 = box
    long_dir = np.array([0.0, 1.0]) if (y2 - y1) >= (x2 - x1) else np.array([1.0, 0.0])
    up = field_up(field, (x1 + x2) / 2, (y1 + y2) / 2)
    if up is None:
        return None, None
    return angle_to_up(long_dir, up), "2d_sentinel"


def judge_box(box, mask, points, valid, gravity, field, thresh, elong_min, margin):
    """单框各行的 (判定, 夹角, 来源) 与触发统计。夹角保留 2 位小数;判定按未取整夹角算。"""
    x1, y1, x2, y2 = box
    a2 = rot_box_angle(mask, box, field)
    rows = {
        "bbox": [(y2 - y1) / max(x2 - x1, 1e-6) < ASPECT_MAX, None, "bbox"],
        "2d": [a2 is not None and a2 > thresh, a2, None if a2 is None else "2d_obb"],
    }
    has_mask = mask is not None and bool(mask.sum() >= 10)
    segs0 = segments_of(mask, points, valid, margin) if has_mask else []
    rec = {"rows": rows, "n_seg": len(segs0), "n_cluster": [0, 0], "n_blob": [0, 0],
           "elong_win": [None, None], "sor_rm": 0, "sor_dseg": 0, "sor_dmax": 0.0}

    for s in (0, 1):
        segs = []
        for pts in segs0:
            if s:
                before = seg_pca(pts, gravity)
                kept = sor_denoise(pts)
                rec["sor_rm"] += len(pts) - len(kept)
                if before is not None:
                    after = seg_pca(kept, gravity)
                    if after is not None:
                        shift = abs(after[0] - before[0])
                        rec["sor_dmax"] = max(rec["sor_dmax"], shift)
                        rec["sor_dseg"] += shift >= 0.5
                pts = kept
            segs.append(pts)
        # 基线:逐段取最大夹角
        per_seg = [r for r in (seg_pca(p, gravity) for p in segs) if r is not None]
        base = max(per_seg, key=lambda r: r[0]) if per_seg else None
        # 合并后逐簇
        clusters = merge_collinear_segments(segs) if len(segs) > 1 else segs
        per_cl = [r for r in (seg_pca(p, gravity) for p in clusters) if r is not None]
        best_m = max(per_cl, key=lambda r: r[0]) if per_cl else None
        n_blob = sum(1 for r in per_cl if r[1] < elong_min)
        per_ok = [r for r in per_cl if r[1] >= elong_min]
        best_f = max(per_ok, key=lambda r: r[0]) if per_ok else None
        rec["n_cluster"][s] = len(clusters)
        rec["n_blob"][s] = n_blob
        rec["elong_win"][s] = best_f[1] if best_f else None

        # 基线/合并行:三维无定论时退二维旋转框轴向(同 four_verdicts)
        for name, best in (("3d" if not s else "sor", base), ("merge0" if not s else "merge", best_m)):
            if best is None:
                rows[name] = list(rows["2d"])
            else:
                rows[name] = [best[0] > thresh, best[0], "3d"]
        # 完整方法 = 论文链:无段即无判定(不回退);有段但全为团状时退二维掩码轴向
        if not segs:
            rows["full0" if not s else "full"] = [False, None, None]
        elif best_f is not None:
            rows["full0" if not s else "full"] = [best_f[0] > thresh, best_f[0], "3d"]
        else:
            fb_angle, fb_src = chain_fallback(mask, box, field)
            rows["full0" if not s else "full"] = [
                fb_angle is not None and fb_angle > thresh, fb_angle, fb_src]

    for v in rows.values():
        v[1] = None if v[1] is None else round(v[1], 2)
    return rec


# ---------------- 统计口径 ----------------

def verdict(pr, row, thresh):
    """某行在给定阈值下的判定。宽高比行与阈值无关,其余行按夹角。"""
    v, angle, src = pr["rows"][row]
    return bool(v) if src == "bbox" else (angle is not None and angle > thresh)


def counts(pairs, row, thresh, extra=None):
    """论文口径的 tp/fp/fn/tn:倒伏=正类;未知真值判倒伏计入 FP(与 _table_paper_main 一致)。
    extra = (未匹配的倒伏真值数, 未匹配的站立真值数)。"""
    extra = extra or (0, 0)
    tp = fp = fn = tn = unk_fp = 0
    for pr in pairs:
        g, v = pr["gt_cls"], verdict(pr, row, thresh)
        if g == CLS_FALLEN:
            tp, fn = tp + v, fn + (not v)
        elif g == CLS_STANDING:
            fp, tn = fp + v, tn + (not v)
        elif v:
            unk_fp, fp = unk_fp + 1, fp + 1
    return {"tp": tp, "fp": fp, "fn": fn + extra[0], "tn": tn + extra[1], "unk_fp": unk_fp}


def prf(c):
    p = c["tp"] / max(c["tp"] + c["fp"], 1)
    r = c["tp"] / max(c["tp"] + c["fn"], 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def wilson(k, n, z=1.96):
    """比例 k/n 的 95% Wilson 区间。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def discordant(pairs, a, b, thresh):
    """相邻两行的配对差异:(a 错 b 对, a 对 b 错);姿态未知真值不参与。"""
    fixed = broke = 0
    for pr in pairs:
        if pr["gt_cls"] == CLS_UNKNOWN:
            continue
        fallen = pr["gt_cls"] == CLS_FALLEN
        ca, cb = verdict(pr, a, thresh) == fallen, verdict(pr, b, thresh) == fallen
        fixed, broke = fixed + (not ca and cb), broke + (ca and not cb)
    return fixed, broke


def mcnemar_p(fixed, broke):
    n = fixed + broke
    if n == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(min(fixed, broke), n, 0.5).pvalue)


def md_row(name, c):
    p, r, f = prf(c)
    return f"| {name} | {p:.3f} | {r:.3f} | {f:.3f} | {c['tp']}, {c['fp']}, {c['fn']} |"


# ---------------- run: 逐框计算 ----------------

def cmd_run(args):
    ds = DATASETS[args.dataset]
    global sor_denoise
    from paramnet_yolo import sor_denoise  # 延迟导入:加载 torch 约 30s,table 子命令用不到

    files = sorted(glob.glob(os.path.join(ds["cache"], "*.npz")))
    if args.limit:
        files = files[: args.limit]
    ref = None
    if args.verify_against:
        d = json.load(open(args.verify_against, encoding="utf-8"))
        ref = {(img["stem"], pr["k"]): pr for img in d["per_image"] for pr in img["pairs"]}
    print(f"[{ds['name']}] 缓存 {len(files)} 张,阈值 {args.thresh}°,伸长比下限 {args.elong_min} → 逐框计算")
    t0 = time.time()
    per_image, extra = [], [0, 0]
    for fi, fpath in enumerate(files):
        d = np.load(fpath, allow_pickle=False)
        n_boxes = int(d["n_boxes"])
        stem = str(d["stem"])
        if n_boxes == 0:
            # 无缓存框的图:真值框全部按未匹配计,否则分母会丢
            for c, _ in load_gt(ds["labels"], stem):
                if c == CLS_FALLEN:
                    extra[0] += 1
                elif c == CLS_STANDING:
                    extra[1] += 1
            continue
        points = d["points"].astype(np.float32)
        valid = d["valid"].astype(bool)
        gravity = d["gravity3d"].astype(np.float64)
        field = d["field"].astype(np.float32) if "field" in d.files else None
        H, W = valid.shape
        gts = [(c, hbb_poly(cx, cy, w, h, W, H)) for c, (cx, cy, w, h) in load_gt(ds["labels"], stem)]
        boxes, polys, masks = [], [], []
        for k in range(n_boxes):
            box = tuple(np.asarray(d[f"box_{k}"]).tolist())
            boxes.append(box)
            polys.append(np.array([[box[0], box[1]], [box[2], box[1]],
                                   [box[2], box[3]], [box[0], box[3]]], np.float32))
            mask = d[f"mask_{k}"] if f"mask_{k}" in d.files else None
            if mask is not None:
                mask = np.asarray(mask).astype(bool)
                if mask.shape != valid.shape:
                    mask = cv2.resize(mask.astype(np.uint8), (W, H),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
            masks.append(mask)

        # 真值框协议:缓存框即真值框;匹配逻辑照搬 _eval_cylinders_cached 以防标签顺序差异
        recs, used_gt = [], set()
        for k in range(n_boxes):
            best_iou, best_j = 0.0, -1
            for j, (_, gpoly) in enumerate(gts):
                if j in used_gt:
                    continue
                iou = poly_iou(polys[k], gpoly)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            matched = best_j >= 0 and best_iou >= 0.5
            if matched:
                used_gt.add(best_j)
            rec = judge_box(boxes[k], masks[k], points, valid, gravity, field,
                            args.thresh, args.elong_min, args.margin)
            rec.update({"k": k, "iou": round(best_iou, 3) if best_j >= 0 else 0.0,
                        "gt_cls": gts[best_j][0] if matched else None})
            # 与现有出表脚本兼容的字段:full0 行 = 论文链
            fv, fa, fs = rec["rows"]["full0"]
            rec["pca_angle"], rec["pca_src"] = fa, fs
            rec["elong"] = (None if rec["elong_win"][0] is None
                            else round(rec["elong_win"][0], 2))  # 获胜簇的伸长比
            rec["n_clusters"] = rec["n_cluster"][0]
            recs.append(rec)
        for j, (c, _) in enumerate(gts):
            if j in used_gt:
                continue
            if c == CLS_FALLEN:
                extra[0] += 1
            elif c == CLS_STANDING:
                extra[1] += 1
        per_image.append({"stem": stem, "pairs": recs})
        if (fi + 1) % 25 == 0 or fi == len(files) - 1:
            el = time.time() - t0
            eta = el / (fi + 1) * (len(files) - fi - 1)
            print(f"[{fi + 1}/{len(files)}] 已用 {el / 60:.1f}min 预计剩余 {eta / 60:.1f}min", flush=True)

    pairs = [pr for img in per_image for pr in img["pairs"]]
    summary = {row: counts(pairs, row, args.thresh, extra)
               for row in ROWS_NO_SOR + ("sor", "merge", "full")}
    out = {"dataset": args.dataset, "n_images": len(per_image), "n_boxes": len(pairs),
           "thresh": args.thresh, "elong_min": args.elong_min, "margin": args.margin,
           "n_unmatched": extra, "summary": summary, "per_image": per_image,
           "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)

    print(f"\n[{ds['name']}] {len(per_image)} 图 / {len(pairs)} 框,未匹配真值 倒伏{extra[0]} 站立{extra[1]},"
          f"用时 {(time.time() - t0) / 60:.1f}min")
    for row in ROWS_NO_SOR + ("sor", "merge", "full"):
        p, r, f = prf(summary[row])
        c = summary[row]
        print(f"  {row:6s} P={p:.3f} R={r:.3f} F1={f:.3f} (tp{c['tp']} fp{c['fp']} fn{c['fn']} tn{c['tn']})")
    if ref is not None:
        bad = []
        for img in per_image:
            for pr in img["pairs"]:
                r0 = ref.get((img["stem"], pr["k"]))
                if r0 is None:
                    bad.append((img["stem"], pr["k"], "参照里没有"))
                    continue
                same_v = verdict(pr, "full0", args.thresh) == (r0["pca_angle"] is not None and r0["pca_angle"] > args.thresh)
                same_a = (pr["pca_angle"] is None) == (r0["pca_angle"] is None) and (
                    pr["pca_angle"] is None or abs(pr["pca_angle"] - r0["pca_angle"]) <= 0.05)
                if not (same_v and same_a and pr["pca_src"] == r0["pca_src"]):
                    bad.append((img["stem"], pr["k"], f"新 {pr['pca_angle']}/{pr['pca_src']}"
                                f" vs 旧 {r0['pca_angle']}/{r0['pca_src']}"))
        print(f"\n[复现核对] full0 行 vs {os.path.basename(args.verify_against)}: "
              f"{len(pairs) - len(bad)}/{len(pairs)} 一致")
        for b in bad[:10]:
            print("   不一致:", b)
    print(f"→ {args.out}")


# ---------------- table: 出表 ----------------

def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return d, [pr for img in d["per_image"] for pr in img["pairs"]]


def report(name, d, pairs, thresh):
    extra = tuple(d["n_unmatched"])
    n_cls = {c: sum(1 for pr in pairs if pr["gt_cls"] == c) for c in (CLS_FALLEN, CLS_STANDING, CLS_UNKNOWN)}
    print(f"\n=== {name}:{d['n_images']} 图 / {len(pairs)} 框 "
          f"(倒伏 {n_cls[CLS_FALLEN]},站立 {n_cls[CLS_STANDING]},未知 {n_cls[CLS_UNKNOWN]}) ===")
    print("\n[五行版·不带 SOR]  | 方法 | P | R | F1 | tp, fp, fn |")
    for row in ROWS_NO_SOR:
        print(md_row(ROW_NAME[row], counts(pairs, row, thresh, extra)))
    print("\n[六行版·带 SOR]  | 方法 | P | R | F1 | tp, fp, fn |")
    for row in ROWS_SOR:
        print(md_row(ROW_NAME[row], counts(pairs, row, thresh, extra)))

    print("\n[相邻行配对差异] a → b: a 错 b 对 / a 对 b 错 (精确 McNemar p)")
    for a, b in (("bbox", "2d"), ("2d", "3d"), ("3d", "merge0"), ("merge0", "full0"),
                 ("3d", "sor"), ("sor", "merge"), ("merge", "full")):
        fx, bk = discordant(pairs, a, b, thresh)
        print(f"  {a:6s} → {b:6s}: {fx} / {bk}  (p={mcnemar_p(fx, bk):.3g})")

    print("\n[触发统计]")
    n = len(pairs)
    multi = [pr for pr in pairs if pr["n_seg"] > 1]
    merged = [pr for pr in pairs if pr["n_cluster"][0] < pr["n_seg"]]
    merged1 = [pr for pr in pairs if pr["n_cluster"][1] < pr["n_seg"]]
    blob0 = [pr for pr in pairs if pr["n_blob"][0] > 0]
    blob1 = [pr for pr in pairs if pr["n_blob"][1] > 0]
    rm = [pr for pr in pairs if pr["sor_rm"] > 0]
    dseg = sum(pr["sor_dseg"] for pr in pairs)
    dmax = max((pr["sor_dmax"] for pr in pairs), default=0.0)
    shifted = sorted((pr["sor_dmax"] for pr in pairs if pr["n_seg"] > 0), reverse=True)
    big = sum(1 for s in shifted if s >= 5.0)
    print(f"  多段框 {len(multi)};合并实际并拢的框 不带SOR {len(merged)} / 带SOR {len(merged1)}")
    print(f"  含团状簇的框 不带SOR {len(blob0)} / 带SOR {len(blob1)}")
    print(f"  SOR 剔过点的框 {len(rm)}/{n};单段夹角变动 ≥0.5° 的段 {dseg} 段;"
          f"框内最大夹角变动 ≥5° 的框 {big}")
    print(f"  SOR 单框最大夹角变动 {dmax:.1f}°;变动最大的 10 框: {[round(s, 1) for s in shifted[:10]]}")
    for a, b in (("3d", "merge0"), ("merge0", "full0"), ("3d", "sor"), ("sor", "merge"), ("merge", "full")):
        fx, bk = discordant(pairs, a, b, thresh)
        print(f"  {a:6s} → {b:6s}: 改对 {fx} / 改错 {bk}")

    print("\n[95% Wilson 区间]")
    for row in ROWS_SOR + ("merge0", "full0"):
        c = counts(pairs, row, thresh, extra)
        p, r, f = prf(c)
        pl, ph = wilson(c["tp"], c["tp"] + c["fp"])
        rl, rh = wilson(c["tp"], c["tp"] + c["fn"])
        print(f"  {row:6s} P {p:.3f} [{pl:.3f},{ph:.3f}]  R {r:.3f} [{rl:.3f},{rh:.3f}]  F1 {f:.3f}")

    print("\n[阈值扫描] " + " ".join(f"{t}°" for t in SWEEP))
    for row in ("full0", "full"):
        cells = []
        for t in SWEEP:
            p, r, f = prf(counts(pairs, row, t, extra))
            cells.append(f"{p:.3f}/{r:.3f}/{f:.3f}")
        print(f"  {row:5s} " + " ".join(cells))


def cmd_table(args):
    for path in (args.exp, args.cyl):
        if os.path.exists(path):
            d, pairs = load(path)
            report(DATASETS["exp" if path == args.exp else "cyl"]["name"], d, pairs, args.thresh)
        else:
            print(f"\n(缺 {path},跳过)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--dataset", choices=("exp", "cyl"), required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--thresh", type=float, default=45.0)
    p.add_argument("--elong-min", type=float, default=2.0)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--verify-against", default=None, help="现有结果 JSON,逐框核对 full0 行是否复现")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("table")
    p.add_argument("--exp", default=DATASETS["exp"]["out"])
    p.add_argument("--cyl", default=DATASETS["cyl"]["out"])
    p.add_argument("--thresh", type=float, default=45.0)
    p.set_defaults(func=cmd_table)
    args = ap.parse_args()
    if getattr(args, "out", None) is None and args.cmd == "run":
        args.out = DATASETS[args.dataset]["out"]
        if args.limit:  # 冒烟不覆盖全量产物
            args.out = args.out.replace(".json", "_smoke.json")
    args.func(args)


if __name__ == "__main__":
    main()
