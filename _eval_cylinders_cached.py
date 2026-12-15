# _eval_cylinders_cached.py CylinDeRS val 判定评测(读 cache_cylinders_val 点云缓存,秒级迭代)。
# 两条链同输入对比:
#   pca 链 = 现行 3d_full 语义(split→margin深度带→共线合并→PCA轴,伸长比<2出局,无3D时退2D mask)
#   cyl 链 = 圆柱优先(顶视角→unk 不计入;瓶身中段 RANSAC 圆柱;该簇失败退同款 PCA)
# GT: CylinDeRS_v1_OD_yolo/val/labels,cls 0=fallen 1=standing 2=unknown_orientation。
#     det 框与 GT 按 IoU>=0.5 匹配;cls=2 配对不计入 P/R;未匹配 GT-fallen 记 FN,
#     未匹配 GT-standing 记 TN;未匹配 det 报警记 FP,未报警不计数。
# 输出: eval_work/cylinders_cached_eval.json(逐框记录 + 45/60/70/75 阈值混淆矩阵)
# 运行(项目根, camera env):
#   D:/anaconda/envs/camera/python.exe _eval_cylinders_cached.py --limit 20   # 冒烟
#   D:/anaconda/envs/camera/python.exe _eval_cylinders_cached.py              # 全量

import argparse
import glob
import json
import math
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np

CACHE_DIR = r"F:\project\camera_yolo_v1.3\cache_cylinders_val"
LBL_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\labels"
OUT_PATH = r"F:\project\camera_yolo_v1.3\eval_work\cylinders_cached_eval.json"
THRESHES = (45.0, 60.0, 70.0, 75.0)
CLS_FALLEN, CLS_STANDING, CLS_UNKNOWN = 0, 1, 2


def load_gt(lbl_dir, stem):
    """YOLO HBB 标签 → [(cls, (cx,cy,w,h) 归一化)]。"""
    cands = glob.glob(os.path.join(lbl_dir, stem + ".*"))
    if not cands:
        return []
    out = []
    with open(cands[0], encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) == 5:
                out.append((int(p[0]), tuple(float(v) for v in p[1:])))
    return out


def hbb_poly(cx, cy, w, h, img_w, img_h):
    cx, cy, w, h = cx * img_w, cy * img_h, w * img_w, h * img_h
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)


def det_poly(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


def poly_iou(a, b):
    a = np.ascontiguousarray(a, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    if inter <= 0:
        return 0.0
    area = lambda p: abs(cv2.contourArea(p))
    union = area(a) + area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def merge_clusters(items, axis_par_deg=25.0, align_min=0.75):
    """tipping.merge_collinear_segments 的带法向版:items = [(pts, nrm), ...]。

    判据同源:轴向近平行 且 质心连线沿轴 才合并(防并排双瓶粘连/斜穿噪声)。
    """
    n = len(items)
    if n <= 1:
        return list(items)
    cos_par = math.cos(math.radians(axis_par_deg))
    cents, axes = [], []
    for pts, _ in items:
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        cents.append(c)
        axes.append(vt[0])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            par = abs(float(axes[ri] @ axes[rj]))
            link = cents[rj] - cents[ri]
            norm = float(np.linalg.norm(link))
            align = abs(float(link @ axes[ri])) / max(norm, 1e-9) if norm > 1e-9 else 1.0
            if par >= cos_par and align >= align_min:
                parent[rj] = ri
                ri = find(i)
                mem = [k for k in range(n) if find(k) == ri]
                allp = np.vstack([items[k][0] for k in mem])
                c = allp.mean(axis=0)
                cents[ri] = c
                axes[ri] = np.linalg.svd(allp - c, full_matrices=False)[2][0]
    groups = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(items[k])
    return [(np.vstack([it[0] for it in g]), np.vstack([it[1] for it in g]))
            for g in groups.values()]


def judge_cluster(pts, nrm, gravity, rng, min_inlier):
    """单簇判定:decide_axis(圆柱→轴一致性校验→cap_view→PCA),与 axis_from_map 同规则源。
    永远携带 angle_pca/elong(PCA 链对每个簇——含圆柱成功的簇——公平计账)。
    """
    from verify3d.cylinder import decide_axis, pca_axis

    axis_pca, elong = pca_axis(pts)
    angle_pca = float(np.degrees(np.arccos(min(abs(float(axis_pca @ gravity)), 1.0))))
    base = {"n_pts": int(len(pts)), "angle_pca": angle_pca, "elong": round(elong, 2)}

    axis, mode, info = decide_axis(pts, nrm, gravity, rng, min_inlier=min_inlier)
    if mode == "cap_view":
        return {**base, "mode": "cap_view", "angle": None, "cap_frac": info.get("cap_frac")}
    if mode == "cyl":
        angle = float(np.degrees(np.arccos(min(abs(float(axis @ gravity)), 1.0))))
        return {**base, "mode": "cyl", "angle": angle,
                "radius": round(info["radius"], 4),
                "inlier_ratio": round(info["inlier_ratio"], 3),
                "azimuth": round(info["azimuth_coverage"], 1),
                "consistency": round(info["normal_consistency"], 3),
                "span": round(info["span"], 3)}
    out = {**base, "mode": "pca", "angle": angle_pca}
    if "cyl_rejected" in info:  # 圆柱解被轴一致性规则弃用,保留诊断
        out["cyl_rejected"] = info["cyl_rejected"]
        out["cyl_radius_rejected"] = info["cyl_radius"]
        out["cyl_span_rejected"] = info["cyl_span"]
    return out


def chain_verdict(box, mask, points, valid, nrm_map, gravity, field, rng,
                  elong_min=2.0, margin=0.5, min_inlier=0.35):
    """现行 3d_full 语义 + 圆柱优先,同输入一次算两条链。

    返回 dict:
      pca: {angle, src}            PCA 链获胜角度(src: 3d/2d_mask)
      cyl: {angle, mode, ...诊断}  圆柱链获胜(mode=cyl/pca;angle=None+mode=cap_view → unk)
      n_clusters / n_unk
    """
    from verify3d.tipping import mask_long_axis, split_mask_components

    out = {"pca": {"angle": None, "src": None},
           "cyl": {"angle": None, "mode": None},
           "n_clusters": 0, "n_unk": 0}
    has_mask = mask is not None and bool(mask.sum() >= 10)
    segments = []
    if has_mask:
        for comp in split_mask_components(mask.astype(np.uint8)):
            m = comp.astype(bool) & valid
            if m.sum() < 50:
                continue
            pts = points[m].astype(np.float64)
            nrm = nrm_map[m]
            if len(pts) > 50 and margin is not None:  # 深度带过滤(与 points_in_mask 同式)
                z = pts[:, 2]
                zmed = np.median(z)
                keep = np.abs(z - zmed) < margin * max(zmed, 1e-6)
                pts, nrm = pts[keep], nrm[keep]
            if len(pts) >= 50:
                segments.append((pts, nrm))
    if not segments:
        return out
    clusters = merge_clusters(segments)
    out["n_clusters"] = len(clusters)

    best_pca = best_cyl = None
    for pts, nrm in clusters:
        res = judge_cluster(pts, nrm, gravity, rng, min_inlier)
        # PCA 链:所有簇(含顶视角簇)按伸长比门公平计账
        if res["elong"] >= elong_min and (best_pca is None or res["angle_pca"] > best_pca["angle"]):
            best_pca = {"angle": res["angle_pca"], "src": "3d"}
        if res["mode"] == "cap_view":
            out["n_unk"] += 1
            continue
        if res["mode"] == "cyl":
            if best_cyl is None or res["angle"] > best_cyl["angle"]:
                best_cyl = res
        elif res["elong"] >= elong_min:
            # cyl 链的 PCA 回退簇同样受伸长比门约束(与 PCA 链同规则,防团块随机轴)
            if best_cyl is None or res["angle"] > best_cyl["angle"]:
                best_cyl = res
    if best_pca is not None:
        out["pca"] = {"angle": round(best_pca["angle"], 1), "src": best_pca["src"]}
    if best_cyl is not None:
        out["cyl"] = {k: (round(v, 1) if k == "angle" else v) for k, v in best_cyl.items()
                      if k not in ("angle_pca",)}
        out["cyl"]["angle"] = round(best_cyl["angle"], 1)
    elif out["n_unk"] > 0:
        out["cyl"]["mode"] = "cap_view"  # 全部簇顶视角 → unk,不计入 P/R

    # 共用回退(两链同语义,链间唯一差异=轴估计+unk,对比才隔离变量):
    # 无合格 3D 簇 → 2D mask 轴(3d_full 的 judge_by_mask 回退);无 mask → HBB 长轴哨兵。
    fallback = None
    if field is not None:
        if has_mask:
            axis2 = mask_long_axis(mask.astype(np.uint8))
            if axis2 is not None:
                ys, xs = np.nonzero(mask)
                v = field[:, int(ys.mean()), int(xs.mean())].astype(np.float64)
                nn = float(np.linalg.norm(v))
                if nn > 1e-6:
                    fallback = (float(np.degrees(np.arccos(min(abs(float(axis2 @ (v / nn))), 1.0)))),
                                "2d_mask")
        if fallback is None:
            x1, y1, x2, y2 = box
            dd = np.array([0.0, 1.0]) if (y2 - y1) >= (x2 - x1) else np.array([1.0, 0.0])
            v = field[:, int((y1 + y2) / 2), int((x1 + x2) / 2)].astype(np.float64)
            nn = float(np.linalg.norm(v))
            if nn > 1e-6:
                fallback = (float(np.degrees(np.arccos(min(abs(float(dd @ (v / nn))), 1.0)))),
                            "2d_sentinel")
    if fallback is not None:
        fb_angle, fb_src = round(fallback[0], 1), fallback[1]
        if best_pca is None:
            out["pca"] = {"angle": fb_angle, "src": fb_src}
        if best_cyl is None and out["n_unk"] == 0:
            out["cyl"] = {"angle": fb_angle, "mode": fb_src, "elong": None}
    return out


def load_paramnet_rows(path):
    """_cache_paramnet_gravity.py 的产出: stem → {gravity, plane_available}。"""
    rows = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in rows:
        out[r["stem"]] = {"gravity": np.asarray(r["gravity_paramnet"], np.float64),
                          "plane_available": bool(r["plane_available"])}
    return out


def load_custom_rows(path):
    """任意 stem→重力 行文件(custom 模式)。兼容 gravity / gravity_paramnet / g_gate
    (_train_gravity_gate.py 的融合重力行用 g_gate 字段)。"""
    rows = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in rows:
        g = r.get("gravity") or r.get("gravity_paramnet") or r.get("g_gate")
        if g is None:
            raise KeyError(f"行文件缺少 gravity 字段: {r.get('stem')}")
        out[r["stem"]] = {"gravity": np.asarray(g, np.float64)}
    return out


def build_2d_field(points, valid, gravity):
    """生产 MoGeGravity.build_2d_field 的无状态调用(不加载模型,只借方法本体)。

    换重力来源后二维投影场必须重算,二维回退路径才与三维判定同源。
    """
    from verify3d.gravity import MoGeGravity

    est = object.__new__(MoGeGravity)
    MoGeGravity.build_2d_field(est, points, valid, gravity)
    return est.field


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=CACHE_DIR)
    ap.add_argument("--labels", default=LBL_DIR)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--elong-min", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--min-inlier", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0)
    # 重力来源消融: cached=缓存重力(平面拟合主+ParamNet兜底,论文现行);
    # paramnet=全用透视场先验(二维场由缓存点云按换后的重力重算)。
    # subset=plane_covered 只评平面拟合真正给出重力的图(判据=缓存重力≠ParamNet向量,
    # 不能用缓存 ground_fit_ok——calibrate 失败时不复位,标记粘滞)。
    ap.add_argument("--gravity-source", choices=("cached", "paramnet", "custom"), default="cached")
    ap.add_argument("--paramnet-rows", default=None,
                    help="gravity-source=paramnet 时必填,_cache_paramnet_gravity.py 的产出 JSON")
    ap.add_argument("--gravity-rows", default=None,
                    help="gravity-source=custom 时必填: stem→gravity JSON(如 _train_gravity_gate.py 的融合重力)")
    ap.add_argument("--subset", choices=("all", "plane_covered"), default="all")
    args = ap.parse_args()
    if args.gravity_source == "paramnet" and not args.paramnet_rows:
        ap.error("--gravity-source paramnet 需要 --paramnet-rows")
    if args.gravity_source == "custom" and not args.gravity_rows:
        ap.error("--gravity-source custom 需要 --gravity-rows")
    if args.subset == "plane_covered" and not args.paramnet_rows:
        ap.error("--subset plane_covered 需要 --paramnet-rows(plane_available 判据在其中)")
    # paramnet-rows 在 cached 模式下也加载: subset=plane_covered 需要它的可用性判据
    pn_rows = load_paramnet_rows(args.paramnet_rows) if args.paramnet_rows else None
    custom_rows = load_custom_rows(args.gravity_rows) if args.gravity_source == "custom" else None

    from verify3d.cylinder import point_map_normals

    files = sorted(glob.glob(os.path.join(args.cache, "*.npz")))
    if args.limit:
        files = files[: args.limit]
    print(f"缓存 {len(files)} 张 → 评测")

    stats = {}
    for chain in ("pca", "cyl"):
        for t in THRESHES:
            stats[(chain, t)] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    n_unk = {"total": 0, "fallen": 0}
    per_image = []
    n_skipped = 0
    t0 = time.time()

    for fi, fpath in enumerate(files):
        d = np.load(fpath, allow_pickle=False)
        n_boxes = int(d["n_boxes"])
        stem = str(d["stem"])
        pn_row = None
        if pn_rows is not None:
            if stem not in pn_rows:
                raise KeyError(f"stem {stem} 不在 {args.paramnet_rows} 里,拒绝静默回退")
            pn_row = pn_rows[stem]
            if args.subset == "plane_covered" and not pn_row["plane_available"]:
                n_skipped += 1
                continue
        if n_boxes == 0:
            # 无检出图:GT 框全部按未匹配计,否则分母丢掉无检出图上的 GT(曾致 4862 被算成 4813)
            for c, _ in load_gt(args.labels, stem):
                for t in THRESHES:
                    for chain in ("pca", "cyl"):
                        s = stats[(chain, t)]
                        if c == CLS_FALLEN:
                            s["fn"] += 1
                        elif c == CLS_STANDING:
                            s["tn"] += 1
            continue
        stem = str(d["stem"])
        points = d["points"].astype(np.float32)
        valid = d["valid"].astype(bool)
        gravity = d["gravity3d"].astype(np.float64)
        field = d["field"].astype(np.float32) if "field" in d.files else None
        if args.gravity_source == "paramnet" and pn_row is not None:
            # 换重力后二维场必须重算,回退路径才与三维同源。
            # 注意 cached+plane_covered 组合 pn_row 仅为可用性判据而加载,不换重力。
            gravity = pn_row["gravity"]
            field = build_2d_field(points, valid, gravity)
        elif args.gravity_source == "custom":
            if stem not in custom_rows:
                raise KeyError(f"stem {stem} 不在 {args.gravity_rows} 里,拒绝静默回退")
            gravity = custom_rows[stem]["gravity"]
            field = build_2d_field(points, valid, gravity)
        H, W = valid.shape
        nrm_map, _ = point_map_normals(points, valid, step=2)
        rng = np.random.default_rng(0)

        gts = [(c, hbb_poly(cx, cy, w, h, W, H))
               for c, (cx, cy, w, h) in load_gt(args.labels, stem)]
        det_polys = [det_poly(tuple(np.asarray(d[f"box_{k}"]).tolist()))
                     for k in range(n_boxes)]

        results = []
        for k in range(n_boxes):
            box = tuple(np.asarray(d[f"box_{k}"]).tolist())
            mask = d[f"mask_{k}"] if f"mask_{k}" in d.files else None
            if mask is not None:
                mask = np.asarray(mask).astype(bool)
                if mask.shape != valid.shape:
                    mask = cv2.resize(mask.astype(np.uint8), (W, H),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
            results.append(chain_verdict(box, mask, points, valid, nrm_map, gravity,
                                         field, rng, args.elong_min, args.margin,
                                         args.min_inlier))

        img_rec = {"stem": stem, "pairs": []}
        used_gt = set()
        for k, res in enumerate(results):
            best_iou, best_j = 0.0, -1
            for j, (_, gpoly) in enumerate(gts):
                if j in used_gt:
                    continue
                iou = poly_iou(det_polys[k], gpoly)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            matched = best_j >= 0 and best_iou >= 0.5
            if matched:
                used_gt.add(best_j)
            gt_cls = gts[best_j][0] if matched else None
            rec = {"k": k, "iou": round(best_iou, 3) if best_j >= 0 else 0.0,
                   "gt_cls": gt_cls,
                   "pca_angle": res["pca"]["angle"], "pca_src": res["pca"]["src"],
                   "cyl_angle": res["cyl"].get("angle"), "cyl_mode": res["cyl"].get("mode"),
                   "cyl_radius": res["cyl"].get("radius"),
                   "cyl_inl": res["cyl"].get("inlier_ratio"),
                   "cyl_az": res["cyl"].get("azimuth"),
                   "cyl_cons": res["cyl"].get("consistency"),
                   "cyl_span": res["cyl"].get("span"),
                   "cyl_rej": res["cyl"].get("cyl_rejected"),
                   "elong": res["cyl"].get("elong"),
                   "n_clusters": res["n_clusters"], "n_unk": res["n_unk"]}
            img_rec["pairs"].append(rec)

            is_unk = (res["cyl"]["mode"] == "cap_view" and res["cyl"]["angle"] is None)
            if is_unk:
                n_unk["total"] += 1
                if gt_cls == CLS_FALLEN:
                    n_unk["fallen"] += 1
            for chain, angle in (("pca", res["pca"]["angle"]),
                                 ("cyl", res["cyl"].get("angle") if not is_unk else None)):
                for t in THRESHES:
                    if chain == "cyl" and is_unk:
                        continue  # unk 不计入 P/R
                    v = (angle > t) if angle is not None else False  # 无判定=未报警
                    s = stats[(chain, t)]
                    if gt_cls == CLS_FALLEN:
                        s["tp" if v else "fn"] += 1
                    elif gt_cls == CLS_STANDING:
                        s["fp" if v else "tn"] += 1
                    elif gt_cls == CLS_UNKNOWN:
                        pass  # unknown GT 不计入
                    elif v:  # 未匹配 det 报警 → FP
                        s["fp"] += 1
        for j, (c, _) in enumerate(gts):
            if j in used_gt:
                continue
            if c == CLS_FALLEN:
                for t in THRESHES:
                    stats[("pca", t)]["fn"] += 1
                    stats[("cyl", t)]["fn"] += 1
            elif c == CLS_STANDING:
                for t in THRESHES:
                    stats[("pca", t)]["tn"] += 1
                    stats[("cyl", t)]["tn"] += 1
        per_image.append(img_rec)

        if (fi + 1) % 50 == 0 or fi == len(files) - 1:
            el = time.time() - t0
            eta = el / (fi + 1) * (len(files) - fi - 1)
            print(f"[{fi + 1}/{len(files)}] 已用 {el / 60:.1f}min 预计剩余 {eta / 60:.1f}min")

    summary = {}
    for (chain, t), s in stats.items():
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        summary[f"{chain}_{int(t)}"] = {**s, "precision": round(p, 4),
                                        "recall": round(r, 4), "f1": round(f1, 4)}
    out = {"n_images": len(files) - n_skipped, "n_skipped": n_skipped,
           "gravity_source": args.gravity_source, "subset": args.subset,
           "elong_min": args.elong_min, "margin": args.margin,
           "min_inlier": args.min_inlier, "summary": summary, "unk": n_unk,
           "elapsed_s": round(time.time() - t0, 1), "per_image": per_image}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n[对比] (倒伏为正类; pca=现行3d_full语义, cyl=圆柱优先, unk不计入)")
    print(f"重力来源={args.gravity_source} 子集={args.subset} "
          f"评图 {len(files) - n_skipped}/{len(files)} (跳过 {n_skipped})")
    print(f"{'chain':6s} " + " ".join(f"t={int(t):<4d}" for t in THRESHES) + "   (P/R/F1)")
    for chain in ("pca", "cyl"):
        cells = []
        for t in THRESHES:
            s = summary[f"{chain}_{int(t)}"]
            cells.append(f"{s['precision']:.3f}/{s['recall']:.3f}/{s['f1']:.3f}")
        print(f"{chain:6s} " + " ".join(f"{c:>16s}" for c in cells))
    print(f"unk(顶视角): {n_unk['total']} 框(gt-fallen {n_unk['fallen']}) → {args.out}")


if __name__ == "__main__":
    main()
