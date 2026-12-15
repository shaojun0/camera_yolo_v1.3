# _viz_fallen_gt.py GT 口径倒伏框可视化:判定链复算 + 标注图输出,看误判原因。
# 每个倒伏 GT 框一张图:GT框(红) + SAM3 mask轮廓(品红) + 各簇细轴/获胜簇粗轴
# (橙=PCA轴,青=圆柱轴) + 绿色重力箭头 + 角度读数面板。
# 文件名前缀 = pca链判定_cyl链判定(TP/FN/UNK),如 FN_UNK__xxx.jpg = pca漏判且cyl弃权。
# 运行(项目根, camera env, 读 GT 缓存):
#   D:/anaconda/envs/camera/python.exe _viz_fallen_gt.py [--limit N] [--out DIR]

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, ".")

import cv2
import numpy as np

CACHE = r"F:\project\camera_yolo_v1.3\cache_cylinders_val_gt"
IMG_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\images"
LBL_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\CylinDeRS_v1_OD_yolo\val\labels"
OUT_DIR = r"F:\project\camera_yolo_v1.3\eval_work\viz_fallen_gt"


def chain_and_axes(box, mask, points, valid, nrm_map, gravity, field, rng,
                   elong_min=2.0, margin=0.5, min_inlier=0.35):
    """复算判定链(与 _eval_cylinders_cached 同语义),额外返回各簇轴与获胜簇信息。"""
    from _eval_cylinders_cached import judge_cluster, merge_clusters
    from verify3d.tipping import mask_long_axis, split_mask_components

    out = {"pca_angle": None, "pca_src": None, "cyl_angle": None, "cyl_mode": None,
           "cyl_diag": {}, "clusters": [], "winner": None}
    has_mask = mask is not None and bool(mask.sum() >= 10)
    segments = []
    if has_mask:
        for comp in split_mask_components(mask.astype(np.uint8)):
            m = comp.astype(bool) & valid
            if m.sum() < 50:
                continue
            pts = points[m].astype(np.float64)
            nrm = nrm_map[m]
            if len(pts) > 50 and margin is not None:
                z = pts[:, 2]
                zmed = np.median(z)
                keep = np.abs(z - zmed) < margin * max(zmed, 1e-6)
                pts, nrm = pts[keep], nrm[keep]
            if len(pts) >= 50:
                segments.append((pts, nrm))
    if not segments:
        return out
    clusters = merge_clusters(segments)
    best_pca = best_cyl = None
    for pts, nrm in clusters:
        res = judge_cluster(pts, nrm, gravity, rng, min_inlier)
        # 轴投影需要簇点与轴向量
        from verify3d.cylinder import pca_axis
        axis_pca, _ = pca_axis(pts)
        entry = {"pts": pts, "axis_pca": axis_pca,
                 "axis_win": None, "mode": res["mode"], "res": res}
        if res["mode"] == "cyl":
            entry["axis_win"] = None  # 占位,下方用 res 里的角度重建?轴向量没存——用 PCA 轴近似画
        #PCA 链计账
        if res["elong"] >= elong_min and (best_pca is None or res["angle_pca"] > best_pca["res"]["angle_pca"]):
            best_pca = entry
        if res["mode"] == "cap_view":
            out["clusters"].append(entry)
            continue
        if best_cyl is None or res["angle"] > (best_cyl["res"]["angle"] if best_cyl else -1):
            best_cyl = entry
        out["clusters"].append(entry)
    if best_pca is not None:
        out["pca_angle"] = round(best_pca["res"]["angle_pca"], 1)
        out["pca_src"] = "3d"
        out["winner"] = best_pca
    if best_cyl is not None:
        out["cyl_angle"] = round(best_cyl["res"]["angle"], 1)
        out["cyl_mode"] = best_cyl["mode"]
        out["cyl_diag"] = {k: v for k, v in best_cyl["res"].items()
                           if k in ("radius", "inlier_ratio", "azimuth", "consistency",
                                    "span", "elong", "cyl_rejected")}
        if best_cyl["mode"] == "cyl":
            # 圆柱轴:重取一次(裁决函数返回轴,这里为画图保真重新拟合一次代价高;
            # 改为信任 judge_cluster 内部——但轴未透出,此处用 PCA 轴与圆柱轴夹角小则近似)
            pass
    if best_pca is None and best_cyl is None and has_mask and field is not None:
        axis2 = mask_long_axis(mask.astype(np.uint8))
        if axis2 is not None:
            ys, xs = np.nonzero(mask)
            v = field[:, int(ys.mean()), int(xs.mean())].astype(np.float64)
            nn = float(np.linalg.norm(v))
            if nn > 1e-6:
                out["pca_angle"] = round(float(np.degrees(np.arccos(min(abs(float(axis2 @ (v / nn))), 1.0)))), 1)
                out["pca_src"] = "2d_mask"
    out["winner"] = best_cyl if best_cyl is not None else best_pca
    return out


def draw(frame, box, mask, res, gravity3d, focal, cx, cy, tag):
    x1, y1, x2, y2 = (int(v) for v in box)
    vis = frame.copy()
    # 主框色 = pca 链(现行方法)判定:红=判倒伏,绿=判站立
    pca_tipped = res["pca_angle"] is not None and res["pca_angle"] > 45
    main_col = (0, 0, 255) if pca_tipped else (0, 255, 0)
    cv2.rectangle(vis, (x1, y1), (x2, y2), main_col, 2)
    # 圆柱链结论与 pca 不一致时画细内框:青=圆柱判倒伏,蓝=圆柱判站立,黄=圆柱弃权
    cyl_unk = res["cyl_mode"] == "cap_view" and res["cyl_angle"] is None
    cyl_tipped = (not cyl_unk) and res["cyl_angle"] is not None and res["cyl_angle"] > 45
    cyl_standing = (not cyl_unk) and (res["cyl_angle"] is None or not cyl_tipped)
    if cyl_unk:
        cv2.rectangle(vis, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (0, 255, 255), 1)
    elif cyl_tipped != pca_tipped:
        inner = (255, 255, 0) if cyl_tipped else (255, 0, 0)  # 青/蓝(BGR)
        cv2.rectangle(vis, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), inner, 1)
    if mask is not None and mask.any():
        m = mask.astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 0, 255), 2)

    def proj(P):
        P = np.asarray(P, np.float64)
        Z = np.clip(P[..., 2], 1e-6, None)
        return np.stack((focal * P[..., 0] / Z + cx, focal * P[..., 1] / Z + cy), axis=-1)

    win = res.get("winner")
    if win is not None:
        pts = win["pts"]
        c = pts.mean(axis=0)
        # 获胜簇粗轴(青=圆柱,橙=PCA)
        ax = win.get("axis_cyl")
        col = (255, 255, 0)
        if ax is None:
            ax = win["axis_pca"]
            col = (0, 165, 255)
        t = pts @ ax
        L = float(np.percentile(t, 98) - np.percentile(t, 2)) / 2 + 1e-6
        q1, q2 = proj(c - ax * L), proj(c + ax * L)
        cv2.line(vis, (int(q1[0]), int(q1[1])), (int(q2[0]), int(q2[1])), col, 2)
        # 重力箭头(绿)
        g = np.asarray(gravity3d, np.float64)
        gp1, gp2 = proj(c), proj(c + g * 0.3)
        cv2.arrowedLine(vis, (int(gp1[0]), int(gp1[1])), (int(gp2[0]), int(gp2[1])),
                        (0, 255, 0), 2, tipLength=0.08)
    lines = [f"GT:fallen {tag}",
             f"pca:{res['pca_angle']}({res['pca_src']})",
             f"cyl:{res['cyl_angle']}({res['cyl_mode']})"]
    if res["cyl_diag"]:
        dg = res["cyl_diag"]
        lines.append(f"r:{dg.get('radius')} az:{dg.get('azimuth')} cons:{dg.get('consistency')}")
        lines.append(f"span:{dg.get('span')} elong:{dg.get('elong')}")
        if dg.get("cyl_rejected"):
            lines.append(f"rej:{dg['cyl_rejected']}")
    for i, s in enumerate(lines):
        cv2.putText(vis, s, (x1, max(14, y1 - 34 + i * 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, s, (x1, max(14, y1 - 34 + i * 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--images", default=IMG_DIR)
    ap.add_argument("--labels", default=LBL_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stems", default="", help="逗号分隔的 stem 列表,只处理这些图(调试用)")
    args = ap.parse_args()

    from verify3d.cylinder import point_map_normals, pca_axis, decide_axis  # noqa: F401

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.cache, "*.npz")))
    if args.stems:
        want = set(args.stems.split(","))
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in want]
    elif args.limit:
        files = files[: args.limit]
    print(f"缓存 {len(files)} 张,筛含倒伏框的图 → {args.out}")

    t0 = time.time()
    n_drawn = 0
    for fi, fpath in enumerate(files):
        d = np.load(fpath, allow_pickle=False)
        n_boxes = int(d["n_boxes"])
        stem = str(d["stem"])
        clss = [int(d[f"cls_{k}"]) for k in range(n_boxes)]
        if 0 not in clss:
            continue

        img_path = os.path.join(args.images, stem + ".jpg")
        if not os.path.exists(img_path):
            cands = [p for p in glob.glob(os.path.join(args.images, "*"))
                     if os.path.splitext(os.path.basename(p))[0] == stem]
            img_path = cands[0] if cands else None
        frame = cv2.imread(img_path) if img_path else None
        if frame is None:
            print(f"[跳过] 读不到原图: {stem}")
            continue
        points = d["points"].astype(np.float32)
        valid = d["valid"].astype(bool)
        gravity = d["gravity3d"].astype(np.float64)
        field = d["field"].astype(np.float32) if "field" in d.files else None
        focal = float(d["focal"]) if float(d["focal"]) > 0 else None
        cx, cy = (float(d["cx_cy"][0]), float(d["cx_cy"][1])) if focal else (0.0, 0.0)
        nrm_map, _ = point_map_normals(points, valid, step=2)
        rng = np.random.default_rng(0)

        for k in range(n_boxes):
            if clss[k] != 0:
                continue
            box = tuple(np.asarray(d[f"box_{k}"]).tolist())
            mask = np.asarray(d[f"mask_{k}"]).astype(bool) if f"mask_{k}" in d.files else None
            res = {"pca_angle": None, "pca_src": None, "cyl_angle": None, "cyl_mode": None,
                   "cyl_diag": {}, "winner": None}
            # 判定(与评测同语义) + 每簇轴
            entries = []
            from verify3d.tipping import split_mask_components
            from _eval_cylinders_cached import merge_clusters
            segments = []
            if mask is not None and mask.sum() >= 10:
                for comp in split_mask_components(mask.astype(np.uint8)):
                    m = comp.astype(bool) & valid
                    if m.sum() < 50:
                        continue
                    pts = points[m].astype(np.float64)
                    nrm = nrm_map[m]
                    z = pts[:, 2]
                    zmed = np.median(z)
                    keep = np.abs(z - zmed) < 0.5 * max(zmed, 1e-6)
                    pts, nrm = pts[keep], nrm[keep]
                    if len(pts) >= 50:
                        segments.append((pts, nrm))
            clusters = merge_clusters(segments) if segments else []
            best_pca = best_cyl = None
            for pts, nrm in clusters:
                axis_pca, elong = pca_axis(pts)
                angle_pca = float(np.degrees(np.arccos(min(abs(float(axis_pca @ gravity)), 1.0))))
                axis, mode, info = decide_axis(pts, nrm, gravity, np.random.default_rng(0))
                entry = {"pts": pts, "axis_pca": axis_pca,
                         "axis_cyl": axis if mode == "cyl" else None,
                         "mode": mode, "angle_pca": angle_pca, "elong": elong, "info": info,
                         "angle": (float(np.degrees(np.arccos(min(abs(float(axis @ gravity)), 1.0))))
                                   if axis is not None else None)}
                entries.append(entry)
                if elong >= 2.0 and (best_pca is None or angle_pca > best_pca["angle_pca"]):
                    best_pca = entry
                if mode == "cap_view":
                    continue
                if best_cyl is None or (entry["angle"] or -1) > (best_cyl["angle"] or -1):
                    best_cyl = entry
            if best_pca is not None:
                res["pca_angle"] = round(best_pca["angle_pca"], 1)
                res["pca_src"] = "3d"
            elif mask is not None and mask.sum() >= 10 and field is not None:
                from verify3d.tipping import mask_long_axis
                axis2 = mask_long_axis(mask.astype(np.uint8))
                if axis2 is not None:
                    ys, xs = np.nonzero(mask)
                    v = field[:, int(ys.mean()), int(xs.mean())].astype(np.float64)
                    nn = float(np.linalg.norm(v))
                    if nn > 1e-6:
                        res["pca_angle"] = round(float(np.degrees(
                            np.arccos(min(abs(float(axis2 @ (v / nn))), 1.0)))), 1)
                        res["pca_src"] = "2d_mask"
            if best_cyl is not None:
                if best_cyl["mode"] == "cap_view":
                    res["cyl_mode"] = "cap_view"
                else:
                    res["cyl_angle"] = round(best_cyl["angle"], 1) if best_cyl["angle"] is not None else None
                    res["cyl_mode"] = best_cyl["mode"]
                    if best_cyl["mode"] == "cyl":
                        res["cyl_diag"] = {k2: best_cyl["info"].get(k2)
                                           for k2 in ("radius", "inlier_ratio", "azimuth",
                                                      "consistency", "span", "elong")}
                    elif best_cyl["mode"] == "pca" and "cyl_rejected" in best_cyl["info"]:
                        res["cyl_diag"] = {"cyl_rejected": best_cyl["info"]["cyl_rejected"],
                                           "elong": best_cyl["info"].get("elong")}
            elif entries and all(e["mode"] == "cap_view" for e in entries):
                res["cyl_mode"] = "cap_view"
            # 画图用的获胜簇:圆柱链优先(含其 pca 回退),否则 PCA 链的 3D 簇
            res["winner"] = best_cyl if (best_cyl is not None and best_cyl["mode"] != "cap_view") else best_pca

            verdict = lambda chain: ("UNK" if (chain == "cyl" and res["cyl_mode"] == "cap_view"
                                               and res["cyl_angle"] is None)
                                     else ("TP" if (res[f"{chain}_angle"] or 0) > 45 else "FN"))
            tag = f"{verdict('pca')}_{verdict('cyl')}"
            vis = draw(frame, box, mask, res, gravity, focal, cx, cy, tag)
            out_path = os.path.join(args.out, f"{tag}__{stem}_k{k}.jpg")
            cv2.imwrite(out_path, vis)
            n_drawn += 1

        if (fi + 1) % 20 == 0:
            print(f"[{fi + 1}/{len(files)}] 已画 {n_drawn} 框, {time.time() - t0:.0f}s")

    print(f"\n完成: {n_drawn} 个倒伏框 → {args.out}  耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
