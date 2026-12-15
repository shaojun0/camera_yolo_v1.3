# _table_paper_main.py — 论文改稿统一出数脚本(只读结果 JSON,秒级)。
# 输出四块:
#   [1] 表3素材: 域内阈值敏感性(pca 链 45/60/70/75)
#   [2] 表4素材: 域内对比(本文方法 pca@45 vs ResNet101 RGB 公平跑法)
#   [3] 表5素材: 公开集 CylinDeRS val 对比(本文方法文献口径 vs 文献报告矩阵) + 复现说明数字
#   [4] 表5分析素材: 本文方法误报按三类机理归并(二维回退/端面俯拍/掩码粘连水平伸长)
# 口径: fallen 为正类; FN=倒伏判站立+判未知; FP=站立判倒伏+未知GT判倒伏(文献[3]正文矩阵口径)。
# 运行: D:/anaconda/envs/camera/python.exe _table_paper_main.py

import json
import os

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
GEO_EXP = os.path.join(BASE, "eval_work", "experiment_eval_gt.json")
GEO_CYL = os.path.join(BASE, "eval_work", "cylinders_cached_eval_gt.json")
RES_EXP_RGB = os.path.join(BASE, "eval_work", "resnet_experiment_eval_rgb.json")
RES_VAL_BGR = os.path.join(BASE, "eval_work", "resnet_cylinders_val_eval.json")
RES_VAL_RGB = os.path.join(BASE, "eval_work", "resnet_cylinders_val_eval_rgb.json")

# 文献[3](Sensors 2025,25(4):1016) 正文姿态混淆矩阵(val 划分,行=真值 站立/倒伏/未知)
LIT_MATRIX = {"站立": (4275, 176, 46), "倒伏": (89, 158, 3), "未知": (71, 7, 37)}


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def row(name, tp, fp, fn):
    p, r, f1 = prf(tp, fp, fn)
    print(f"| {name} | {p:.3f} | {r:.3f} | {f1:.3f} | {tp}, {fp}, {fn} |")
    return p, r, f1


def main():
    geo_exp = json.load(open(GEO_EXP, encoding="utf-8"))
    geo_cyl = json.load(open(GEO_CYL, encoding="utf-8"))
    res_exp = json.load(open(RES_EXP_RGB, encoding="utf-8"))
    res_val_bgr = json.load(open(RES_VAL_BGR, encoding="utf-8"))
    res_val_rgb = json.load(open(RES_VAL_RGB, encoding="utf-8"))
    exp_pairs = [pr for img in geo_exp["per_image"] for pr in img["pairs"]]
    cyl_pairs = [pr for img in geo_cyl["per_image"] for pr in img["pairs"]]

    print("=== [1] 表3素材: 域内阈值敏感性(pca 链, 1517 框) ===")
    print("| 阈值 | 45° | 60° | 70° | 75° |")
    print("|---|---|---|---|---|")
    for metric in ("precision", "recall", "f1"):
        cells = " | ".join(f"{geo_exp['summary'][f'pca_{t}'][metric]:.3f}"
                           for t in (45, 60, 70, 75))
        print(f"| {metric.upper()} | {cells} |")

    print("\n=== [2] 表4素材: 域内对比(944 图 1517 框, GT 框口径) ===")
    print("| 方法 | P | R | F1 | tp, fp, fn |")
    print("|---|---|---|---|---|")
    s = geo_exp["summary"]["pca_45"]
    row("本文方法(阈值 45°)", s["tp"], s["fp"], s["fn"])
    row("ResNet101 姿态分类[3](RGB)", res_exp["tp"], res_exp["fp"], res_exp["fn"])

    print("\n=== [3] 表5素材: 公开集 CylinDeRS val(1434 图 4862 框) ===")
    print("| 方法 | P | R | F1 | tp, fp, fn |")
    print("|---|---|---|---|---|")
    # 本文方法按文献口径: FP=站立判倒伏+未知GT判倒伏; FN=倒伏判站立+判未知
    tp = fp = fn = 0
    unk_gt_pred_fallen = 0
    for pr in cyl_pairs:
        g, a = pr["gt_cls"], pr["pca_angle"]
        v = a is not None and a > 45
        if g == 0:
            tp, fn = tp + v, fn + (not v)
        elif g == 1:
            fp += v
        elif g == 2 and v:
            unk_gt_pred_fallen += 1
            fp += 1
    row("本文方法(阈值 45°)", tp, fp, fn)
    lt_tp = LIT_MATRIX["倒伏"][1]
    lt_fn = LIT_MATRIX["倒伏"][0] + LIT_MATRIX["倒伏"][2]
    lt_fp = LIT_MATRIX["站立"][1] + LIT_MATRIX["未知"][1]
    row("ResNet101 姿态分类[3](文献报告值)", lt_tp, lt_fp, lt_fn)
    print(f"其中未知GT被判倒伏(计入本文方法FP): {unk_gt_pred_fallen}")
    for tag, rj in ("BGR(复刻其发布脚本)", res_val_bgr), ("RGB(公平跑法)", res_val_rgb):
        acc = (rj["confusion"]["站立"]["站立"] + rj["confusion"]["倒伏"]["倒伏"]
               + rj["confusion"]["未知"]["未知"]) / rj["n_boxes"]
        print(f"复现说明素材 {tag}: 总准确率 {acc:.1%}(文献表4为94.4%), "
              f"倒伏召回 {rj['R']:.3f}, tp,fp,fn={rj['tp']},{rj['fp']},{rj['fn']}")

    print("\n=== [4] 表5分析素材: 本文方法误报三类机理归并(站立GT误报 %d 个) ===" % (fp - unk_gt_pred_fallen))
    cat = {"二维回退": 0, "端面俯拍": 0, "掩码粘连水平伸长点云": 0}
    for pr in cyl_pairs:
        if pr["gt_cls"] != 1 or not (pr["pca_angle"] is not None and pr["pca_angle"] > 45):
            continue
        if pr["pca_src"] != "3d":
            cat["二维回退"] += 1
        elif pr["cyl_mode"] == "cap_view":
            cat["端面俯拍"] += 1
        else:
            cat["掩码粘连水平伸长点云"] += 1
    tot_cat = sum(cat.values())
    for k, v in cat.items():
        print(f"{k}: {v} ({v / tot_cat:.0%})")
    print(f"合计 {tot_cat}")
    # 归并类目的形态佐证(粘连类: 簇数/伸长比/角度分布)
    sticky = [pr for pr in cyl_pairs
              if pr["gt_cls"] == 1 and pr["pca_angle"] is not None and pr["pca_angle"] > 45
              and pr["pca_src"] == "3d" and pr["cyl_mode"] != "cap_view"]
    elong = [pr["elong"] for pr in sticky if pr["elong"]]
    ang = [pr["pca_angle"] for pr in sticky]
    multi = sum(1 for pr in sticky if pr["n_clusters"] > 1)
    print(f"粘连类形态: 伸长比中位 {np.median(elong):.1f}, 角度中位 {np.median(ang):.0f}°, "
          f"75°以上占 {sum(1 for a in ang if a >= 75) / len(ang):.0%}, 多簇占 {multi / len(sticky):.0%}")


if __name__ == "__main__":
    main()
