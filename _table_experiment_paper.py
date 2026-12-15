# _table_experiment_paper.py — 汇总 experiment 数据集(GT 口径)三方对比:论文 ResNet101 vs pca 链 vs cyl 链。
# 读两个评测 JSON,输出论文同款混淆矩阵 + 可直接粘贴论文的 Markdown 对比表。
# 用法: D:/anaconda/envs/camera/python.exe _table_experiment_paper.py

import json
import os

import numpy as np

GEO_JSON = r"F:\project\camera_yolo_v1.3\eval_work\experiment_eval_gt.json"
RES_JSON = r"F:\project\camera_yolo_v1.3\eval_work\resnet_experiment_eval.json"


def geo_confusion(pairs, chain, t):
    """几何链混淆矩阵(t 阈值,cyl 链 cap_view 计未知)。"""
    m = {"站立": {"站立": 0, "倒伏": 0, "未知": 0}, "倒伏": {"站立": 0, "倒伏": 0, "未知": 0}}
    for pr in pairs:
        gt = pr["gt_cls"]
        if gt is None:
            continue
        row = "倒伏" if gt == 0 else "站立"
        if chain == "cyl" and pr.get("cyl_mode") == "cap_view" and pr["cyl_angle"] is None:
            m[row]["未知"] += 1
            continue
        ang = pr[f"{chain}_angle"]
        m[row]["倒伏" if (ang is not None and ang > t) else "站立"] += 1
    return m


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def paper_matrix(name, m):
    print(f"\n【{name}】(倒伏为正类)")
    print(f"{'真实\\预测':10s}{'站立':>16s}{'倒伏':>16s}{'未知':>10s}{'合计':>8s}{'召回':>9s}")
    for row in ("站立", "倒伏"):
        c = m[row]
        tot = sum(c.values())
        print(f"{row:12s}{c['站立']:>9d}({c['站立']/tot:.1%}){c['倒伏']:>9d}({c['倒伏']/tot:.1%})"
              f"{c['未知']:>8d}{tot:>8d}{c[row]/tot:>9.1%}")
    tp, fp, fn = m["倒伏"]["倒伏"], m["站立"]["倒伏"], m["倒伏"]["站立"]
    p, r, f1 = prf(tp, fp, fn)
    print(f"  → P={p:.3f} R={r:.3f} F1={f1:.3f}")
    return {"P": p, "R": r, "F1": f1, "recall_fallen": m["倒伏"]["倒伏"] / sum(m["倒伏"].values()),
            "fp_rate_standing": m["站立"]["倒伏"] / sum(m["站立"].values())}


def main():
    geo = json.load(open(GEO_JSON, encoding="utf-8"))
    res = json.load(open(RES_JSON, encoding="utf-8"))
    pairs = [pr for img in geo["per_image"] for pr in img["pairs"]]

    rows = []
    rows.append(("论文 ResNet101(GT裁图)", paper_matrix("论文 ResNet101(GT裁图,无阈值)",
                 {"站立": res["confusion"]["站立"], "倒伏": res["confusion"]["倒伏"]})))
    for chain, t in (("pca", 45.0), ("cyl", 45.0), ("pca", 70.0), ("cyl", 70.0)):
        name = f"3D 几何链({'PCA轴' if chain=='pca' else '圆柱轴'}) @{int(t)}°"
        rows.append((name, paper_matrix(name, geo_confusion(pairs, chain, t))))

    print("\n=== 论文对比表(Markdown,可直接粘贴) ===\n")
    print(f"| 方法 | 倒伏召回 | 倒伏精度 | F1 | 站立误报率 |")
    print(f"|---|---|---|---|---|")
    for name, s in rows:
        print(f"| {name} | {s['recall_fallen']:.1%} | {s['P']:.1%} | {s['F1']:.3f} | {s['fp_rate_standing']:.1%} |")
    print(f"\n数据集: experiment 域内实拍(GT 框口径, fallen {geo['summary']['pca_45']['tp']+geo['summary']['pca_45']['fn']} / "
          f"standing {geo['summary']['pca_45']['fp']+geo['summary']['pca_45']['tn']}, 无未知类); "
          f"几何链=SAM3+MoGe+PCA/圆柱零训练; ResNet=论文有监督基线")


if __name__ == "__main__":
    main()
