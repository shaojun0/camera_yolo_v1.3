# _table_cached_eval.py 读 _eval_cylinders_cached.py 的产出 JSON,打印论文同款混淆矩阵表格。
# 用法: D:/anaconda/envs/camera/python.exe _table_cached_eval.py [json路径]

import json
import sys

import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else r"F:\project\camera_yolo_v1.3\eval_work\cylinders_cached_eval.json"
d = json.load(open(PATH, encoding="utf-8"))
pairs = [pr for img in d["per_image"] for pr in img["pairs"]]
S = d["summary"]
gt_fallen_total = S["pca_45"]["tp"] + S["pca_45"]["fn"]
gt_stand_total = S["pca_45"]["fp"] + S["pca_45"]["tn"]


def table(chain, t):
    m = {"站立": {"站立": 0, "倒伏": 0, "未知": 0},
         "倒伏": {"站立": 0, "倒伏": 0, "未知": 0},
         "未知GT": {"站立": 0, "倒伏": 0, "未知": 0}}
    for pr in pairs:
        gt = pr["gt_cls"]
        if gt is None:
            continue
        row = {1: "站立", 0: "倒伏", 2: "未知GT"}[gt]
        if chain == "cyl" and pr.get("cyl_mode") == "cap_view" and pr["cyl_angle"] is None:
            m[row]["未知"] += 1
            continue
        ang = pr["pca_angle"] if chain == "pca" else pr["cyl_angle"]
        m[row]["倒伏" if (ang is not None and ang > t) else "站立"] += 1
    miss = {1: gt_stand_total - sum(m["站立"].values()), 0: gt_fallen_total - sum(m["倒伏"].values())}
    print(f"\n【{chain} 链 @ {int(t)}°】(预测类别;未检出=检测器没找到的GT框)")
    print(f"{'真实\\预测':10s}{'站立':>16s}{'倒伏':>16s}{'未知':>10s}{'未检出':>10s}{'合计':>9s}{'召回':>9s}")
    for row, key in (("站立", 1), ("倒伏", 0), ("未知GT", 2)):
        c = m[row]
        tot = sum(c.values())
        if tot == 0:
            print(f"{row:12s}{'—':>16s}{'—':>16s}{'—':>8s}{0:>10d}{0:>9d}  (该类无样本)")
            continue
        diag = c[row] if row != "未知GT" else c["未知"]
        rec = f"{diag / tot:.1%}" if tot else "—"
        print(f"{row:12s}{c['站立']:>9d}({c['站立']/tot:.0%}){c['倒伏']:>9d}({c['倒伏']/tot:.0%})"
              f"{c['未知']:>8d}{miss.get(key, 0):>10d}{tot:>9d}{rec:>9s}")
    pred_fal = m["站立"]["倒伏"] + m["倒伏"]["倒伏"] + m["未知GT"]["倒伏"]
    prec = m["倒伏"]["倒伏"] / max(pred_fal, 1)
    rec_f = m["倒伏"]["倒伏"] / max(gt_fallen_total, 1)
    print(f"  → 倒伏精度 {prec:.3f} 倒伏召回(含未检出分母) {rec_f:.3f}")


for chain, t in (("pca", 45.0), ("cyl", 45.0), ("pca", 70.0), ("cyl", 70.0)):
    table(chain, t)

print("\nfallen为正类 P/R/F1:")
for k, s in S.items():
    print(f"  {k:8s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
          f"(tp{s['tp']} fp{s['fp']} fn{s['fn']} tn{s['tn']})")
print(f"\nunk(顶视角弃权): {d['unk']} | 图片数: {d['n_images']} | 耗时: {d['elapsed_s']}s")
