# _table_paper_gravity.py — 论文新增 2.5 节"表 4 重力来源消融与二路网络评测"出数脚本。
# 口径与 _table_paper_main.py 完全一致(公开集按文献[3]口径):
#   fallen GT: 报警→tp, 否则 fn; standing GT: 报警→fp; unknown GT: 报警→fp(计入 unk_pred_fallen), 否则不计。
# 平面拟合行在其可用子集(916/518 图)上评测; 网络行=跨数据集训练(exp_gate 用 cyl 训练的, cyl_gate 用 exp 训练的)。
# 运行: D:/anaconda/envs/camera/python.exe _table_paper_gravity.py

import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(BASE, "eval_work")

RUNS = [
    # (行名, JSON 路径)
    ("仅平面拟合路(可用子集)", os.path.join(E, "{ds}_plane_cached.json")),
    ("仅透视场先验路(全集)", os.path.join(E, "{ds}_full_paramnet.json")),
    ("两路规则(平面拟合可用即用,全集)", os.path.join(E, "{ds}_dual.json")),
    ("二路召回网络(跨数据集训练,全集)", os.path.join(E, "{ds}_gate.json")),
]
DUAL = {"exp": "experiment_eval_gt.json", "cyl": "cylinders_cached_eval_gt.json"}
DS_NAME = {"exp": "自建评测集", "cyl": "CylinDeRS val"}


def paper_counts(path):
    """按论文口径统计 tp/fp/fn(含 unknown GT 判倒伏计入 fp)。返回 (tp, fp, fn, unk_fp)。"""
    d = json.load(open(path, encoding="utf-8"))
    tp = fp = fn = unk_fp = 0
    for img in d["per_image"]:
        for pr in img["pairs"]:
            g, a = pr.get("gt_cls"), pr.get("pca_angle")
            alarm = a is not None and a > 45
            if g == 0:
                tp, fn = tp + alarm, fn + (not alarm)
            elif g == 1:
                fp += alarm
            elif g == 2 and alarm:
                unk_fp += 1
                fp += 1
    return tp, fp, fn, unk_fp


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    print("| 重力配置 | " + " | ".join(f"{n} P / R / F1" for n in DS_NAME.values()) + " |")
    print("|---|---|---|")
    for name, pat in RUNS:
        cells = []
        detail = []
        for ds in ("exp", "cyl"):
            fn_json = DUAL[ds] if "{ds}_dual" in pat else pat.format(ds=ds)
            tp, fp, fn, unk = paper_counts(os.path.join(E, fn_json))
            p, r, f1 = prf(tp, fp, fn)
            cells.append(f"{p:.3f} / {r:.3f} / {f1:.3f}")
            detail.append(f"{DS_NAME[ds]}: tp,fp,fn={tp},{fp},{fn}" + (f", unkGT判倒伏={unk}" if unk else ""))
        print(f"| {name} | " + " | ".join(cells) + " |")
        for d in detail:
            print(f"    # {d}")


if __name__ == "__main__":
    main()
