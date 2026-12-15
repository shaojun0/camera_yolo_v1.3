# _table_gravity_gate.py 汇总双路门控的论文表格。
# 读: eval_work/gate_metrics.json(重力级) + 判定级评测 JSON(_eval_cylinders_cached.py 产出)。
# 用法: D:/anaconda/envs/camera/python.exe _table_gravity_gate.py
#   可选位置参数: 判定级 JSON 对(现行, 门控), 缺省 eval_work/{exp,cyl}_gate.json

import json
import os
import sys

ROOT = r"F:\project\camera_yolo_v1.3\eval_work"
DS_NAME = {"exp": "自建评测集", "cyl": "CylinDeRS val"}
MODE_NAME = {
    "cross_cyl2exp": "跨数据集(cyl训→exp测)",
    "cross_exp2cyl": "跨数据集(exp训→cyl测)",
    "cv5_exp": "域内5折交叉验证",
}
ROW_ORDER = [
    ("plane_only(不可用图记粗差)", "仅路一·平面拟合"),
    ("perspective_only", "仅路二·透视场先验"),
    ("current_rule", "现行规则(路一可用即用)"),
    ("gate_fusion", "双路门控融合(本文)"),
]


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else v


metrics = json.load(open(os.path.join(ROOT, "gate_metrics.json"), encoding="utf-8"))

print("### 表 A 重力级指标(相对站立瓶轴向共识参考; 粗差=误差>20°)\n")
for mode, outer in metrics.items():
    summ = outer["summary"] if "summary" in outer else outer
    print(f"**{MODE_NAME.get(mode, mode)}**\n")
    print("| 重力配置 | 共识图数 | 可用率 | 中位误差(°) | 粗差率 | 粗差数 |")
    print("|---|---|---|---|---|---|")
    for key, disp in ROW_ORDER:
        s = summ.get(key)
        if s is None:
            continue
        print(f"| {disp} | {s['n_consensus']} | {s['avail_rate']:.1%} | "
              f"{s['median_err']:.1f} | {s['gross_rate']:.1%} | {s['gross_n']} |")
    print()

# 判定级(可选): 论文链 F1 对比
pairs = sys.argv[1:] or []
if not pairs:
    guesses = [(os.path.join(ROOT, "exp_gate.json"), os.path.join(ROOT, "cyl_gate.json"))]
    pairs = [p for p in guesses[0] if os.path.exists(p)]
if pairs:
    print("### 表 B 判定级指标(论文链 pca@45°)\n")
    print("| 数据集 | 配置 | P | R | F1 | tp, fp, fn |")
    print("|---|---|---|---|---|---|")
    for path in pairs:
        d = json.load(open(path, encoding="utf-8"))
        s = d["summary"]["pca_45"]
        name = os.path.basename(path)
        ds = "自建评测集" if name.startswith("exp") else "CylinDeRS"
        print(f"| {ds} | {os.path.splitext(name)[0]} | {s['precision']:.3f} | "
              f"{s['recall']:.3f} | {s['f1']:.3f} | {s['tp']}, {s['fp']}, {s['fn']} |")
