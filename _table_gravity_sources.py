# _table_gravity_sources.py 汇总"重力来源消融"论文表格。
# 读 6 份 _eval_cylinders_cached.py 产出 JSON(pca 链 @45°):
#   {ds}_full_cached  = 双来源·论文现行(全集)     —— 已有: experiment_eval_gt.json /
#                                                     cylinders_cached_eval_gt.json
#   {ds}_full_paramnet= 仅透视场先验(全集)        —— 本次新跑
#   {ds}_plane_cached = 仅平面拟合(可用子集)
#   {ds}_plane_paramnet= 仅透视场先验(可用子集,配对用)
# 可用率来自 _cache_paramnet_gravity.py 的行文件。
# 用法: D:/anaconda/envs/camera/python.exe _table_gravity_sources.py

import json
import os

ROOT = r"F:\project\camera_yolo_v1.3\eval_work"
# (显示名, 文件名)
RUNS = {
    "dual_full": ("双来源·论文现行(全集)", "{ds}_full_cached.json"),
    "pn_full": ("仅透视场先验(全集)", "{ds}_full_paramnet.json"),
    "gf_plane": ("仅平面拟合(可用子集)", "{ds}_plane_cached.json"),
    "pn_plane": ("仅透视场先验(可用子集)", "{ds}_plane_paramnet.json"),
}
EVALS = {
    "exp": {"dual_full": "experiment_eval_gt.json",
            "cache_rows": "paramnet_gravity_exp.json"},
    "cyl": {"dual_full": "cylinders_cached_eval_gt.json",
            "cache_rows": "paramnet_gravity_cyl.json"},
}
DS_NAME = {"exp": "域内(自建评测集)", "cyl": "公开集(CylinDeRS val)"}


def prf(s):
    return (s["precision"], s["recall"], s["f1"], s["tp"], s["fp"], s["fn"])


def cell(s):
    p, r, f1, tp, fp, fn = prf(s)
    return f"{p:.3f} / {r:.3f} / **{f1:.3f}** ({tp}, {fp}, {fn})"


for ds in ("exp", "cyl"):
    print("=" * 100)
    print(f"### {DS_NAME[ds]}")
    rows = {}
    avail = None
    for key, (disp, pat) in RUNS.items():
        name = EVALS[ds]["dual_full"] if key == "dual_full" else pat.format(ds=ds)
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            rows[key] = None
            continue
        d = json.load(open(path, encoding="utf-8"))
        s45 = d["summary"]["pca_45"]
        rows[key] = (disp, s45, d.get("n_images"), d.get("n_skipped"))
    cache_rows_path = os.path.join(ROOT, EVALS[ds]["cache_rows"])
    if os.path.exists(cache_rows_path):
        cr = json.load(open(cache_rows_path, encoding="utf-8"))
        avail = sum(r["plane_available"] for r in cr) / max(len(cr), 1)

    print("\n| 重力来源 | 图数 | P | R | F1 | tp, fp, fn |")
    print("|---|---|---|---|---|---|")
    for key in ("dual_full", "pn_full", "gf_plane", "pn_plane"):
        if rows.get(key) is None:
            print(f"| {RUNS[key][1].format(ds=ds)} | — 待跑 | | | | |")
            continue
        disp, s45, n_img, n_skip = rows[key]
        p, r, f1, tp, fp, fn = prf(s45)
        extra = f"(平面可用率 {avail:.1%})" if key == "gf_plane" and avail else ""
        print(f"| {disp}{extra} | {n_img} | {p:.3f} | {r:.3f} | {f1:.3f} | {tp}, {fp}, {fn} |")

    # 配对子集: 同一批图(平面拟合可用)上三来源直接比
    if all(rows.get(k) for k in ("gf_plane", "pn_plane", "dual_full")):
        print(f"\n配对子集(平面拟合可用的图, 三者同一批图):")
        print("\n| 重力来源 | P / R / F1 (tp, fp, fn) |")
        print("|---|---|")
        for key in ("gf_plane", "pn_plane", "dual_full"):
            disp, s45, _, _ = rows[key]
            print(f"| {disp} | {cell(s45)} |")
