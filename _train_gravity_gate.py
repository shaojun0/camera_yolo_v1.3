# _train_gravity_gate.py 双路重力门控: 训练 + 重力级评测 + 融合重力行文件。
# 门控 = 小 MLP(2 隐层×32, ~1.2k 参数), 输入路一质量描述子+路二场一致性+两路夹角,
# 输出 P(路一可靠)。训练标签 = 两路一致性(角度<=10°, 自监督, 无需任何真值)。
# 融合: 路一可用时 g = slerp(g_a, g_b, w_a), 否则 g = g_b; 可靠度 r = max(w, 1-w)。
# 评测(独立参考=站立瓶轴向共识, 不参与训练):
#   五种配置的重力误差 vs 共识: 仅平面/仅透视/现行规则/门控融合/两路取优(上限)
#   协议: 域内 5 折交叉验证 + 跨数据集(cyl 训→exp 测, exp 训→cyl 测), 后者为论文"泛化"
# 输出: eval_work/gate_gravity_{tag}_{mode}.json  (mode=cv/cross_cyl2exp/cross_exp2cyl)
#       eval_work/gate_metrics.json               (全部重力级指标)
# 运行(项目根, camera env, CPU 秒级):
#   D:/anaconda/envs/camera/python.exe _train_gravity_gate.py

import glob
import json
import os
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import torch
from torch import nn

ROOT = r"F:\project\camera_yolo_v1.3"
OUT_DIR = os.path.join(ROOT, "eval_work")
TAGS = ("cyl", "exp")
AGREE_MAX = 10.0     # 路一可靠标签阈值(度)
GROSS = 20.0         # 重力粗差判据(度)
FEATS_A = ["n_bottom", "bottom_frac", "inlier_ratio", "depth_range", "depth_min_ratio",
           "depth_max_ratio", "bbox_area", "row_spread", "col_spread", "row_mean",
           "top_half", "row_depth_corr", "resid", "plane_depth", "pitch", "roll"]
FEATS_B = ["vanish_resid", "field_global_dev", "field_mag"]
SEED = 0


def load(tag):
    feats = json.load(open(os.path.join(OUT_DIR, f"gate_features_{tag}.json"), encoding="utf-8"))
    cons = {r["stem"]: r for r in json.load(
        open(os.path.join(OUT_DIR, f"consensus_{tag}.json"), encoding="utf-8")) if r.get("usable")}
    rows = []
    for r in feats:
        c = cons.get(r["stem"])
        rows.append({**r, "cons_axis": (np.asarray(c["axis"], np.float64) if c else None)})
    return rows


def feat_vec(r):
    a = [float(r["feats_a"].get(k)) if r["feats_a"].get(k) is not None else 0.0 for k in FEATS_A]
    b = [float(r["feats_b"].get(k)) if r["feats_b"].get(k) is not None else 0.0 for k in FEATS_B]
    ang = float(r["angle_a_b"]) if r["angle_a_b"] is not None else 180.0
    return np.array(a + b + [ang, 1.0 if r["plane_available"] else 0.0], np.float64)


def slerp(a, b, t):
    """单位向量球面插值; 夹角接近 0/180 时退化线性。"""
    dot = float(np.clip(a @ b, -1, 1))
    om = np.arccos(dot)
    if om < 1e-6 or np.pi - om < 1e-6:
        v = (1 - t) * a + t * b
        return v / np.linalg.norm(v)
    return (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)


class Gate(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(),
                                 nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_gate(Xs, ys, seed=SEED, epochs=300):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    X = torch.tensor((Xs - mu) / sd, dtype=torch.float32)
    y = torch.tensor(ys.astype(np.float32))
    # 类不平衡: 正类(路一可靠)权重
    w = torch.tensor(len(ys) / max(ys.sum(), 1) if ys.sum() else 1.0, dtype=torch.float32)
    model = Gate(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=w)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(model(X), y)
        loss.backward()
        opt.step()
    model.eval()
    return model, mu, sd


def gate_prob(model, mu, sd, Xs):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor((Xs - mu) / sd, dtype=torch.float32))).numpy()


def metrics_vs_consensus(rows, grav_key):
    """相对共识参考的重力误差。grav_key: g_a/g_b/g_cur/g_gate/g_oracle。"""
    errs, n_used, n_total = [], 0, 0
    for r in rows:
        n_total += 1
        if r["cons_axis"] is None or r.get(grav_key) is None:
            continue
        n_used += 1
        errs.append(uangle3(r["cons_axis"], r[grav_key]))
    errs = np.array(errs) if errs else np.array([np.nan])
    return {"n_consensus": n_used, "n_total": n_total,
            "median_err": float(np.nanmedian(errs)),
            "gross_rate": float(np.mean(errs > GROSS)),
            "gross_n": int((errs > GROSS).sum())}


def uangle3(axis, g):
    """站立瓶轴(无向)与重力方向的夹角: 轴应与重力近似平行, arccos|dot| 即误差。"""
    dot = abs(float(np.dot(axis / np.linalg.norm(axis), g / np.linalg.norm(g))))
    return float(np.degrees(np.arccos(np.clip(dot, -1, 1))))


def add_gravities(rows, w_a_by_stem):
    """按 w_a 计算五套重力向量。w_a_by_stem: stem -> [0,1] 路一权重(1=纯路一)。"""
    for r in rows:
        g_a, g_b = r.get("g_a"), r.get("g_b")
        ga = np.asarray(g_a, np.float64) if g_a else None
        gb = np.asarray(g_b, np.float64)
        r["g_b_v"] = gb
        r["g_a_v"] = ga
        # 现行规则: 路一可用取路一, 否则路二
        r["g_cur"] = ga if ga is not None else gb
        w = w_a_by_stem.get(r["stem"], 0.0)
        r["w_a"] = w
        r["g_gate"] = slerp(ga, gb, w) if (ga is not None and 0.0 < w < 1.0) else (ga if ga is not None else gb)
        r["reliability"] = float(max(w, 1.0 - w)) if ga is not None else 1.0 - w
        r["g_oracle"] = None  # 在有共识的子集上另行计算
    return rows


def run_eval(rows, tag, mode, label_probs=None):
    """rows 已含 g_*; label_probs 可覆盖 w_a(评测模式下由已训模型给出)。"""
    out_rows = []
    for r in rows:
        rec = {"stem": r["stem"], "plane_available": r["plane_available"],
               "angle_a_b": r["angle_a_b"], "w_a": round(float(r["w_a"]), 4),
               "reliability": round(float(r["reliability"]), 4),
               "g_gate": r["g_gate"].tolist(), "g_cur": r["g_cur"].tolist()}
        if r["cons_axis"] is not None:
            e_a = uangle3(r["cons_axis"], r["g_a_v"]) if r["g_a_v"] is not None else None
            e_b = uangle3(r["cons_axis"], r["g_b_v"])
            e_cur = uangle3(r["cons_axis"], r["g_cur"])
            e_gate = uangle3(r["cons_axis"], r["g_gate"])
            rec.update(e_a=e_a, e_b=round(e_b, 2), e_cur=round(e_cur, 2), e_gate=round(e_gate, 2),
                       e_oracle=round(min(x for x in (e_a, e_b) if x is not None), 2)
                       if e_a is not None else round(e_b, 2))
        out_rows.append(rec)
    summary = {}
    for key, getter in [
        ("plane_only(不可用图记粗差)", lambda r: r["g_a_v"]),
        ("perspective_only", lambda r: r["g_b_v"]),
        ("current_rule", lambda r: r["g_cur"]),
        ("gate_fusion", lambda r: r["g_gate"]),
    ]:
        errs, n_have = [], 0
        for r in rows:
            if r["cons_axis"] is None:
                continue
            g = getter(r)
            if g is None:
                errs.append(180.0)  # 无输出按最差计(可用率语义)
                continue
            n_have += 1
            errs.append(uangle3(r["cons_axis"], g))
        errs = np.array(errs)
        summary[key] = {"n_consensus": int(len(errs)), "n_have_gravity": int(n_have),
                        "median_err": float(np.median(errs)),
                        "gross_rate": float(np.mean(errs > GROSS)),
                        "gross_n": int((errs > GROSS).sum()),
                        "avail_rate": float(n_have / max(len(errs), 1))}
        # 可用子集口径(仅对有输出的图)
        sub = np.array([uangle3(r["cons_axis"], getter(r)) for r in rows
                        if r["cons_axis"] is not None and getter(r) is not None])
        if len(sub):
            summary[key]["median_err_available"] = float(np.median(sub))
            summary[key]["gross_rate_available"] = float(np.mean(sub > GROSS))
    return {"tag": tag, "mode": mode, "summary": summary, "n_rows": len(out_rows)}, out_rows


def main():
    t0 = time.time()
    data = {t: load(t) for t in TAGS}
    for t in TAGS:
        n_ok = sum(r["plane_available"] for r in data[t])
        n_cons = sum(r["cons_axis"] is not None for r in data[t])
        print(f"{t}: {len(data[t])} 图, 路一可用 {n_ok} ({n_ok / len(data[t]):.1%}), 共识参考 {n_cons}")

    all_rows = {t: add_gravities(data[t], {}) for t in TAGS}  # 先占位(无 w)

    results = {}
    # ---- 1. 跨数据集(论文泛化口径): cyl 训 → exp 测 / exp 训 → cyl 测 ----
    for train_tag, test_tag in (("cyl", "exp"), ("exp", "cyl")):
        tr = [r for r in all_rows[train_tag] if r["plane_available"]]
        te_all = all_rows[test_tag]
        Xtr = np.stack([feat_vec(r) for r in tr])
        ytr = np.array([1.0 if (r["angle_a_b"] is not None and r["angle_a_b"] <= AGREE_MAX) else 0.0
                        for r in tr])
        model, mu, sd = train_gate(Xtr, ytr)
        Xte = np.stack([feat_vec(r) for r in te_all])
        p = gate_prob(model, mu, sd, Xte)
        for r, pi in zip(te_all, p):
            r["w_a"] = float(pi) if r["plane_available"] else 0.0
            ga, gb = r["g_a_v"], r["g_b_v"]
            r["g_gate"] = slerp(ga, gb, r["w_a"]) if (ga is not None and 0 < r["w_a"] < 1) else (ga if ga is not None else gb)
            r["reliability"] = float(max(r["w_a"], 1 - r["w_a"]))
        mode = f"cross_{train_tag}2{test_tag}"
        summ, out_rows = run_eval(te_all, test_tag, mode)
        results[mode] = summ
        json.dump(out_rows, open(os.path.join(OUT_DIR, f"gate_gravity_{test_tag}_{mode}.json"),
                                 "w", encoding="utf-8"), ensure_ascii=False)
        print(f"\n[{mode}] 训练 {len(tr)} 张({train_tag}) → 测试 {len(te_all)} 张({test_tag})")
        for k, v in summ["summary"].items():
            print(f"   {k:<28} 共识图 {v['n_consensus']:>4} | 中位误差 {v['median_err']:5.1f}° | "
                  f"粗差率(全集) {v['gross_rate']:5.1%} ({v['gross_n']}) | 可用率 {v['avail_rate']:5.1%}"
                  + (f" | 可用子集粗差率 {v['gross_rate_available']:5.1%}" if 'gross_rate_available' in v else ""))
        acc = np.mean((p[[i for i, r in enumerate(te_all) if r["plane_available"]]] > 0.5) ==
                      np.array([1.0 if (r["angle_a_b"] is not None and r["angle_a_b"] <= AGREE_MAX)
                                else 0.0 for r in te_all if r["plane_available"]]))
        print(f"   门控对'路一是否可靠'(两路一致性口径)的测试集准确率: {acc:.1%}")

    # ---- 2. 域内 5 折交叉验证(稳健性口径) ----
    rows = all_rows["exp"]
    avail = [i for i, r in enumerate(rows) if r["plane_available"]]
    idx = np.array(avail)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    p_cv = np.full(len(rows), np.nan)
    Xall = np.stack([feat_vec(r) for r in rows])
    yall = np.array([1.0 if (r["angle_a_b"] is not None and r["angle_a_b"] <= AGREE_MAX) else 0.0
                     for r in rows])
    for k in range(5):
        te_i = folds[k]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
        model, mu, sd = train_gate(Xall[tr_i], yall[tr_i])
        p_cv[te_i] = gate_prob(model, mu, sd, Xall[te_i])
    for i, r in enumerate(rows):
        if not np.isnan(p_cv[i]):
            r["w_a"] = float(p_cv[i]) if r["plane_available"] else 0.0
            ga, gb = r["g_a_v"], r["g_b_v"]
            r["g_gate"] = slerp(ga, gb, r["w_a"]) if (ga is not None and 0 < r["w_a"] < 1) else (ga if ga is not None else gb)
            r["reliability"] = float(max(r["w_a"], 1 - r["w_a"]))
    summ, out_rows = run_eval(rows, "exp", "cv5")
    results["cv5_exp"] = summ
    json.dump(out_rows, open(os.path.join(OUT_DIR, "gate_gravity_exp_cv5.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"\n[cv5_exp] 域内 5 折交叉验证")
    for k, v in summ["summary"].items():
        print(f"   {k:<28} 共识图 {v['n_consensus']:>4} | 中位误差 {v['median_err']:5.1f}° | "
              f"粗差率(全集) {v['gross_rate']:5.1%} ({v['gross_n']}) | 可用率 {v['avail_rate']:5.1%}"
              + (f" | 可用子集粗差率 {v['gross_rate_available']:5.1%}" if 'gross_rate_available' in v else ""))
    acc = np.mean((p_cv[avail] > 0.5) == yall[avail])
    print(f"   门控 5 折对'路一是否可靠'的准确率: {acc:.1%}")

    json.dump(results, open(os.path.join(OUT_DIR, "gate_metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n指标 → {os.path.join(OUT_DIR, 'gate_metrics.json')}  总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
