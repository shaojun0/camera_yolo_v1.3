# _test_rotation.py 画面旋转鲁棒性实验(2026-12-10 结论的复现脚本)。
# 背景: +2 提出"现有算法对图像旋转 180° 等存在结构性漏检", 本实验量化本文方法
#   在旋转画面下的表现, 决定论文怎么写(结论: 30° 以内不敏感可提, 90°/180° 崩不提)。
# 组成:
#   [自检] 方块旋转方向验证(cv2.getRotationMatrix2D 正角度=逆时针, 向量变换 (Xc+Ys, -Xs+Yc))
#   [对照A] 只旋转缓存点图(不重跑 MoGe), 判定应 100% 不变——旋转实验必带此对照,
#           防坐标系转错(首版实验即被此对照抓出: 点云向量转了、重力却转回原坐标系)
#   [主测试-大角度] 90/180/270: 旋转图重跑 MoGe, 全程在旋转后相机系判定;
#           平面拟合被拒退 ParamNet(与生产规则一致)
#   [主测试-小角度] 10/20/30: warpAffine 保边填充, 同上
# 抽样: 域内缓存含倒伏 40 图 + 纯站立 20 图(大角度) / 27+13(小角度); 简化链=整掩码 PCA
#   (特征提取缓存 cache_experiment_gt 的掩码与点图, 不重跑检测/分割)。
# 已知结论(2026-12-10 实测, 抽样+简化链口径, 进论文需全量+完整链复核):
#   30° 以内: 重力误差中位 0.8/1.5/2.6°, 判定一致率 100/95.7/95.7%
#   90°/270°: 重力差近 90°(平面拟合可用率 97%→29~41%, 透视场默认画面正立), 误报 60/60
#   180°:    重力中位 12.6° 但 45% 图 >20°, 一致率 62%
#   坏在重力估计不在 MoGe 点云: 瓶轴旋转等变(偏差中位 2.5°), 深度数值偏 14~21%
# 输出: 打印表格 + eval_work/rotation_test.json
# 运行(项目根, camera env, GPU ~16min):
#   D:/anaconda/envs/camera/python.exe _test_rotation.py

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import torch

IMG = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\experiment\val\images"
CACHE = r"F:\project\camera_yolo_v1.3\cache_experiment_gt"
OUT_JSON = r"F:\project\camera_yolo_v1.3\eval_work\rotation_test.json"
EXTS = (".png", ".jpg", ".jpeg", ".webp")
ANGLES_BIG = [(cv2.ROTATE_90_CLOCKWISE, "转90°顺时针", 3, lambda X, Y, Z: (-Y, X, Z)),
              (cv2.ROTATE_180, "转180°", 2, lambda X, Y, Z: (-X, -Y, Z)),
              (cv2.ROTATE_90_COUNTERCLOCKWISE, "转90°逆时针", 1, lambda X, Y, Z: (Y, -X, Z))]
ANGLES_SMALL = [10, 20, 30]


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(float(norm(a) @ norm(b))), -1, 1))))


def axis_exact(pts):
    """协方差特征分解取主轴(无子采样, 旋转等变性对照要求精确)。"""
    if len(pts) < 300:
        return None
    z = pts[:, 2]
    zm = np.median(z)
    p = pts[np.abs(z - zm) < 0.5 * zm].astype(np.float64)
    if len(p) < 300:
        return None
    p = p - p.mean(0)
    w, v = np.linalg.eigh(p.T @ p)
    return v[:, -1] if w[1] > 1e-9 else None


def direction_selfcheck():
    """旋转方向自检: 解析预测 vs 实测。方块中心 (65,15), 旋转中心 (40,30),
    相对向量 (25,-15); cv2 正角度=画面逆时针, 点变换 (X,Y)→(Xc+Ys, -Xs+Yc)。"""
    img = np.zeros((60, 80, 3), np.uint8)
    img[10:20, 60:70] = 255
    M = cv2.getRotationMatrix2D((40, 30), 90, 1.0)
    rt = cv2.warpAffine(img, M, (80, 60))
    ys, xs = np.nonzero(rt[..., 0] > 128)
    c, s = np.cos(np.radians(90)), np.sin(np.radians(90))
    rel = (25.0, -15.0)
    pred = (rel[0] * c + rel[1] * s, -rel[0] * s + rel[1] * c)          # (-15,-25) 像素
    pred_n = (pred[0] / 40, pred[1] / 30)                                # 归一化 (-0.375,-0.833)
    meas = ((xs.mean() - 40) / 40, (ys.mean() - 30) / 30)
    ok = abs(meas[0] - pred_n[0]) < 0.05 and abs(meas[1] - pred_n[1]) < 0.05
    print(f"[自检] 90° 逆时针 解析预测{tuple(round(v, 3) for v in pred_n)} "
          f"实测({meas[0]:+.3f},{meas[1]:+.3f}) →", "通过" if ok else "失败")
    assert ok, "旋转方向自检失败"


def main():
    direction_selfcheck()

    ext = {os.path.splitext(n)[0]: os.path.join(IMG, n) for n in os.listdir(IMG)
           if n.lower().endswith(EXTS)}
    files = sorted(f for f in os.listdir(CACHE) if f.endswith(".npz"))
    fall, stand = [], []
    for f in files:
        with np.load(os.path.join(CACHE, f)) as z:
            n = int(z["n_boxes"])
            if n == 0 or str(z["stem"]) not in ext:
                continue
            cs = [int(z[f"cls_{k}"]) for k in range(n) if f"cls_{k}" in z.files]
            (fall if 0 in cs else stand).append(f)
    rng = np.random.default_rng(0)
    pick_big = list(rng.choice(fall, 40, replace=False)) + list(rng.choice(stand, 20, replace=False))
    rng2 = np.random.default_rng(1)
    pick_small = list(rng2.choice(fall, 27, replace=False)) + list(rng2.choice(stand, 13, replace=False))

    from verify3d.gravity import MoGeGravity, paramnet_gravity_3d, MOGE_WEIGHTS, resolve_device
    from moge.model.v2 import MoGeModel

    # 对照A: 只旋转缓存点图(向量与排布一起转), 不重跑 MoGe → 判定必须完全不变
    test = np.arange(12, dtype=np.uint8).reshape(3, 4)
    K = {}
    for code, name, k, _ in ANGLES_BIG:
        assert np.array_equal(np.rot90(test, k), cv2.rotate(test, code)), name
        K[name] = k
    ctl = {name: [0, 0] for _, name, _, _ in ANGLES_BIG}
    for f in pick_big:
        with np.load(os.path.join(CACHE, f)) as z:
            g0 = np.asarray(z["gravity3d"], float).reshape(-1)
            n = int(z["n_boxes"])
            P, V = z["points"].astype(np.float64), z["valid"].astype(bool)
            items = [(np.asarray(z[f"mask_{k}"]).astype(bool), int(z[f"cls_{k}"])) for k in range(n)
                     if f"mask_{k}" in z.files and int(z[f"cls_{k}"]) in (0, 1)]
        for _, name, k, fwd in ANGLES_BIG:
            Xn, Yn, Zn = fwd(P[..., 0], P[..., 1], P[..., 2])
            Pc = np.rot90(np.stack([Xn, Yn, Zn], -1), k)
            Vr, gr = np.rot90(V, k), np.array(fwd(*g0), float)
            for m, c in items:
                a0 = axis_exact(P[m & V])
                a1 = axis_exact(Pc[np.rot90(m, k) & Vr])
                if a0 is None or a1 is None:
                    continue
                ctl[name][0] += int((ang(a0, g0) > 45) == (ang(a1, gr) > 45))
                ctl[name][1] += 1
    print("[对照A] 只旋转缓存点图(不重跑 MoGe):",
          {n: f"{a}/{b}" for n, (a, b) in ctl.items()}, flush=True)
    assert all(a == b and b > 0 for a, b in ctl.values()), "对照A失败: 旋转几何链不等变"

    moge = MoGeModel.from_pretrained(MOGE_WEIGHTS).eval().to(resolve_device())
    dev = next(moge.parameters()).device
    est = object.__new__(MoGeGravity)

    def run(img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            o = moge.infer(t.to(dev))
        return o["points"].float().cpu().numpy().astype(np.float64), o["mask"].bool().cpu().numpy()

    results = {}
    t0 = time.time()

    # 大角度
    recs = {name: [] for _, name, _, _ in ANGLES_BIG}
    n_img = 0
    for f in pick_big:
        with np.load(os.path.join(CACHE, f)) as z:
            H, W = z["valid"].shape
            g0 = np.asarray(z["gravity3d"], float).reshape(-1)
            n = int(z["n_boxes"])
            stem = str(z["stem"])
            P0, V0 = z["points"].astype(np.float64), z["valid"].astype(bool)
            items = [(np.asarray(z[f"mask_{k}"]).astype(bool), int(z[f"cls_{k}"])) for k in range(n)
                     if f"mask_{k}" in z.files and int(z[f"cls_{k}"]) in (0, 1)]
        img = cv2.resize(imread_u(ext[stem]), (W, H))
        base = []
        for m, c in items:
            a0 = axis_exact(P0[m & V0])
            base.append(None if a0 is None else (ang(a0, g0) > 45, a0))
        n_img += 1
        for code, name, k, fwd in ANGLES_BIG:
            rimg = cv2.rotate(img, code)
            P, V = run(rimg)
            try:
                g = est.fit_ground_gravity(P.astype(np.float32), V, bottom_frac=0.45)
            except RuntimeError:
                g = np.asarray(paramnet_gravity_3d(rimg), float).reshape(-1)
            g_true = np.array(fwd(*g0), float)
            for (m, c), b in zip(items, base):
                if b is None:
                    continue
                a1 = axis_exact(P[np.rot90(m, k) & V])
                if a1 is None:
                    continue
                recs[name].append(dict(cls=c, base=b[0], rot=ang(a1, g) > 45,
                                       gerr=ang(g, g_true), adev=ang(a1, fwd(*b[1]))))
    for _, name, _, _ in ANGLES_BIG:
        R = recs[name]
        ge = np.array([r["gerr"] for r in R])
        nf = sum(1 for r in R if r["cls"] == 0 and r["base"])
        ns = sum(1 for r in R if r["cls"] == 1 and not r["base"])
        miss = sum(1 for r in R if r["cls"] == 0 and r["base"] and not r["rot"])
        fa = sum(1 for r in R if r["cls"] == 1 and not r["base"] and r["rot"])
        results[name] = {
            "n_images": n_img, "plane_fit_available": float(np.mean(
                [r.get("src", "plane") == "plane" for r in R])),
            "gravity_err_median": float(np.median(ge)), "gravity_err_p90": float(np.percentile(ge, 90)),
            "gravity_gross_rate": float(np.mean(ge > 20)),
            "axis_dev_median": float(np.median([r["adev"] for r in R])),
            "verdict_agree": float(np.mean([r["base"] == r["rot"] for r in R])),
            "fallen_missed": f"{miss}/{nf}", "standing_false_alarm": f"{fa}/{ns}",
        }
    print(f"\n【大角度】{n_img} 图, 耗时 {time.time()-t0:.0f}s")
    for name, v in results.items():
        print(f"  {name}: 一致 {v['verdict_agree']:.1%}, 重力中位 {v['gravity_err_median']:.1f}°, "
              f"误报 {v['standing_false_alarm']}, 漏报 {v['fallen_missed']}")

    # 小角度
    recs = {a: [] for a in ANGLES_SMALL}
    for f in pick_small:
        with np.load(os.path.join(CACHE, f)) as z:
            H, W = z["valid"].shape
            g0 = np.asarray(z["gravity3d"], float).reshape(-1)
            n = int(z["n_boxes"])
            stem = str(z["stem"])
            P0, V0 = z["points"].astype(np.float64), z["valid"].astype(bool)
            items = [(np.asarray(z[f"mask_{k}"]).astype(bool), int(z[f"cls_{k}"])) for k in range(n)
                     if f"mask_{k}" in z.files and int(z[f"cls_{k}"]) in (0, 1)]
        img = cv2.resize(imread_u(ext[stem]), (W, H))
        base = []
        for m, c in items:
            a0 = axis_exact(P0[m & V0])
            base.append(None if a0 is None else (ang(a0, g0) > 45, a0))
        for th in ANGLES_SMALL:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), th, 1.0)
            rimg = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            P, V = run(rimg)
            try:
                g = est.fit_ground_gravity(P.astype(np.float32), V, bottom_frac=0.45)
            except RuntimeError:
                g = np.asarray(paramnet_gravity_3d(rimg), float).reshape(-1)
            c_, s_ = np.cos(np.radians(th)), np.sin(np.radians(th))
            g_true = np.array((g0[0] * c_ + g0[1] * s_, -g0[0] * s_ + g0[1] * c_, g0[2]), float)
            for (m, c), b in zip(items, base):
                if b is None:
                    continue
                mw = cv2.warpAffine(m.astype(np.uint8), M, (W, H),
                                    flags=cv2.INTER_NEAREST).astype(bool)
                a1 = axis_exact(P[mw & V])
                if a1 is None:
                    continue
                recs[th].append(dict(cls=c, base=b[0], rot=ang(a1, g) > 45, gerr=ang(g, g_true)))
    print(f"【小角度】{len(pick_small)} 图, 累计耗时 {time.time()-t0:.0f}s")
    for th in ANGLES_SMALL:
        R = recs[th]
        ge = np.array([r["gerr"] for r in R])
        nf = sum(1 for r in R if r["cls"] == 0 and r["base"])
        ns = sum(1 for r in R if r["cls"] == 1 and not r["base"])
        miss = sum(1 for r in R if r["cls"] == 0 and r["base"] and not r["rot"])
        fa = sum(1 for r in R if r["cls"] == 1 and not r["base"] and r["rot"])
        results[f"小角度{th}°"] = {
            "gravity_err_median": float(np.median(ge)), "gravity_err_p90": float(np.percentile(ge, 90)),
            "gravity_gross_rate": float(np.mean(ge > 20)),
            "verdict_agree": float(np.mean([r["base"] == r["rot"] for r in R])),
            "fallen_missed": f"{miss}/{nf}", "standing_false_alarm": f"{fa}/{ns}",
        }
        print(f"  {th}°: 一致 {results[f'小角度{th}°']['verdict_agree']:.1%}, "
              f"重力中位 {results[f'小角度{th}°']['gravity_err_median']:.1f}°")

    import json
    json.dump(results, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n结果 → {OUT_JSON}  总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
