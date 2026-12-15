# _test_paramnet_rotation.py 透视场模型(PerspectiveFields/ParamNet)单独的旋转鲁棒性实验。
# 背景: 考虑"只留透视场判断重力方向"(去掉平面拟合路), 需要知道该模型自身抗旋转能力。
# 方法: 同一批图旋转后仅跑透视场推理, 与旋转真值重力比有向/无向夹角。
#   有向误差 = arccos(dot)      —— 180° 翻转会暴露(语义"上"变"下")
#   无向误差 = arccos(|dot|)    —— 当前判定链口径(倒伏判定全用 |cos|, 翻转无害)
#   翻转率   = 有向误差 > 90° 的比例
# 参考: Upright 图上透视场 vs 平面拟合拟合的缓存重力(此为生产正立机位的精度基线)。
# 运行(项目根, camera env, GPU ~3min): D:/anaconda/envs/camera/python.exe _test_paramnet_rotation.py

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

IMG = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\experiment\val\images"
CACHE = r"F:\project\camera_yolo_v1.3\cache_experiment_gt"
N_IMG = 120
EXTS = (".png", ".jpg", ".jpeg", ".webp")

# (标签, cv2 旋转码或 warp 角度, 点变换 fwd)
def rot_fwd(c, s):
    return lambda X, Y, Z: (X * c + Y * s, -X * s + Y * c, Z)

CASES = [
    ("正立(基线)", None, None, rot_fwd(1, 0)),
    ("顺10°", -10, None, rot_fwd(np.cos(np.radians(-10)), np.sin(np.radians(-10)))),
    ("顺20°", -20, None, rot_fwd(np.cos(np.radians(-20)), np.sin(np.radians(-20)))),
    ("顺30°", -30, None, rot_fwd(np.cos(np.radians(-30)), np.sin(np.radians(-30)))),
    ("逆10°", 10, None, rot_fwd(np.cos(np.radians(10)), np.sin(np.radians(10)))),
    ("逆20°", 20, None, rot_fwd(np.cos(np.radians(20)), np.sin(np.radians(20)))),
    ("逆30°", 30, None, rot_fwd(np.cos(np.radians(30)), np.sin(np.radians(30)))),
    ("90°顺时针", None, cv2.ROTATE_90_CLOCKWISE,
     lambda X, Y, Z: (-Y, X, Z)),
    ("180°", None, cv2.ROTATE_180, lambda X, Y, Z: (-X, -Y, Z)),
    ("90°逆时针", None, cv2.ROTATE_90_COUNTERCLOCKWISE, lambda X, Y, Z: (Y, -X, Z)),
]


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ext = {os.path.splitext(n)[0]: os.path.join(IMG, n) for n in os.listdir(IMG)
           if n.lower().endswith(EXTS)}
    files = sorted(f for f in os.listdir(CACHE) if f.endswith(".npz") if True)
    rng = np.random.default_rng(0)
    rng.shuffle(files)
    pick = files[:N_IMG]

    from verify3d.gravity import paramnet_gravity_3d

    rows = {name: [] for name, *_ in CASES}
    t0 = time.time()
    for fi, f in enumerate(pick):
        with np.load(os.path.join(CACHE, f)) as z:
            g0 = np.asarray(z["gravity3d"], float).reshape(-1)
            stem = str(z["stem"])
        if stem not in ext:
            continue
        H, W = imread_u(ext[stem]).shape[:2]
        img = imread_u(ext[stem])
        for name, ang_deg, code, fwd in CASES:
            if code is not None:
                rimg = cv2.rotate(img, code)
                g_true = np.array(fwd(*g0), float)
            elif ang_deg is not None:
                M = cv2.getRotationMatrix2D((W / 2, H / 2), ang_deg, 1.0)
                rimg = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
                th = np.radians(ang_deg)
                c_, s_ = np.cos(th), np.sin(th)
                g_true = np.array((g0[0] * c_ + g0[1] * s_, -g0[0] * s_ + g0[1] * c_, g0[2]), float)
            else:
                rimg = img
                g_true = np.array(fwd(*g0), float)
            g = np.asarray(paramnet_gravity_3d(rimg), float).reshape(-1)
            dot = float(np.dot(norm := g / np.linalg.norm(g),
                               g_true / np.linalg.norm(g_true)))
            rows[name].append(dict(signed=float(np.degrees(np.arccos(np.clip(dot, -1, 1)))),
                                   unsigned=float(np.degrees(np.arccos(np.clip(abs(dot), -1, 1))))))
        if (fi + 1) % 30 == 0:
            print(f"[{fi + 1}/{len(pick)}] {time.time() - t0:.0f}s", flush=True)

    print(f"\n=== 透视场模型单独的旋转表现 ({len(pick)} 图) ===")
    print(f"{'角度':<12}{'有向误差p50/p90':>18}{'无向误差p50/p90':>18}{'翻转率(>90°)':>13}")
    out = {}
    for name, *_ in CASES:
        R = rows[name]
        sg = np.array([r["signed"] for r in R])
        ug = np.array([r["unsigned"] for r in R])
        flip = float(np.mean(sg > 90))
        out[name] = {"signed_p50": float(np.median(sg)), "signed_p90": float(np.percentile(sg, 90)),
                     "unsigned_p50": float(np.median(ug)), "unsigned_p90": float(np.percentile(ug, 90)),
                     "flip_rate": flip, "n": len(R)}
        print(f"{name:<12}{np.median(sg):>9.1f}/{np.percentile(sg, 90):<8.1f}"
              f"{np.median(ug):>9.1f}/{np.percentile(ug, 90):<8.1f}{flip:>12.1%}")
    import json
    json.dump(out, open(r"F:\project\camera_yolo_v1.3\eval_work\paramnet_rotation_test.json",
                        "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n结果 → F:\\project\\camera_yolo_v1.3\\eval_work\\paramnet_rotation_test.json  "
          f"耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
