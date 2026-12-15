# _fig_routes_real.py — 用真实生产帧(331.jpg)生成双路重力检测的实拍示意图。
# 产物(eval_work/):
#   route_331_input.jpg / route_331_plane.jpg / route_331_field.jpg   三张独立全幅图(1024×1024, 叠加层烧录)
#   route_331_input_crop.jpg / _plane_crop.jpg / _field_crop.jpg       按 融合网络.svg 三个示意框
#                                                                      的宽高比裁剪的照片(仅路一含地面内点着色)
#   route_331_geometry.json                                            两路重力向量、夹角、路二裁剪区的逐像素
#                                                                      上方向场网格 —— 箭头/标注由 _fig_routes_svg.py 画成 SVG 矢量
# 路一: MoGe 点云 → 下部 45% ROI → RANSAC 平面拟合 → 地面内点(绿)+法向箭头(真实计算)
# 路二: PerspectiveFields 逐像素"上"方向场箭头 + 全局重力箭头(真实推理)
# 运行(项目根, camera env, GPU ~1min): D:/anaconda/envs/camera/python.exe _fig_routes_real.py

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import cv2

IMG = r"D:\PycharmProjects\yolo_26\ultralytics\test_image\331.jpg"
OUT = r"F:\project\camera_yolo_v1.3\eval_work"
# (名称, 裁剪框 x1,y1,x2,y2 @1024 全幅, 输出尺寸) —— 对应 融合网络.svg 的三个示意框
CROPS = {
    "input": (0, 166, 1024, 857, (664, 448)),   # 166×112 框
    "plane": (0, 307, 1024, 805, (576, 280)),   # 144×70 框: 立瓶下半 + 躺瓶 + 地面
    "field": (0, 312, 1024, 781, (576, 264)),   # 144×66 框
}
NF = (24, 11)  # 路二裁剪区上方向场的采样网格(列, 行), 供 SVG 取子网格画矢量箭头
BOTTOM_FRAC = 0.45  # 下部 ROI 占画面高度的比例(与生产 calibrate 的默认值一致)
JPEG_Q = [cv2.IMWRITE_JPEG_QUALITY, 92]
# OpenCV 颜色是 BGR 顺序
BGR_BLUE = (235, 99, 37)        # #2563eb  ROI 框(与 SVG 输入卡的 ROI 叠加框同色)
BGR_PURPLE = (237, 58, 124)     # #7c3aed  路二逐像素场箭头
BGR_RED = (38, 38, 220)         # #dc2626  路二全局重力箭头
BGR_GREEN = (60, 200, 60)       # 地面内点着色
BGR_DARKGREEN = (60, 160, 60)   # 路一法向箭头


def imread_u(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def save(im, name):
    cv2.imwrite(os.path.join(OUT, name), im, JPEG_Q)


def dashed_rect(im, x1, y1, x2, y2, color, dash=9, gap=6, th=2):
    def seg(a, b, c, d):
        L = np.hypot(c - a, d - b)
        for i in range(max(1, int(L // (dash + gap))) + 1):
            s = i * (dash + gap)
            e = min(s + dash, L)
            if e <= s:
                continue
            r = e / L
            cv2.line(im, (int(a), int(b)), (int(a + (c - a) * r), int(b + (d - b) * r)), color, th)
    seg(x1, y1, x2, y1)
    seg(x2, y1, x2, y2)
    seg(x2, y2, x1, y2)
    seg(x1, y2, x1, y1)


def tint(img, mask, bgr, alpha):
    out = img.copy()
    out[mask] = (1 - alpha) * out[mask].astype(np.float64) + alpha * np.asarray(bgr)
    return out.astype(np.uint8)


def main():
    from verify3d.gravity import MoGeGravity, paramnet_gravity_3d, MOGE_WEIGHTS, resolve_device
    from moge.model.v2 import MoGeModel
    from perspective2d import PerspectiveFields
    import torch

    img0 = imread_u(IMG)
    H, W = img0.shape[:2]
    dev = resolve_device()

    # ---- 路一数据: MoGe 点云 + RANSAC 平面拟合 ----
    moge = MoGeModel.from_pretrained(MOGE_WEIGHTS).eval().to(dev)
    rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        o = moge.infer(t.to(dev))
    P = o["points"].float().cpu().numpy()
    V = o["mask"].bool().cpu().numpy()
    del moge
    torch.cuda.empty_cache()
    est = object.__new__(MoGeGravity)
    g1 = est.fit_ground_gravity(P, V, bottom_frac=BOTTOM_FRAC)
    ground = est.ground_pixel_mask
    up1 = np.array([g1[0], g1[1]])
    up1 /= np.linalg.norm(up1)

    # ---- 路二数据: PerspectiveFields ----
    pf = PerspectiveFields(version="Paramnet-360Cities-edina-centered").eval().to(dev)
    pred = pf.inference(img_bgr=img0.copy())
    field = pred.get("pred_gravity_original")
    if field is None:
        field = pred["pred_gravity"]
    field = field.float().cpu().numpy()
    g2 = np.asarray(paramnet_gravity_3d(img0), float).reshape(-1)
    del pf
    torch.cuda.empty_cache()
    up2 = np.array([g2[0], g2[1]])
    up2 /= np.linalg.norm(up2)
    dot = float(np.dot(g1 / np.linalg.norm(g1), g2 / np.linalg.norm(g2)))
    print(f"路一 内点率 {est.inlier_ratio:.0%} | 两路夹角 {np.degrees(np.arccos(np.clip(abs(dot), 0, 1))):.1f}°")

    def field_arrows(im, step, length, color, th, crop):
        """在(已裁剪缩放的)图上按网格画逐像素上方向场箭头。"""
        x1, y1, x2, y2 = crop[:4]
        fh, fw = field.shape[1:]
        h, w = im.shape[:2]
        for yy in range(step // 2, h, step):
            for xx in range(step // 2, w, step):
                fy = min(int((y1 + yy * (y2 - y1) / h) * fh / H), fh - 1)
                fx = min(int((x1 + xx * (x2 - x1) / w) * fw / W), fw - 1)
                v = field[:, fy, fx]
                n = np.linalg.norm(v)
                if n < 0.25:
                    continue
                v = v / n
                cv2.arrowedLine(im, (xx, yy), (int(xx + v[0] * length), int(yy + v[1] * length)),
                                color, th, cv2.LINE_AA, tipLength=0.35)
        return im

    # ================= 全幅三张图 =================
    save(img0, "route_331_input.jpg")

    t1 = tint(img0, ground, BGR_GREEN, 0.35)
    dashed_rect(t1, 4, int(H * (1.0 - BOTTOM_FRAC)), W - 5, H - 5, BGR_BLUE)
    c, L = (W // 2, int(H * 0.40)), int(0.26 * H)
    cv2.arrowedLine(t1, c, (int(c[0] + up1[0] * L), int(c[1] + up1[1] * L)), BGR_DARKGREEN, 7,
                    cv2.LINE_AA, tipLength=0.22)
    save(t1, "route_331_plane.jpg")

    t2 = field_arrows(img0.copy(), 44, 14, BGR_PURPLE, 2, (0, 0, W, H))
    cv2.arrowedLine(t2, c, (int(c[0] + up2[0] * L), int(c[1] + up2[1] * L)), BGR_RED, 7,
                    cv2.LINE_AA, tipLength=0.22)
    save(t2, "route_331_field.jpg")

    # ================= 按 SVG 示意框比例裁剪的三张(只含照片, 叠加层由 SVG 画) =================
    x1, y1, x2, y2, size = CROPS["input"]
    save(cv2.resize(img0[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA), "route_331_input_crop.jpg")

    # 路一裁剪: 立瓶下半 + 躺瓶 + 地面, 地面内点着色
    x1, y1, x2, y2, size = CROPS["plane"]
    save(cv2.resize(tint(img0, ground, BGR_GREEN, 0.35)[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA),
         "route_331_plane_crop.jpg")

    x1, y1, x2, y2, size = CROPS["field"]
    save(cv2.resize(img0[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA), "route_331_field_crop.jpg")

    # ================= 箭头几何(归一化坐标), 供 _fig_routes_svg.py 画矢量叠加层 =================
    # 路二裁剪区内的逐像素"上"方向场; 场是 fw×fh 网格, 裁剪框内的归一化坐标映射回全图再取样
    fh, fw = field.shape[1:]
    arrows = []
    for j in range(NF[1]):
        for i in range(NF[0]):
            u, v = (i + 0.5) / NF[0], (j + 0.5) / NF[1]
            fx = min(int((x1 + u * (x2 - x1)) * fw / W), fw - 1)
            fy = min(int((y1 + v * (y2 - y1)) * fh / H), fh - 1)
            d = field[:, fy, fx]
            n = np.linalg.norm(d)
            if n >= 0.25:
                arrows.append([round(u, 4), round(v, 4), *np.round(d / n, 4).tolist()])
    geo = {
        "image": os.path.basename(IMG),
        "image_size": [W, H],
        "roi_top_y": int(H * (1.0 - BOTTOM_FRAC)) + 1,                # 路一下部 ROI 的第一行(与 fit_ground_gravity 同判据)
        "crops": {k: {"box": v[:4], "size": v[4]} for k, v in CROPS.items()},
        "inlier_ratio": float(est.inlier_ratio),
        "delta_theta_deg": float(np.degrees(np.arccos(np.clip(abs(dot), 0, 1)))),
        "g1": np.round(g1 / np.linalg.norm(g1), 6).tolist(),   # 路一重力(向上, 相机系 x右 y下 z前)
        "g2": np.round(g2 / np.linalg.norm(g2), 6).tolist(),   # 路二重力
        "field_arrows": arrows,                                # [u, v, dx, dy]: 裁剪框内归一化位置 + 图像系"上"方向单位向量
    }
    with open(os.path.join(OUT, "route_331_geometry.json"), "w", encoding="utf-8") as f:
        json.dump(geo, f, ensure_ascii=False, indent=1)
    print(f"已生成: route_331_{{input,plane,field}}.jpg + 三个 _crop 版本 + route_331_geometry.json"
          f"(场箭头 {len(arrows)}/{NF[0] * NF[1]}) → {OUT}")


if __name__ == "__main__":
    main()
