# _eval_resnet_experiment.py — 论文 ResNet101(MultiHead, orientation 头) 的 GT 裁图评测。
# 协议与几何链完全一致:GT 框裁图 → 分类;预测倒伏=fallen(orientation argmax=1)。
# 复刻论文 Inference_cylinders.py 的原始行为:cv2 BGR 裁图 → ToPILImage(当 RGB) → 224 → ImageNet 归一化;
# --rgb 做通道顺序对照(BGR→RGB 后再进 transform)。
# 指标口径与文献[3]混淆矩阵一致:FN=倒伏判站立+判未知, FP=站立判倒伏+未知GT判倒伏。
# 运行(项目根, camera env):
#   D:/anaconda/envs/camera/python.exe _eval_resnet_experiment.py                 # experiment 域内
#   D:/anaconda/envs/camera/python.exe _eval_resnet_experiment.py --rgb --out eval_work/resnet_cylinders_val_eval.json \
#       --images "D:/PycharmProjects/yolo_26/ultralytics/datasets/CylinDeRS_v1_OD_yolo/val/images" \
#       --labels "D:/PycharmProjects/yolo_26/ultralytics/datasets/CylinDeRS_v1_OD_yolo/val/labels"

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# --- pretrainedmodels shim:免装包,torchvision resnet101 补 features 接口(权重来自 checkpoint) ---
import types

import torch.nn as nn
import torchvision.models as tvm


def _resnet101(pretrained=None):
    # 对齐 pretrainedmodels 的命名:fc→last_linear,features 为实例方法(非子模块,
    # 不产生 model.features.* 权重名),使 state_dict 键与论文 checkpoint 严格一致
    m = tvm.resnet101(weights=None)
    m.last_linear = m.fc
    del m.fc

    def features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)

    import types as _t
    m.features = _t.MethodType(features, m)
    return m


_pm = types.ModuleType("pretrainedmodels")
_pm.__dict__["resnet101"] = _resnet101
sys.modules["pretrainedmodels"] = _pm

PAPER_REPO = r"D:\load\下载\M4d_site_Cylidners_paper"
sys.path.insert(0, PAPER_REPO)

IMG_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\experiment\val\images"
LBL_DIR = r"D:\PycharmProjects\yolo_26\ultralytics\datasets\experiment\val\labels"
OUT_PATH = r"F:\project\camera_yolo_v1.3\eval_work\resnet_experiment_eval.json"
CLS_FALLEN, CLS_STANDING, CLS_UNKNOWN = 0, 1, 2  # 两套数据集 YOLO txt 语义相同(0=fallen 1=standing 2=unknown)
# ResNet orientation 头编码(Helpers/num_list_orientation.pkl): standing=0, fallen=1, unknown=2
ORI_LABELS = {0: "standing", 1: "fallen", 2: "unknown_orientation"}


def main():
    import joblib
    import torchvision.transforms as transforms
    from Helpers.models import MultiHeadResNet101

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=PAPER_REPO)
    ap.add_argument("--ckpt", default=os.path.join(PAPER_REPO, "Models", "ResNet101", "best.pth"))
    ap.add_argument("--images", default=IMG_DIR)
    ap.add_argument("--labels", default=LBL_DIR)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--rgb", action="store_true", help="BGR→RGB 后再进 transform(通道顺序对照)")
    ap.add_argument("--square", action="store_true", help="裁图先补成正方形(短边两侧各补均值)再缩放,保持长宽比")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("加载 ResNet101 ...")
    model = MultiHeadResNet101(pretrained=False, requires_grad=False)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    num_ori = joblib.load(os.path.join(args.repo, "Helpers", "num_list_orientation.pkl"))
    print("orientation 编码:", num_ori)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def find_img(stem):
        for e in exts:
            p = os.path.join(args.images, stem + e)
            if os.path.exists(p):
                return p
        return None

    # 收集全部 GT 裁图
    jobs = []  # (stem, gt_cls, box)
    pad_mean = None  # --square 时延迟计算的全局填充色(首图 BGR 均值)

    def square_pad(crop):
        h, w = crop.shape[:2]
        if h == w:
            return crop
        s = max(h, w)
        canvas = np.full((s, s, 3), pad_mean, np.uint8)
        y0, x0 = (s - h) // 2, (s - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = crop
        return canvas

    for lbl in sorted(glob.glob(os.path.join(args.labels, "*.txt"))):
        stem = os.path.splitext(os.path.basename(lbl))[0]
        img_path = find_img(stem)
        if img_path is None:
            continue
        img = cv2.imread(img_path)
        if img is None:
            print(f"[跳过] 读不到: {img_path}")
            continue
        if args.rgb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if pad_mean is None:
            pad_mean = img.reshape(-1, 3).mean(axis=0).astype(np.uint8).tolist()
        H, W = img.shape[:2]
        for line in open(lbl, encoding="utf-8"):
            p = line.split()
            if len(p) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in p[1:])
            x1 = max(0, int((cx - bw / 2) * W))
            y1 = max(0, int((cy - bh / 2) * H))
            x2 = min(W, int((cx + bw / 2) * W))
            y2 = min(H, int((cy + bh / 2) * H))
            if x2 <= x1 or y2 <= y1:
                continue
            jobs.append((stem, img, int(p[0]), (x1, y1, x2, y2)))
    if args.square:
        jobs = [(s, square_pad(im[y1:y2, x1:x2]), g, None)
                for s, im, g, (x1, y1, x2, y2) in jobs]
    print(f"GT 框 {len(jobs)} 个 → 分类")

    t0 = time.time()
    preds = []
    for i in range(0, len(jobs), args.batch):
        chunk = jobs[i:i + args.batch]
        if args.square:
            batch = torch.stack([transform(crop) for _s, crop, _g, _b in chunk]).to(device)
        else:
            batch = torch.stack([
                transform(img[y1:y2, x1:x2]) for _stem, img, _g, (x1, y1, x2, y2) in chunk
            ]).to(device)
        with torch.no_grad():
            out1, out2, out3 = model(batch)
            ori = out3.softmax(dim=1).argmax(dim=1).cpu().tolist()
        for entry, oi in zip(chunk, ori):
            preds.append({"stem": entry[0], "gt_cls": entry[2],
                          "pred_label": ORI_LABELS[oi], "pred_ori": oi})
        if (i // args.batch) % 5 == 0:
            print(f"  [{i + len(chunk)}/{len(jobs)}] {time.time() - t0:.0f}s")

    # 混淆矩阵(fallen 为正类;口径同文献[3]正文矩阵:FN=倒伏→站立/未知, FP=站立/未知GT→倒伏)
    rows = ("站立", "倒伏", "未知")
    m = {r: {"站立": 0, "倒伏": 0, "未知": 0} for r in rows}
    for r in preds:
        row = {CLS_FALLEN: "倒伏", CLS_STANDING: "站立", CLS_UNKNOWN: "未知"}[r["gt_cls"]]
        col = {"fallen": "倒伏", "standing": "站立", "unknown_orientation": "未知"}[r["pred_label"]]
        m[row][col] += 1
    tp = m["倒伏"]["倒伏"]
    fp = m["站立"]["倒伏"] + m["未知"]["倒伏"]
    fn = m["倒伏"]["站立"] + m["倒伏"]["未知"]
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F1 = 2 * P * R / max(P + R, 1e-9)

    print(f"\n【ResNet101 论文基线】(GT 裁图协议, fallen 为正类, 通道={'RGB' if args.rgb else 'BGR'})")
    for row in rows:
        c = m[row]
        tot = sum(c.values())
        if tot == 0:
            continue
        print(f"{row:6s} 站立{c['站立']:>5d} 倒伏{c['倒伏']:>5d} 未知{c['未知']:>4d} 合计{tot:>5d} 行召回{c[row]/tot:.1%}")
    print(f"→ tp,fp,fn = {tp}, {fp}, {fn}   P={P:.4f} R={R:.4f} F1={F1:.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"n_boxes": len(jobs), "rgb": bool(args.rgb), "confusion": m,
               "tp": tp, "fp": fp, "fn": fn,
               "P": round(P, 4), "R": round(R, 4), "F1": round(F1, 4),
               "elapsed_s": round(time.time() - t0, 1),
               "preds": preds}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
