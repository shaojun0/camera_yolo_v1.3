# _test_obb_parse.py OBB 解析修复验证(桩注入,不依赖 torch 推理)
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, ".")

from inference.backend_base import Detection, parse_result

NAMES = {0: "oxygen_tank"}


def fake_obb_result(n, with_boxes=False):
    """构造假 Results: ultralytics OBB 行为——boxes=None, obb 为 (N,7) [cx,cy,w,h,r,conf,cls]。"""
    if n == 0:
        obb_data = np.zeros((0, 7), np.float32)
    else:
        obb_data = np.array(
            [[100, 200, 80, 300, 0.17, 0.91, 0], [400, 150, 60, 200, -0.35, 0.85, 0]][:n],
            np.float32,
        )

    class FakeOBB:
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            row = self.data[i]
            cx, cy, w, h, r = row[:5]
            # 轴对齐包络(简化: 不做真旋转,只验解析链路)
            half = max(w, h) / 2
            xyxy = np.array([[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]], np.float32)
            return SimpleNamespace(
                cls=np.array(row[6]), conf=np.array(row[5]),
                xyxy=xyxy, xywhr=np.array([row[:5]], np.float32),
            )

    return SimpleNamespace(
        names=NAMES,
        boxes=SimpleNamespace(...) if with_boxes else None,
        obb=FakeOBB(obb_data) if n >= 0 else None,
    )


# --- 用例1: OBB 正常解析(boxes=None 不再崩) ---
r = fake_obb_result(2)
dets = parse_result(r, "obb")
assert len(dets) == 2, f"应解析出 2 个检测, 实际 {len(dets)}"
d0 = dets[0]
assert d0.class_name == "oxygen_tank" and abs(d0.confidence - 0.91) < 1e-6
assert d0.bbox == (60, 50, 140, 350), f"bbox 应为轴对齐包络, 实际 {d0.bbox}"
assert d0.obb is not None and len(d0.obb) == 5 and abs(d0.obb[4] - 0.17) < 1e-6
assert d0.task == "obb"
print("用例1 通过: OBB(boxes=None) 解析出包络 bbox + obb 字段")

# --- 用例2: OBB 空检出 ---
dets = parse_result(fake_obb_result(0), "obb")
assert dets == [], "OBB 空检出应返回空列表"
print("用例2 通过: OBB 空检出 → 空列表")

# --- 用例3: boxes 与 obb 双 None 不崩 ---
r = SimpleNamespace(names=NAMES, boxes=None, obb=None)
assert parse_result(r, "detect") == []
print("用例3 通过: 双 None 防御 → 空列表不崩")

# --- 用例4: task=None 自动推断 obb ---
r = fake_obb_result(1)
dets = parse_result(r, None)
assert len(dets) == 1 and dets[0].task == "obb"
print("用例4 通过: task=None 自动推断 obb")

# --- 用例5: detect 模型回归不变(boxes 正常迭代) ---
class FakeBoxes:
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        row = self.data[i]
        return SimpleNamespace(
            cls=np.array(row[0]), conf=np.array(row[1]),
            xyxy=np.array([row[2:]], np.float32),
        )

r = SimpleNamespace(
    names=NAMES, masks=None, keypoints=None,
    boxes=FakeBoxes(np.array([[0, 0.8, 10.0, 20.0, 30.0, 40.0]], np.float32)),
)
dets = parse_result(r, "detect")
assert len(dets) == 1 and dets[0].bbox == (10, 20, 30, 40) and dets[0].obb is None
print("用例5 通过: detect 回归不变(obb=None)")

print("\nOBB 解析修复验证全部通过")
