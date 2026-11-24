# _test_oxygen3d.py 融合验证(桩注入): bbox哨兵 / 2D报警立即复核 / 巡逻周期 / 接口兼容
#                          + 分割质量门禁单测 / 巡逻连续确认 / 门禁拦截退哨兵
import logging
import sys
import time
import types

import numpy as np

sys.path.insert(0, ".")

from inference.backend_base import Detection
from trigger.factory import create_strategy

logging.basicConfig(level=logging.INFO)

FRAME = np.zeros((480, 640, 3), np.uint8)


def det(bbox, conf=0.9, name="oxygen_tank", obb=None):
    return Detection(class_id=0, class_name=name, confidence=conf, bbox=tuple(bbox), obb=obb)


# ---------- 门禁单元测试: 真 tipping.py 按文件路径加载(不经 verify3d 包,避免拉起 torch 权重) ----------
import cv2
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "tipping_real", Path(__file__).parent / "verify3d" / "tipping.py"
)
_tipping = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tipping)
REAL_GATE = _tipping.seg_quality_gate
REAL_POLY = _tipping.obb_polygon

GATE_OBB = (320.0, 240.0, 80.0, 400.0, 0.0)  # 竖直 OBB: 80 宽 × 400 高


def fill_obb(obb, shape=(480, 640)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [REAL_POLY(obb).astype(np.int32)], 1)
    return m


ok, g = REAL_GATE(fill_obb(GATE_OBB), GATE_OBB)  # 干净分割: mask 即 OBB 多边形本身
assert ok and g["coverage"] > 0.95 and g["in_obb"] > 0.95, f"干净分割应通过: {g}"

m = np.zeros((480, 640), np.uint8)                # 泄漏: 窄瓶条 + 45° 斜带横穿(SAM3 框外泄漏形态)
m[50:430, 300:340] = 1
cv2.line(m, (0, 480), (640, 0), 1, 60)
ok, g = REAL_GATE(m, GATE_OBB)
assert not ok and "泄漏" in g["reason"], f"框外泄漏应拒: {g}"

m = fill_obb(GATE_OBB)                            # 部分可见: 只剩顶部一小段 → 覆盖率不足
m[140:, :] = 0
ok, g = REAL_GATE(m, GATE_OBB)
assert not ok and "覆盖率" in g["reason"], f"部分可见应拒: {g}"

MIS_OBB = (320.0, 240.0, 400.0, 80.0, 0.6)        # 轴向不一致: mask 主轴与 OBB 长轴差 ~80°
m = np.zeros((480, 640), np.uint8)
cv2.fillPoly(m, [REAL_POLY((320.0, 240.0, 400.0, 80.0, 2.0)).astype(np.int32)], 1)
ok, g = REAL_GATE(m, MIS_OBB)
assert not ok and "轴向偏差" in g["reason"], f"轴向不一致应拒: {g}"

m = fill_obb(GATE_OBB)                            # 框外小块: OBB 外角上方块应被裁掉,不误伤
m[0:100, 0:100] = 1
ok, g = REAL_GATE(m, GATE_OBB)
assert ok and g["coverage"] > 0.9, f"框外小块应被裁剪: {g}"

ok, g = REAL_GATE(fill_obb((320.0, 240.0, 6.0, 8.0, 0.0)), (320.0, 240.0, 6.0, 8.0, 0.0))
assert not ok, f"极小 OBB 应拒: {g}"
print("门禁单测 通过: 干净分割/框外泄漏/部分可见/轴向不一致/框外小块/极小OBB")

# ---------- 共线合并单测: 真 tipping.merge_collinear_segments ----------
REAL_MERGE = _tipping.merge_collinear_segments
_rng = np.random.RandomState(0)
_z = np.linspace(1.0, 3.0, 100)


def _z_segment(offset):
    base = np.column_stack([np.zeros(100), np.zeros(100), _z + offset])
    return base + _rng.normal(scale=0.01, size=(100, 3))


SEG_A = _z_segment(0.0)                        # z 轴下段
SEG_B = _z_segment(1.5)                        # z 轴上段(同瓶被隔断)
cl = REAL_MERGE([SEG_A, SEG_B])
assert len(cl) == 1 and len(cl[0]) == 200, f"共线两段应合并为一簇: {len(cl)}"
SEG_C = SEG_A + np.array([5.0, 0.0, 0.0])  # 并排"另一瓶": 轴平行但质心连线垂直于轴
cl2 = REAL_MERGE([SEG_A, SEG_C])
assert len(cl2) == 2, f"并排两段不应合并: {len(cl2)}"
cl3 = REAL_MERGE([SEG_A])
assert len(cl3) == 1 and len(cl3[0]) == 100, "单段应原样返回"
print("共线合并单测 通过: 同瓶隔断合并/并排瓶不合并/单段原样")


sys.modules["verify3d"] = None  # 用例1: 强制 import 失败路径(避免真实权重加载干扰后续用例)


def make_strategy(**kw):
    kw.setdefault("confidence", 0.7)
    kw.setdefault("angle_threshold", 45.0)
    kw.setdefault("bbox_ratio", 2.0)
    kw.setdefault("elongation_min", 2.0)
    return create_strategy("oxygen_tank_fallen_3d", **kw)


LYING_BBOX = (100, 300, 400, 360)     # 宽300高60 → ratio 0.2 < 0.5 → bbox 哨兵报警
STANDING_BBOX = (100, 100, 140, 400)  # 宽40高300 → ratio 7.5 → bbox 不报警
LYING = det(LYING_BBOX)
STANDING = det(STANDING_BBOX)
STANDING_OBB = det(STANDING_BBOX, obb=(120.0, 250.0, 60.0, 310.0, 0.05))

# ---------- 用例1: verify3d 依赖缺失 → 纯 bbox 哨兵 ----------
s = make_strategy()
assert s.evaluate([LYING, STANDING], frame=FRAME) is True
desc = s.describe([LYING, STANDING])
assert all(r["src"] == "bbox" for r in desc["reasons"])
assert s.evaluate([STANDING], frame=FRAME) is False
print("用例1 通过: 管线缺失 → bbox 哨兵正常判定")

# ---------- 假管线(3D 恒判倒伏 88.4°/κ=14) ----------
fake = types.ModuleType("verify3d")


class FakeEst:
    ground_fit_ok = True
    inlier_ratio = 0.72
    valid = np.ones((480, 640), bool)
    refresh_count = 0
    def __init__(self, *a, **k):   # 生产侧 MoGeGravity(device=resolve_device())
        pass
    def calibrate(self, frames):
        return self
    def refresh(self, frame):
        FakeEst.refresh_count += 1
        return None
    def points_in_mask(self, mask, margin=None):
        return np.random.rand(200, 3)


class FakeSeg:
    mode = "rect"  # "rect"=干净矩形 mask;"diag"=叠加 45° 斜带模拟遮挡污染
    def masks_for_boxes(self, frame, boxes):
        out = []
        for (x1, y1, x2, y2) in boxes:
            m = np.zeros(frame.shape[:2], np.uint8)
            m[max(y1, 0):y2, max(x1, 0):x2] = 1
            if FakeSeg.mode == "diag":
                cv2.line(m, (0, 480), (640, 0), 1, 60)
            out.append(m.astype(bool))
        return out


class FakeJudge:
    angle3d = (True, 88.4, 14.0)   # 3D 恒判倒伏
    obb2d = (False, 10.0)          # 2D OBB 哨兵恒判不倒
    def __init__(self, gravity, angle_thresh, *a, **k):
        pass
    def judge_by_3d(self, pts, elongation_min=2.0):
        return FakeJudge.angle3d
    def judge_by_obb(self, cx, cy, w, h, r):
        return FakeJudge.obb2d
    def judge_by_mask(self, mask):
        return None, None, None


fake.MoGeGravity = FakeEst
fake.Sam3Segmenter = FakeSeg
fake.TippingJudge = FakeJudge
fake.split_mask_components = lambda mask: [mask.astype(bool)]
fake.merge_collinear_segments = REAL_MERGE   # _judge_one 内 from verify3d import 需要
fake.obb_polygon = REAL_POLY          # _judge_one 内 from verify3d import 惰性导入需要
fake.seg_quality_gate = REAL_GATE
# NPU 适配后 _build 还会 from verify3d.gravity import resolve_device → 补假子模块
fake_grav = types.ModuleType("verify3d.gravity")
fake_grav.resolve_device = lambda *a, **k: "cpu"
fake.resolve_device = fake_grav.resolve_device
sys.modules["verify3d.gravity"] = fake_grav
sys.modules["verify3d"] = fake


def prime(s, frame=FRAME):
    """手动跑一次初始化线程并等它完成(测试用)。"""
    s._start_pipeline_init(frame)
    for _ in range(100):
        if s._pipe is not None or s._pipe_failed:
            break
        time.sleep(0.05)
    assert s._pipe is not None, "假管线初始化超时"


# ---------- 用例2: 2D 哨兵报警 → 立即 3D 复核(同一报警情节只复核一次) ----------
s2 = make_strategy(refresh_interval=60.0)
prime(s2)
t = s2.evaluate([LYING], frame=FRAME)          # bbox 报警 + OBB 2D 不报 → 立即复核
assert t is True
r = s2.describe([LYING])["reasons"][0]
assert r["src"] == "3D" and "88.4" in r["reason"], f"应立即 3D 复核: {r}"
n_refresh = FakeEst.refresh_count
t = s2.evaluate([LYING], frame=FRAME)          # 同一报警情节第二帧: 不再复核
assert t is True                                # 2D 哨兵仍报警 → 仍触发
r = s2.describe([LYING])["reasons"][0]
assert r["src"] == "bbox" and FakeEst.refresh_count == n_refresh, "同一情节不应重复 3D 复核"
print("用例2 通过: 2D 报警立即 3D 复核一次,情节内不重复")

# ---------- 用例3: 巡逻周期到点自动跑 3D(2D 未报警也能兜盲区) ----------
s3 = make_strategy(refresh_interval=60.0)
prime(s3)
s3._last_3d = float("-inf")                     # 强制巡逻到期
t = s3.evaluate([STANDING_OBB], frame=FRAME)    # 2D 哨兵(OBB)不报警,但巡逻到期
r = s3.describe([STANDING_OBB])["reasons"][0]
assert r["src"] == "3D", f"巡逻到期应跑 3D: {r}"
print("用例3 通过: 巡逻周期到点自动 3D(兜 2D 盲区)")

# ---------- 用例4: 2D 报警解除后复位,下次报警再复核 ----------
s4 = make_strategy(refresh_interval=60.0)
prime(s4)
s4.evaluate([LYING], frame=FRAME)               # 报警 → 复核
s4.evaluate([STANDING], frame=FRAME)            # 解除 → 复位
n_refresh = FakeEst.refresh_count
s4.evaluate([LYING], frame=FRAME)               # 再次报警 → 应再复核
assert FakeEst.refresh_count == n_refresh + 1, "新报警情节应重新触发复核"
print("用例4 通过: 报警解除复位,新情节重新复核")

# ---------- 用例5: 异步初始化——管线未就绪时 bbox 回答,不阻塞 ----------
s5 = make_strategy(refresh_interval=60.0)
t0 = time.time()
t = s5.evaluate([STANDING], frame=FRAME)        # 首帧: 初始化线程刚启动,管线未就绪
assert time.time() - t0 < 1.0, "首帧评估不应被权重加载阻塞"
assert s5._init_started, "应已启动后台初始化"
print("用例5 通过: 异步初始化不阻塞首帧")

# ---------- 用例6: 旧策略接口兼容 ----------
nb = create_strategy("no_belt", confidence=0.7)
belt = Detection(class_id=1, class_name="no_belt", confidence=0.9, bbox=(0, 0, 10, 10))
assert nb.evaluate([belt]) is True and nb.evaluate([belt], frame=FRAME) is True
print("用例6 通过: 旧策略兼容")

# ---------- 用例7: 巡逻轮(无2D证据)3D 报警需连续 patrol_confirm_rounds 轮一致 ----------
FakeJudge.angle3d = (True, 88.4, 14.0)
FakeSeg.mode = "rect"
s7 = make_strategy(refresh_interval=0.0)        # 巡逻恒到期; 默认 patrol_confirm_rounds=2
prime(s7)
t = s7.evaluate([STANDING_OBB], frame=FRAME)    # 哨兵(OBB)判站立,巡逻3D判倒 → 第1轮被压住
assert t is False, "第1轮巡逻3D报警应待确认"
r = s7.describe([STANDING_OBB])["reasons"][0]
assert r["src"] == "3D" and "巡逻第1/2轮" in r["reason"], f"应标注待确认: {r}"
t = s7.evaluate([STANDING_OBB], frame=FRAME)    # 第2轮连续一致 → 生效
assert t is True, "第2轮连续一致应生效"
r = s7.describe([STANDING_OBB])["reasons"][0]
assert r["src"] == "3D" and "待连续确认" not in r["reason"], f"生效后不应带待确认: {r}"
s7b = make_strategy(refresh_interval=0.0, patrol_confirm_rounds=1)
prime(s7b)
assert s7b.evaluate([STANDING_OBB], frame=FRAME) is True, "rounds=1 应恢复旧行为(首轮即生效)"
print("用例7 通过: 巡逻轮 3D 报警连续两轮一致才生效,rounds=1 旧行为")

# ---------- 用例8: 分割质量门禁拦截 → 退回哨兵结论 ----------
FakeSeg.mode = "diag"
s8 = make_strategy(refresh_interval=0.0)
prime(s8)
t = s8.evaluate([STANDING_OBB], frame=FRAME)
assert t is False, "门禁拦截后不应报警"
r = s8.describe([STANDING_OBB])["reasons"][0]
assert r["src"] == "2D" and "3D跳过(分割质量不足" in r["reason"], f"应退回哨兵: {r}"
print("用例8 通过: 遮挡污染被门禁拦截,退回哨兵结论")

print("\n全部融合验证通过")
