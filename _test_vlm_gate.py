# _test_vlm_gate.py VLM 二次复核关卡验证(桩注入): 放行/拦截/fail-open/payload 合并
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, ".")

import cv2

from core.frame_buffer import Clip, FrameEntry
from output.vlm_gate import VLMReviewGate

FRAME = np.zeros((64, 64, 3), np.uint8)


def make_clip(event_code="DFB0004", camera_id="cam_test"):
    entry = FrameEntry(frame=FRAME, detections=[], timestamp=1234.5)
    return Clip(
        camera_id=camera_id,
        event_detections=[],
        trigger_frame=entry,
        frames=[entry],
        event_code=event_code,
        event_name="氧气瓶倒伏",
        algorithm_name="氧气瓶倒伏识别算法",
    )


class FakeReviewer:
    """替 OxygenVLMReviewer: 按构造参数回固定结论/抛异常。"""

    def __init__(self, verdict=None, exc=None):
        self.verdict = verdict if verdict is not None else {"tipped": True}
        self.exc = exc
        self.calls = 0

    def review_frame_bgr(self, frame):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.verdict


def make_config(enabled=True, event_codes=None):
    cfg = {
        "vlm_review": {
            "enabled": enabled,
            "base_url": "http://127.0.0.1:9/v1",
            "model": "test-model",
            "timeout": 5,
            "event_codes": event_codes if event_codes is not None else ["DFB0004"],
        }
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)
    return path


tmpdir = tempfile.mkdtemp(prefix="vlm_gate_test_")

# ---------- 1: disabled → 全放行(skipped),甚至不构造 reviewer ----------
gate = VLMReviewGate(make_config(enabled=False), blocked_dir=tmpdir)
assert gate.reviewer is None, "disabled 时不应构造 reviewer"
ok, fields = gate.check(make_clip(), FRAME)
assert ok is True and fields["vlm_confirmed"] == "skipped", f"disabled 应放行: {fields}"
print("用例1 通过: disabled → 全放行")

# ---------- 2: enabled 但 event_code 不在列表 → 放行 skipped ----------
gate = VLMReviewGate(make_config(event_codes=["DFB9999"]), blocked_dir=tmpdir)
gate.reviewer = FakeReviewer()  # 若被调用会返回 tipped=True,不应被触发
ok, fields = gate.check(make_clip(event_code="DFB0001"), FRAME)
assert ok is True and fields["vlm_confirmed"] == "skipped", f"事件码不符应放行: {fields}"
assert gate.reviewer.calls == 0, "事件码不符不应调用 VLM"
print("用例2 通过: 事件码不在列表 → 放行且不调 VLM")

# ---------- 3: VLM 确认倒伏 → 放行,字段齐全 ----------
gate = VLMReviewGate(make_config(), blocked_dir=tmpdir)
gate.reviewer = FakeReviewer(verdict={
    "tipped": True, "total_tanks": 2, "tipped_count": 1,
    "confidence": "high", "reason": "画面左侧一瓶横躺",
})
ok, fields = gate.check(make_clip(), FRAME)
assert ok is True and fields["vlm_confirmed"] is True, f"确认倒伏应放行: {fields}"
assert fields["vlm_reason"] == "画面左侧一瓶横躺" and fields["vlm_tanks"] == 2
print("用例3 通过: VLM 确认倒伏 → 放行")

# ---------- 4: VLM 不认可 → 拦截,blocked 帧落盘 ----------
gate = VLMReviewGate(make_config(), blocked_dir=tmpdir)
gate.reviewer = FakeReviewer(verdict={
    "tipped": False, "total_tanks": 1, "tipped_count": 0,
    "confidence": "high", "reason": "两瓶均直立摆放",
})
clip = make_clip()
ok, fields = gate.check(clip, FRAME)
assert ok is False and fields["vlm_confirmed"] is False, f"未确认应拦截: {fields}"
blocked = list(Path(tmpdir).glob("cam_test_1234.50_blocked.jpg"))
assert len(blocked) == 1, f"拦截帧应落盘: {list(Path(tmpdir).iterdir())}"
assert clip.vlm_review is None or clip.vlm_review is not fields, "check 不应自行写 clip(由 worker 写)"
print("用例4 通过: 未确认倒伏 → 拦截 + blocked 帧落盘")

# ---------- 5: VLM 调用异常 → fail-open 放行标 error ----------
gate = VLMReviewGate(make_config(), blocked_dir=tmpdir)
gate.reviewer = FakeReviewer(exc=ConnectionError("connection refused"))
ok, fields = gate.check(make_clip(), FRAME)
assert ok is True and fields["vlm_confirmed"] == "error", f"异常应放行: {fields}"
print("用例5 通过: VLM 异常 → fail-open 放行")

# ---------- 6: VLM 返回无法解析 → fail-open 放行标 error ----------
gate = VLMReviewGate(make_config(), blocked_dir=tmpdir)
gate.reviewer = FakeReviewer(verdict={"parse_error": True, "raw": "模型输出不是JSON"})
ok, fields = gate.check(make_clip(), FRAME)
assert ok is True and fields["vlm_confirmed"] == "error", f"解析失败应放行: {fields}"
print("用例6 通过: 解析失败 → fail-open 放行")

# ---------- 7: Clip.vlm_review → _build_payload 合并进 MQ 字段 ----------
from output.clip_publisher import ClipPublisher

pub = ClipPublisher.__new__(ClipPublisher)   # 跳过 __init__(免 rabbitmq 配置)
pub.label2name = {"oxygen_tank": "氧气瓶倒伏"}
pub.mq_save_dir = tmpdir

clip = make_clip()
clip.vlm_review = {"vlm_confirmed": True, "vlm_reason": "左一瓶横躺", "vlm_confidence": "high", "vlm_tanks": 2}
payload = pub._build_payload(clip)
assert payload["vlm_confirmed"] is True and payload["vlm_reason"] == "左一瓶横躺", f"payload 应合并 VLM 字段: {payload.get('vlm_confirmed')}"
assert payload["eventCode"] == "DFB0004" and payload["trigger_frame_b64"], "原有字段不受影响"
saved_mq = list(Path(tmpdir).glob("cam_test_1234.50_mq.jpg"))
assert len(saved_mq) == 1, "mq 原图照常落盘"

clip2 = make_clip()
payload2 = pub._build_payload(clip2)         # 未复核的 clip 不带 vlm 字段
assert "vlm_confirmed" not in payload2, "无复核结论不应出现 vlm 字段"
print("用例7 通过: payload 合并 VLM 字段,无复核时不带字段")

print("\n全部 VLM 关卡验证通过")
