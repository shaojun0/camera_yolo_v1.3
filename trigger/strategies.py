# trigger/strategies.py
import math

from inference.backend_base import Detection
from trigger.trigger_base import BaseTriggerStrategy


class NoBeltStrategy(BaseTriggerStrategy):
    def __init__(self, confidence: float = 0.7):
        self.confidence = confidence

    def evaluate(self, detections: list[Detection], frame=None) -> bool:
        return any(
            d.class_name == "no_belt" and d.confidence >= self.confidence
            for d in detections
        )

    def get_triggered_detections(self, detections: list[Detection]) -> list[Detection]:
        return [
            d for d in detections
            if d.class_name == "no_belt" and d.confidence >= self.confidence
        ]


class PipeBurstStrategy(BaseTriggerStrategy):
    def __init__(self, confidence: float = 0.8):
        self.confidence = confidence

    def evaluate(self, detections: list[Detection], frame=None) -> bool:
        return any(
            d.class_name == "pipe_burst" and d.confidence >= self.confidence
            for d in detections
        )

    def get_triggered_detections(self, detections: list[Detection]) -> list[Detection]:
        return [
            d for d in detections
            if d.class_name == "pipe_burst" and d.confidence >= self.confidence
        ]

class OxygenTankFallenStrategy(BaseTriggerStrategy):
    """氧气瓶倒伏检测策略

    优先使用 pose 模型的关键点，两层判断：
    1. 瓶底在瓶头上方（图像坐标 y 越小越靠上）→ 瓶身倒置，必定倒伏，直接报警
    2. 瓶底->瓶头连线与竖直方向的夹角超过阈值即判定倒伏
    若检测结果无关键点（detect 模型），退回 bbox 宽高比判断。
    """

    # 关键点语义约定（按 class_id 或名称匹配，具体顺序以训练数据为准）
    KPT_HEAD_IDX = 0   # 瓶头
    KPT_BOTTOM_IDX = 1  # 瓶底

    def __init__(
        self,
        confidence: float = 0.7,
        angle_threshold: float = 45.0,  # 与竖直方向夹角超过该值判定倒伏
        bbox_ratio: float = 2.0,        # detect 兜底：宽/高超过该值判定倒伏
    ):
        self.confidence = confidence
        self.angle_threshold = angle_threshold
        self.bbox_ratio = bbox_ratio

    def _fall_reason(self, d: Detection) -> str | None:
        """
        判定是否倒伏并返回触发原因（记录具体走了哪条判定路径和实际数值）。
        未倒伏返回 None。判定逻辑与原 _is_fallen 完全一致。
        """
        if d.class_name != "oxygen_tank" or d.confidence < self.confidence:
            return None

        # pose 模型：用瓶头/瓶底关键点判断
        if d.has_keypoints and len(d.keypoints) > self.KPT_BOTTOM_IDX:
            head = d.keypoints[self.KPT_HEAD_IDX]
            bottom = d.keypoints[self.KPT_BOTTOM_IDX]
            if head.confidence >= self.confidence and bottom.confidence >= self.confidence:
                # 第一层：瓶底在瓶头上方（y 越小越靠上）→ 瓶身倒置，必定倒伏
                if bottom.y < head.y:
                    return f"倒置：瓶底y={bottom.y:.1f}在瓶头y={head.y:.1f}上方（关键点判定）"
                # 第二层：瓶底->瓶头向量与竖直向上方向 (0, -1) 的夹角
                dx = head.x - bottom.x
                dy = head.y - bottom.y
                norm = math.hypot(dx, dy)
                if norm < 1e-6:  # 两点重合，数据异常，视为未倒
                    return None
                # cos_angle = 向量点乘竖直向上单位向量 / 模长；归一化坐标 y 向下为正
                cos_angle = (-dy) / norm
                angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))
                if angle > self.angle_threshold:
                    return f"倾角{angle:.1f}°超过阈值{self.angle_threshold}°（关键点判定）"
                return None

        # detect 模型兜底：宽高比
        x1, y1, x2, y2 = d.bbox
        width = x2 - x1
        height = y2 - y1
        ratio = width / height
        if ratio > self.bbox_ratio:
            return f"宽高比{ratio:.2f}超过阈值{self.bbox_ratio}（bbox兜底判定）"
        return None

    def _is_fallen(self, d: Detection) -> bool:
        return self._fall_reason(d) is not None

    def evaluate(self, detections: list[Detection], frame=None) -> bool:
        return any(self._is_fallen(d) for d in detections)

    def get_triggered_detections(self, detections: list[Detection]) -> list[Detection]:
        return [d for d in detections if self._is_fallen(d)]

    def describe(self, detections: list[Detection]) -> dict:
        """氧气瓶专用：记录每只瓶实际命中的判定路径与数值"""
        reasons = [
            {
                "class_name": d.class_name,
                "confidence": round(d.confidence, 3),
                "reason": reason,
            }
            for d in detections
            if (reason := self._fall_reason(d)) is not None
        ]
        return {
            "strategy": type(self).__name__,
            "params": dict(vars(self)),
            "reasons": reasons,
        }

    
class NoHelmetStrategy(BaseTriggerStrategy):
    def __init__(self, confidence: float = 0.8):
        self.confidence = confidence

    def evaluate(self, detections: list[Detection], frame=None) -> bool:
        return any(
            d.class_name == "head" and d.confidence >= self.confidence
            for d in detections
        )

    def get_triggered_detections(self, detections: list[Detection]) -> list[Detection]:
        return [
            d for d in detections
            if d.class_name == "head" and d.confidence >= self.confidence
        ]

if __name__ == "__main__":
    pass