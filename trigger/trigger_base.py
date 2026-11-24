# trigger/trigger_base.py
from abc import ABC, abstractmethod
from inference.backend_base import Detection


class BaseTriggerStrategy(ABC):
    """
    触发策略基类。
    每个场景实现一个子类，StreamWorker 只调 evaluate()。
    """

    @abstractmethod
    def evaluate(self, detections: list[Detection], frame=None) -> bool:
        """判断是否触发告警。

        detections: 当帧检测结果;frame: 当帧图像(BGR,可选)。
        仅几何类策略(如氧气瓶 3D 倒伏)需要 frame,其余忽略即可。
        """
        ...

    def get_triggered_detections(self, detections: list[Detection]) -> list[Detection]:
        """
        返回真正触发告警的那部分检测框（用于 event_detections / 推送 MQ）。
        默认实现：全部返回
        每个策略按各自触发条件重写，只返回命中的框。
        """
        return detections

    def describe(self, detections: list[Detection]) -> dict:
        """
        返回本次报警的触发条件与具体原因（用于日志/落盘溯源）。
        默认实现：置信度达标即触发，给出每个命中目标的原因。
        子类有更复杂的判定逻辑（如关键点/几何判断）时重写。
        """
        conf_threshold = getattr(self, "confidence", None)
        reasons = []
        for d in self.get_triggered_detections(detections):
            if conf_threshold is not None:
                reason = f"置信度{d.confidence:.3f}≥阈值{conf_threshold}"
            else:
                reason = f"命中{d.class_name}"
            reasons.append({
                "class_name": d.class_name,
                "confidence": round(d.confidence, 3),
                "reason": reason,
            })
        return {
            "strategy": type(self).__name__,
            "params": dict(vars(self)),
            "reasons": reasons,
        }