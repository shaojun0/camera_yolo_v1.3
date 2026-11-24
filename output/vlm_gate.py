# output/vlm_gate.py VLM 二次复核关卡: 3D 判定报警 → 本地大模型盲评标注帧 → 确认倒伏才放行推送。
#
# fail-open 设计: VLM 不可用/超时/解析失败一律放行(payload 标 vlm_confirmed="error"),
# 辅助防线不能成为漏报真倒伏的单点故障。VLM 未确认倒伏的拦截帧另存 media/vlm_blocked/
# 供审计与后续负样本收集;拦截时帧已先落盘 media/alerts/,只是不推 MQ。
import os
import time

import cv2
import yaml

import logging

logger = logging.getLogger(__name__)


class VLMReviewGate:
    """自读 yaml 顶层 vlm_review 块(与 ClipPublisher 读 rabbitmq 同模式)。

    check(clip, alert_frame) -> (是否放行推送, 附进 MQ payload 的字段)。
    """

    def __init__(self, config_path: str, blocked_dir: str = "media/vlm_blocked"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f).get("vlm_review") or {}

        self.enabled = bool(cfg.get("enabled", False))
        self.event_codes = set(cfg.get("event_codes") or [])
        self.blocked_dir = blocked_dir
        os.makedirs(self.blocked_dir, exist_ok=True)

        self.reviewer = None
        if self.enabled:
            from utils.vlm_oxygen_review import OxygenVLMReviewer

            self.reviewer = OxygenVLMReviewer(
                base_url=cfg.get("base_url", ""),
                model=cfg.get("model", ""),
                timeout=int(cfg.get("timeout", 30)),
            )
        logger.info(
            "[VLMGate] %s, event_codes=%s",
            "启用" if self.enabled else "未启用",
            sorted(self.event_codes) or "-",
        )

    def check(self, clip, alert_frame) -> tuple:
        """返回 (是否放行推送, vlm_review 字段 dict)。异常全捕获,不外抛。"""
        if not self.enabled or not self.reviewer:
            return True, {"vlm_confirmed": "skipped"}
        if self.event_codes and getattr(clip, "event_code", "") not in self.event_codes:
            return True, {"vlm_confirmed": "skipped"}

        t0 = time.time()
        try:
            verdict = self.reviewer.review_frame_bgr(alert_frame)
        except Exception as e:
            logger.warning("[VLMGate] VLM 调用异常,放行: %s", e)
            return True, {"vlm_confirmed": "error", "vlm_reason": str(e)[:120]}
        elapsed = time.time() - t0

        if verdict.get("parse_error"):
            logger.warning("[VLMGate] VLM 返回无法解析(%.1fs),放行", elapsed)
            return True, {"vlm_confirmed": "error", "vlm_reason": str(verdict.get("raw", ""))[:120]}

        confirmed = bool(verdict.get("tipped"))
        fields = {
            "vlm_confirmed": confirmed,
            "vlm_reason": str(verdict.get("reason", ""))[:120],
            "vlm_confidence": str(verdict.get("confidence", "")),
            "vlm_tanks": int(verdict.get("total_tanks") or 0),
        }

        if confirmed:
            logger.info("[VLMGate] 确认倒伏(%.1fs): %s", elapsed, fields["vlm_reason"])
            return True, fields

        # VLM 不认可倒伏 → 拦截推送,标注帧另存审计
        path = os.path.join(
            self.blocked_dir, f"{clip.camera_id}_{clip.triggered_at:.2f}_blocked.jpg"
        )
        try:
            cv2.imwrite(path, alert_frame)
        except Exception:
            logger.exception("[VLMGate] 拦截帧落盘失败")
        logger.warning(
            "[VLMGate] 拦截推送(%.1fs): VLM 未确认倒伏 → %s", elapsed, path
        )
        return False, fields
