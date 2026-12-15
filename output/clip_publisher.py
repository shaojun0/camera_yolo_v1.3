import yaml
import json
import base64
import logging
import os
from datetime import datetime
import cv2
import pika
from core.frame_buffer import Clip

logger = logging.getLogger(__name__)


class ClipPublisher:
    """
    把告警帧推送到 Java 端 RabbitMQ（direct exchange 模式）。
    - 短连接
    - broker confirm
    - mandatory=True
    - 配置从 yaml 读取
    - 推送失败时消息落盘，便于后续排查/重放
    """

    def __init__(self, config_path: str = r"config/test.yaml", failed_log_dir: str = "logs/failed_messages", mq_save_dir:str=r"media/mq"):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        rabbitmq_config = config["rabbitmq"]
        self.label2name = config.get("label_names", {})

        self.exchange = rabbitmq_config["exchange"]
        self.routing_key = rabbitmq_config["routing_key"]

        self._credentials = pika.PlainCredentials(
            rabbitmq_config["username"],
            rabbitmq_config["password"],
        )
        self._params = pika.ConnectionParameters(
            host=rabbitmq_config["host"],
            port=rabbitmq_config["port"],
            virtual_host=rabbitmq_config["vhost"],
            credentials=self._credentials,
            heartbeat=30,
            blocked_connection_timeout=10,
        )

        # 失败消息落盘目录
        self.failed_log_dir = failed_log_dir
        os.makedirs(self.failed_log_dir, exist_ok=True)

        # ✅ 新增：MQ 图片保存目录
        self.mq_save_dir = mq_save_dir
        os.makedirs(self.mq_save_dir, exist_ok=True)

        # 分级报警: tank 检出置信度 ≥ alarm_confidence 才推 MQ;
        # 低于则只保留落盘(alerts/clips 已由 AlertWorker 先写好)。
        # 0 或键缺省 = 不分层,全部推送。
        self.alarm_confidence = float(config.get("alarm_confidence", 0.0))

    def _alarm_gate(self, clip: Clip):
        """分级报警闸门: 返回 (是否推 MQ, 说明)。

        取本情节内触发检出的最高置信度与 alarm_confidence 比较。
        alarm_confidence <= 0 时不分层,恒放行。
        """
        if self.alarm_confidence <= 0 or not clip.event_detections:
            return True, ""
        max_conf = max(d.confidence for d in clip.event_detections)
        if max_conf >= self.alarm_confidence:
            return True, ""
        return False, f"tank检出置信度{max_conf:.2f}低于{self.alarm_confidence:.2f},仅存盘不推送"

    def publish(self, clip: Clip):
        # 分级报警: 置信度不足的情节只落盘(alerts/clips 已写好),不推 MQ
        ok_push, why = self._alarm_gate(clip)
        if not ok_push:
            logger.info(f"[ClipPublisher] {why}: {clip.camera_id}")
            return

        connection = None
        payload = None
        try:
            payload = self._build_payload(clip)
            logger.info(
                f"[ClipPublisher] 准备发送 payload (不含图片): "
                f"camera_id={payload.get('camera_id')}, "
                f"eventCode={payload.get('eventCode')!r}, "
                f"eventName={payload.get('eventName')!r}, "
                f"algorithm_name={payload.get('algorithm_name')!r}, "
                f"triggered_at={payload.get('triggered_at')}"
            )
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            connection = pika.BlockingConnection(self._params)
            channel = connection.channel()

            # broker confirm
            channel.confirm_delivery()

            ok = channel.basic_publish(
                exchange=self.exchange,
                routing_key=self.routing_key,
                body=body,
                mandatory=True,
                properties=pika.BasicProperties(
                    delivery_mode=2,
                    content_type="application/json",
                ),
            )

            logger.info(
                f"[ClipPublisher] 已推送 {clip.camera_id}, "
                f"exchange={self.exchange}, routing_key={self.routing_key}, publish_result={ok}"
            )

        except pika.exceptions.UnroutableError:
            logger.exception(
                f"[ClipPublisher] 消息未路由到任何队列: "
                f"exchange={self.exchange}, routing_key={self.routing_key}"
            )
            self._save_failed_message(payload, reason="UnroutableError")
        except pika.exceptions.NackError:
            logger.exception("[ClipPublisher] Broker 拒绝了消息")
            self._save_failed_message(payload, reason="NackError")
        except pika.exceptions.AMQPConnectionError:
            logger.exception("[ClipPublisher] RabbitMQ 连接失败")
            self._save_failed_message(payload, reason="AMQPConnectionError")
        except pika.exceptions.AMQPChannelError:
            logger.exception("[ClipPublisher] RabbitMQ channel 异常")
            self._save_failed_message(payload, reason="AMQPChannelError")
        except Exception:
            logger.exception("[ClipPublisher] 推送失败")
            self._save_failed_message(payload, reason="UnknownError")
        finally:
            try:
                if connection and connection.is_open:
                    connection.close()
            except Exception:
                pass

    def _save_failed_message(self, payload: dict, reason: str):
        """推送失败时，把消息写入本地文件，按天分文件，JSON Lines 格式"""
        if payload is None:
            logger.warning("[ClipPublisher] payload 为空，无法落盘")
            return
        try:
            date_str = datetime.now().strftime("%Y-%m-%d")
            filepath = os.path.join(self.failed_log_dir, f"failed_{date_str}.jsonl")

            record = {
                "failed_at": datetime.now().isoformat(),
                "reason": reason,
                "exchange": self.exchange,
                "routing_key": self.routing_key,
                "payload": payload,
            }

            with open(filepath, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            logger.info(f"[ClipPublisher] 失败消息已落盘: {filepath}")
        except Exception:
            logger.exception("[ClipPublisher] 落盘失败消息时出错")

    def _build_payload(self, clip: Clip) -> dict:
        frame = clip.trigger_frame.frame
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf).decode()

        filename = f"{clip.camera_id}_{clip.triggered_at:.2f}_mq.jpg"
        filepath = os.path.join(self.mq_save_dir, filename)
        cv2.imwrite(filepath, frame)

        event_code = getattr(clip, "event_code", "")
        event_name = getattr(clip, "event_name", "")
        algorithm_name = getattr(clip, "algorithm_name", "")

        payload = {
            "camera_id": clip.camera_id,
            "triggered_at": clip.triggered_at,
            "eventCode": event_code,
            "eventName": event_name,
            "algorithm_name": algorithm_name,
            "event_detections": [
                {
                    "class_name": self.label2name.get(d.class_name, d.class_name),
                    "confidence": d.confidence,
                    "bbox": list(d.bbox),
                }
                for d in clip.event_detections
            ],
            "trigger_frame_b64": b64,
        }
        # VLM 二次复核结论(vlm_confirmed/vlm_reason/vlm_confidence/vlm_tanks),下游可选读取
        if getattr(clip, "vlm_review", None):
            payload.update(clip.vlm_review)
        return payload


if __name__ == "__main__":
    pass