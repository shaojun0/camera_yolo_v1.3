# test_push_mq.py
"""
手动向 RabbitMQ 推送 水管喷水 / 氧气瓶倒伏 两条测试告警，
用于验证 Java 端转发功能。

消息结构与 ClipPublisher._build_payload 完全一致：
{
    "camera_id": ...,
    "triggered_at": ...,
    "eventCode": "DFB0003/DFB0004",
    "eventName": ...,
    "algorithm_name": ...,
    "event_detections": [{class_name, confidence, bbox}],
    "trigger_frame_b64": ...
}

直接在项目根目录运行：
    python test_push_mq.py
"""

import json
import time
from pathlib import Path

import cv2
import pika

# 以脚本自身位置为基准定位图片，兼容放在项目根 / test/ 等子目录
BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_ROOTS = [BASE_DIR, *BASE_DIR.parents]

# ══════════ RabbitMQ 配置（与 config/local.yaml 保持一致）══════════
RMQ_CONFIG = {
    "host": "127.0.0.1",
    "port": 5672,
    "username": "AI-ANA-PROD",
    "password": "AIxhcjha!as&PROD",
    "vhost": "nip_prod_producer",
    "exchange": "ai_prod_direct_exchange",
    "routing_key": "ai.prod.msg.key",
}

# ══════════ 事件定义（与 local.yaml events 保持一致）══════════
PIPE_BURST = {
    "camera_id": "TEST_PIPE_001",
    "event_code": "DFB0003",
    "event_name": "设施内部AI算法(水管喷水)",
    "algorithm_name": "水管喷水识别算法",
    "image": r"media/images/1.jpg",           # 本地无喷水实拍图，仅占位用于验证转发链路
    "detections": [
        {"class_name": "pipe_burst", "confidence": 0.91, "bbox": [213, 378, 551, 743]},
    ],
}

OXYGEN_TANK = {
    "camera_id": "TEST_OXYGEN_001",
    "event_code": "DFB0004",
    "event_name": "设施内部AI算法(氧气瓶倒伏)",
    "algorithm_name": "氧气瓶倒伏识别算法",
    "image": r"media/images/2.jpg",           # 实拍倒伏氧气瓶
    "detections": [
        {"class_name": "oxygen_tank", "confidence": 0.88, "bbox": [412, 389, 1688, 780]},
    ],
}


def resolve_image(rel_path: str) -> Path:
    """从脚本所在目录向上逐级查找图片，确保任意目录运行都能命中。"""
    candidates = [root / rel_path for root in CANDIDATE_ROOTS]
    for p in candidates:
        if p.is_file():
            return p
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"找不到测试图片 {rel_path}，已尝试: {tried}。"
        f"请确认 media/images/1.jpg 和 2.jpg 与脚本在同一项目内。"
    )


def build_payload(event: dict) -> dict:
    """构造与 ClipPublisher 相同结构的消息体。"""
    img_path = resolve_image(event["image"])
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise RuntimeError(f"图片读取失败: {img_path}")
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError(f"图片编码失败: {event['image']}")

    import base64
    b64 = base64.b64encode(buf).decode()

    print(f"    使用图片: {img_path}")
    return {
        "camera_id": event["camera_id"],
        "triggered_at": time.time(),
        "eventCode": event["event_code"],
        "eventName": event["event_name"],
        "algorithm_name": event["algorithm_name"],
        "event_detections": event["detections"],
        "trigger_frame_b64": b64,
    }


def main():
    connection = pika.BlockingConnection(
        pika.ConnectionParameters(
            host=RMQ_CONFIG["host"],
            port=RMQ_CONFIG["port"],
            virtual_host=RMQ_CONFIG["vhost"],
            credentials=pika.PlainCredentials(
                RMQ_CONFIG["username"], RMQ_CONFIG["password"]
            ),
            heartbeat=30,
            blocked_connection_timeout=10,
        )
    )
    channel = connection.channel()
    channel.confirm_delivery()
    print(f"[✓] 已连接 RabbitMQ {RMQ_CONFIG['host']}:{RMQ_CONFIG['port']} "
          f"vhost={RMQ_CONFIG['vhost']}")

    for event in (PIPE_BURST, OXYGEN_TANK):
        payload = build_payload(event)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        channel.basic_publish(
            exchange=RMQ_CONFIG["exchange"],
            routing_key=RMQ_CONFIG["routing_key"],
            body=body,
            mandatory=True,
            properties=pika.BasicProperties(
                delivery_mode=2,
                content_type="application/json",
            ),
        )
        print(f"[✓] 已推送 {event['event_code']} {event['event_name']} "
              f"(camera_id={event['camera_id']}, {len(body)} 字节)")

    connection.close()
    print("[✓] 全部推送完成，连接已关闭")


if __name__ == "__main__":
    main()
