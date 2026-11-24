# output/alert_worker.py
import threading
from output.clip_writer import ClipWriter, Clip
from output.clip_publisher import ClipPublisher
import queue

import logging
logger = logging.getLogger(__name__)


class AlertWorker(threading.Thread):
    """
    异步报警输出线程。
    推理线程只负责 submit，不直接写盘。
    Args:
     -clip_writer: ClipWriter 实例
     -clip_publisher: ClipPublisher 实例
     -queue_size: 队列大小，超过则丢弃报警
     -write_full_clip: 是否写完整clip，False=只写告警图，True=写完整clip
    """

    def __init__(
        self,
        clip_writer: ClipWriter | None = None,           # 改成可选
        clip_publisher: ClipPublisher | None = None,
        queue_size: int = 200,
        write_full_clip: bool = False,
        vlm_gate=None,                                    # VLMReviewGate, None=不复核全放行
    ):
        super().__init__(daemon=True, name="alert-worker")
        self.clip_writer = clip_writer
        self.clip_publisher = clip_publisher
        self.write_full_clip = write_full_clip
        self.vlm_gate = vlm_gate
        self.alert_queue: queue.Queue[Clip] = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def submit(self, clip: Clip):
        try:
            self.alert_queue.put_nowait(clip)
        except queue.Full:
            logger.warning("报警队列满，丢弃一条报警")

    def run(self):
        logger.info("[AlertWorker] 启动")
        while not self._stop_event.is_set():
            try:
                clip = self.alert_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                alert_frame = None
                if self.clip_writer:                       # 加判断
                    if self.write_full_clip:
                        alert_frame = self.clip_writer.write(clip)
                    else:
                        alert_frame = self.clip_writer.write_alert_frame(clip)

                # VLM 二次复核关卡: 未确认倒伏则拦截推送(帧已落盘 alerts/ 留证;
                # gate 内部 fail-open,VLM 不可用时放行并标 vlm_confirmed="error")
                if self.vlm_gate and alert_frame is not None:
                    ok, fields = self.vlm_gate.check(clip, alert_frame)
                    clip.vlm_review = fields
                    if not ok:
                        logger.warning(
                            "[AlertWorker] VLM 复核未确认倒伏,拦截推送: %s", fields
                        )
                        continue

                if self.clip_publisher:
                    self.clip_publisher.publish(clip)

            except Exception:
                logger.exception("[AlertWorker] 处理报警失败")
        logger.info("[AlertWorker] 停止")