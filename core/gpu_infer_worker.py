import queue
import threading
import time
import logging
from dataclasses import dataclass,field
import numpy as np

from inference.backend_base import BaseBackend, Detection
from core.frame_buffer import FrameBuffer
from trigger.trigger_base import BaseTriggerStrategy

logger = logging.getLogger(__name__)


@dataclass
class InferTask:
    camera_id: str
    frame_idx: int
    frame: np.ndarray

@dataclass
class LatestInferResult:
    frame_idx: int
    frame: np.ndarray
    detections: list[Detection]
    timestamp: float = field(default_factory=time.time)

@dataclass
class _CameraInfo:
    """单路流的注册信息，纯数据，无锁"""
    frame_buffer: FrameBuffer
    strategy: BaseTriggerStrategy
    allowed_classes: set[str] | None


class GPUInferWorker(threading.Thread):
    """
    一个模型组对应一个实例。
    消费 infer_queue，batch 推理，结果分发回各路 FrameBuffer。
    """

    def __init__(
        self,
        model_name: str,
        backend: BaseBackend,
        batch_size: int = 8,
        batch_timeout: float = 0.05,
    ):
        super().__init__(daemon=True, name=f"infer-{model_name}")
        self.model_name = model_name
        self.backend = backend
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout

        self.infer_queue: queue.Queue[InferTask] = queue.Queue(maxsize=128)

        self._stop_event = threading.Event()
        self._registry: dict[str, _CameraInfo] = {}
        self._registry_lock = threading.Lock()

        #  缓存每路摄像头最近一次“已推理完成”的结果
        self._latest_results: dict[str, LatestInferResult] = {}
        self._latest_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 注册 / 注销 / 热更新
    # ------------------------------------------------------------------

    def register(
        self,
        camera_id: str,
        frame_buffer: FrameBuffer,
        strategy: BaseTriggerStrategy,
        allowed_classes: set[str] | None = None,
    ) -> None:
        with self._registry_lock:
            self._registry[camera_id] = _CameraInfo(
                frame_buffer=frame_buffer,
                strategy=strategy,
                allowed_classes=allowed_classes,
            )
        logger.info(f"[{self.model_name}] 注册 {camera_id}")


    def unregister(self, camera_id: str) -> None:
        with self._registry_lock:
            self._registry.pop(camera_id, None)
        with self._latest_lock:
            self._latest_results.pop(camera_id, None)
        logger.info(f"[{self.model_name}] 注销 {camera_id}")

    def get_latest_result(self, camera_id: str) -> tuple[np.ndarray | None, list[Detection]]:
        with self._latest_lock:
            result = self._latest_results.get(camera_id)
            if result is None:
                return None, []
            return result.frame.copy(), list(result.detections)

    def swap_strategy(self, camera_id: str, new_strategy: BaseTriggerStrategy) -> None:
        with self._registry_lock:
            if camera_id in self._registry:
                self._registry[camera_id].strategy = new_strategy

    def swap_allowed_classes(self, camera_id: str, allowed_classes: set[str] | None) -> None:
        with self._registry_lock:
            if camera_id in self._registry:
                self._registry[camera_id].allowed_classes = allowed_classes

    def stop(self) -> None:
        self._stop_event.set()

    def is_idle(self) -> bool:
        with self._registry_lock:
            return len(self._registry) == 0

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def run(self) -> None:
        logger.info(f"[{self.model_name}] GPUInferWorker 启动")
        while not self._stop_event.is_set():
            batch = self._collect_batch()
            if not batch:
                continue
            self._infer_and_dispatch(batch)
        logger.info(f"[{self.model_name}] GPUInferWorker 停止")

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _collect_batch(self) -> list[InferTask]:
        batch: list[InferTask] = []
        deadline = time.monotonic() + self.batch_timeout

        while len(batch) < self.batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                task = self.infer_queue.get(timeout=remaining)
                batch.append(task)
            except queue.Empty:
                break

        # 过滤已注销相机的残留任务: 流删除后队列最多积压128帧,不排空会继续逐批推理报错
        if batch:
            with self._registry_lock:
                registered = set(self._registry)
            batch = [t for t in batch if t.camera_id in registered]

        return batch

    def _infer_and_dispatch(self, batch: list[InferTask]) -> None:
        frames = [t.frame.copy() for t in batch]

        try:
            batch_results: list[list[Detection]] = self.backend.infer_batch(frames)
        except Exception:
            logger.exception(f"[{self.model_name}] batch 推理异常")
            return

        with self._registry_lock:
            snapshot = dict(self._registry)

        for task, detections in zip(batch, batch_results):
            info = snapshot.get(task.camera_id)
            if info is None:
                continue

            if info.allowed_classes:
                detections = [d for d in detections if d.class_name in info.allowed_classes]

            # 新增：缓存“这一次真正完成推理的帧和结果”
            with self._latest_lock:
                self._latest_results[task.camera_id] = LatestInferResult(
                    frame_idx=task.frame_idx,
                    frame=task.frame,
                    detections=detections,
                )

            fb = info.frame_buffer

            # 先 push
            fb.push(task.frame, detections)

            # 再判断触发(几何类策略需要当帧图像)
            if info.strategy.evaluate(detections, frame=task.frame):
                triggered_dets = info.strategy.get_triggered_detections(detections)
                if fb.trigger(task.frame, triggered_dets):
                    trigger_desc = info.strategy.describe(detections)
                    logger.info(
                        f"[{task.camera_id}] 事件触发, 命中目标数：{len(triggered_dets)}, "
                        f"model={self.model_name}, "
                        f"allowed_classes={sorted(info.allowed_classes) if info.allowed_classes else None}, "
                        f"trigger_condition={trigger_desc}"
                    )