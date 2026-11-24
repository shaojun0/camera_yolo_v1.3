import logging
import os
import threading
import uuid
from dataclasses import dataclass, field

import numpy as np

from core.frame_buffer import FrameBuffer
from core.gpu_infer_worker import GPUInferWorker
from core.stream_worker_av import StreamWorker
from inference.backend_base import BaseBackend
from inference.factory import create_backend
from trigger.factory import create_strategy
from trigger.trigger_base import BaseTriggerStrategy
from utils.config_loader import load_config
from utils.hikvision import ArtemisConfig

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# 数据类
# ------------------------------------------------------------------

@dataclass
class StreamConfig:
    model: str
    strategy: str
    # url 优先直接拉流（本地视频/RTSP）；为 None 时由 camera_id 走海康取流
    url: str | int | None = None
    allowed_classes: list[str] | None = None
    camera_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    pre_frames: int = 30
    post_frames: int = 30
    cooldown: float = 30.0
    fps_limit: int = 10


@dataclass
class StreamInfo:
    camera_id: str
    url: str | int
    model: str
    strategy: str
    allowed_classes: list[str] | None
    running: bool
    dropped_frames: int


# ------------------------------------------------------------------
# StreamManager
# ------------------------------------------------------------------

class StreamManager:
    """
    管理多路流生命周期。
    核心逻辑：同一模型的流共享一个 GPUInferWorker。
    配置由 config_path 指定，避免 main.py 和 stream_manager.py 各读各的。
    """

    def __init__(
        self,
        on_clip_ready=None,
        batch_size: int = 8,
        batch_timeout: float = 0.05,
        config_path: str = r"config/test.yaml",
    ):
        self._on_clip_ready = on_clip_ready
        self._batch_size = batch_size
        self._batch_timeout = batch_timeout
        self._config_path = config_path

        # 统一加载配置
        self._cfg = load_config(config_path)
        logger.info(f"[StreamManager] 加载配置: {config_path}")

        self.MODEL_REGISTRY = {
            name: {
                "path": v["path"],
                "backend_type": v["backend_type"],
                "backend_kwargs": {
                    "device": v["device"],
                    # conf/iou 可在 yaml 里按模型覆盖，未配置则用后端默认值
                    **(
                        {"conf": v["conf"], "iou": v["iou"]}
                        if "conf" in v or "iou" in v
                        else {}
                    ),
                },
            }
            for name, v in self._cfg["models"].items()
        }
        self.STRATEGY_REGISTRY = dict(self._cfg["strategies"])
        self.EVENT_META_REGISTRY = dict(self._cfg["events"])

        # 海康
        self._artemis_config = self._build_artemis_config()

        # camera_id -> StreamWorker
        self._stream_workers: dict[str, StreamWorker] = {}
        # camera_id -> StreamConfig
        self._configs: dict[str, StreamConfig] = {}
        # camera_id -> model_name
        self._camera_model: dict[str, str] = {}
        # camera_id -> FrameBuffer
        self._frame_buffers: dict[str, FrameBuffer] = {}

        # model_name -> GPUInferWorker
        self._infer_workers: dict[str, GPUInferWorker] = {}
        # model_name -> BaseBackend
        self._backends: dict[str, BaseBackend] = {}
        # model_name -> refcount
        self._model_refcount: dict[str, int] = {}

        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def add(self, config: StreamConfig) -> str:
        with self._lock:
            if config.camera_id in self._stream_workers:
                raise ValueError(f"流 {config.camera_id} 已存在")

            # 本地视频路径补全（url 为空表示走海康 camera_id 取流，不补全）
            if (
                isinstance(config.url, str)
                and config.url.strip()
                and not config.url.startswith("rtsp")
                and not os.path.isabs(config.url)
            ):
                config.url = os.path.join("media/video", config.url)

            # 获取/创建该模型的 GPUInferWorker
            infer_worker = self._acquire_infer_worker(config.model)

            # 根据 strategy 取 MQ 事件元信息
            event_meta = self.EVENT_META_REGISTRY.get(config.strategy, {})

            # 创建 FrameBuffer
            frame_buffer = FrameBuffer(
                camera_id=config.camera_id,
                pre_frames=config.pre_frames,
                post_frames=config.post_frames,
                cooldown=config.cooldown,
                on_clip_ready=self._on_clip_ready,
                event_meta=event_meta,
            )

            # 创建策略
            strategy = self._build_strategy(config.strategy)

            # 注册到 GPUInferWorker
            infer_worker.register(
                camera_id=config.camera_id,
                frame_buffer=frame_buffer,
                strategy=strategy,
                allowed_classes=set(config.allowed_classes) if config.allowed_classes else None,
            )

            # 创建 StreamWorker（只负责拉流 -> 入推理队列）
            stream_worker = StreamWorker(
                camera_id=config.camera_id,
                url=config.url,
                infer_queue=infer_worker.infer_queue,
                fps_limit=config.fps_limit,
                artemis_config=self._artemis_config, 
            )

            self._stream_workers[config.camera_id] = stream_worker
            self._configs[config.camera_id] = config
            self._camera_model[config.camera_id] = config.model
            self._frame_buffers[config.camera_id] = frame_buffer

            stream_worker.start()

        logger.info(
            f"[{config.camera_id}] 启动，模型:{config.model} 策略:{config.strategy} classes:{config.allowed_classes}"
        )
        return config.camera_id

    def remove(self, camera_id: str) -> None:
        with self._lock:
            stream_worker = self._get_stream_worker(camera_id)
            model_name = self._camera_model[camera_id]

            stream_worker.stop()
            stream_worker.join(timeout=5)
            if stream_worker.is_alive():
                raise RuntimeError(
                    f"[{camera_id}] 拉流线程停止超时，已中止移除操作。"
                    f"请稍后重试或重启服务"
                )

            # 从 GPUInferWorker 注销
            self._infer_workers[model_name].unregister(camera_id)

            # 释放模型引用
            self._release_infer_worker(model_name)

            del self._stream_workers[camera_id]
            del self._configs[camera_id]
            del self._camera_model[camera_id]
            del self._frame_buffers[camera_id]

        logger.info(f"[{camera_id}] 已停止")

    def swap_strategy(self, camera_id: str, new_strategy_name: str) -> None:
        with self._lock:
            self._get_stream_worker(camera_id)  # 验证存在
            strategy = self._build_strategy(new_strategy_name)
            model_name = self._camera_model[camera_id]
            self._infer_workers[model_name].swap_strategy(camera_id, strategy)
            self._configs[camera_id].strategy = new_strategy_name

            # 同步更新 FrameBuffer 中的 MQ 事件元信息
            event_meta = self.EVENT_META_REGISTRY.get(new_strategy_name, {})
            self._frame_buffers[camera_id].set_event_meta(event_meta)

        logger.info(f"[{camera_id}] 策略切换为 {new_strategy_name}")

    def swap_model(self, camera_id: str, new_model_name: str) -> None:
        """
        给单路流切换模型：
        1. 停旧 StreamWorker
        2. 从旧 GPUInferWorker 注销
        3. 注册到新 GPUInferWorker
        4. 重启 StreamWorker 指向新队列
        """
        with self._lock:
            stream_worker = self._get_stream_worker(camera_id)
            old_model = self._camera_model[camera_id]
            config = self._configs[camera_id]

            if old_model == new_model_name:
                return

            stream_worker.stop()
            stream_worker.join(timeout=5)
            if stream_worker.is_alive():
                # 线程未退出说明解码线程泄漏（仍会向旧队列投帧），
                # 此时不能继续切换，否则残留线程会和新流共用队列造成串流/卡死
                raise RuntimeError(
                    f"[{camera_id}] 旧拉流线程停止超时，已中止模型切换。"
                    f"请稍后重试或重启服务"
                )

            # 注销旧 worker
            self._infer_workers[old_model].unregister(camera_id)
            self._release_infer_worker(old_model)

            # 获取/创建新 GPUInferWorker
            new_infer_worker = self._acquire_infer_worker(new_model_name)

            # 事件元信息还是看当前 strategy
            event_meta = self.EVENT_META_REGISTRY.get(config.strategy, {})

            # 重建 FrameBuffer / strategy
            frame_buffer = FrameBuffer(
                camera_id=config.camera_id,
                pre_frames=config.pre_frames,
                post_frames=config.post_frames,
                cooldown=config.cooldown,
                on_clip_ready=self._on_clip_ready,
                event_meta=event_meta,
            )
            strategy = self._build_strategy(config.strategy)

            new_infer_worker.register(
                camera_id=camera_id,
                frame_buffer=frame_buffer,
                strategy=strategy,
                allowed_classes=set(config.allowed_classes) if config.allowed_classes else None,
            )

            # 重启 StreamWorker
            new_stream_worker = StreamWorker(
                camera_id=camera_id,
                url=config.url,
                infer_queue=new_infer_worker.infer_queue,
                fps_limit=config.fps_limit,
                artemis_config=self._artemis_config, 
            )

            self._stream_workers[camera_id] = new_stream_worker
            self._camera_model[camera_id] = new_model_name
            self._configs[camera_id].model = new_model_name
            self._frame_buffers[camera_id] = frame_buffer

            new_stream_worker.start()

        logger.info(f"[{camera_id}] 模型切换: {old_model} -> {new_model_name}")

    def swap_allowed_classes(self, camera_id: str, allowed_classes: list[str] | None) -> None:
        with self._lock:
            self._get_stream_worker(camera_id)
            model_name = self._camera_model[camera_id]
            self._infer_workers[model_name].swap_allowed_classes(
                camera_id,
                set(allowed_classes) if allowed_classes else None,
            )
            self._configs[camera_id].allowed_classes = allowed_classes

        logger.info(f"[{camera_id}] allowed_classes 更新为 {allowed_classes}")

    def pause_stream(self, camera_id: str) -> None:
        with self._lock:
            worker = self._get_stream_worker(camera_id)
            worker.stop()
            worker.join(timeout=5)
            if worker.is_alive():
                raise RuntimeError(
                    f"[{camera_id}] 拉流线程停止超时，已中止暂停操作。"
                    f"请稍后重试或重启服务"
                )
        logger.info(f"[{camera_id}] 已暂停")

    def resume_stream(self, camera_id: str) -> None:
        with self._lock:
            if camera_id not in self._configs:
                raise KeyError(f"流 {camera_id} 不存在")

            old_worker = self._stream_workers.get(camera_id)
            if old_worker and old_worker.is_alive():
                old_worker.stop()
                old_worker.join(timeout=5)
                if old_worker.is_alive():
                    raise RuntimeError(
                        f"[{camera_id}] 拉流线程停止超时，已中止恢复操作。"
                        f"请稍后重试或重启服务"
                    )

            config = self._configs[camera_id]
            model_name = self._camera_model[camera_id]
            infer_worker = self._infer_workers[model_name]

            new_worker = StreamWorker(
                camera_id=camera_id,
                url=config.url,
                infer_queue=infer_worker.infer_queue,
                fps_limit=config.fps_limit,
                artemis_config=self._artemis_config, 
            )
            self._stream_workers[camera_id] = new_worker
            new_worker.start()

        logger.info(f"[{camera_id}] 已恢复")

    def get_latest(self, camera_id: str) -> tuple[np.ndarray | None, list]:
        """供 WebSocket 调用，返回最近一次已完成推理的(frame, detections)。"""
        model_name = self._camera_model.get(camera_id)
        if model_name is None:
            return None, []

        infer_worker = self._infer_workers.get(model_name)
        if infer_worker is None:
            return None, []

        return infer_worker.get_latest_result(camera_id)

    def list_streams(self) -> list[StreamInfo]:
        with self._lock:
            return [
                StreamInfo(
                    camera_id=cid,
                    url=self._configs[cid].url,
                    model=self._configs[cid].model,
                    strategy=self._configs[cid].strategy,
                    allowed_classes=self._configs[cid].allowed_classes,
                    running=worker.is_alive(),
                    dropped_frames=worker.dropped_frames,
                )
                for cid, worker in self._stream_workers.items()
            ]

    def list_models(self) -> list[str]:
        return list(self.MODEL_REGISTRY.keys())

    def list_strategies(self) -> list[str]:
        return list(self.STRATEGY_REGISTRY.keys())

    def shutdown(self) -> None:
        for camera_id in list(self._stream_workers.keys()):
            try:
                self.remove(camera_id)
            except Exception:
                logger.exception(f"[{camera_id}] 关闭失败")

        for worker in list(self._infer_workers.values()):
            try:
                worker.stop()
                worker.join(timeout=5)
            except Exception:
                logger.exception("[StreamManager] 停止 infer worker 失败")

        logger.info("[StreamManager] 全部停止")

    # ------------------------------------------------------------------
    # 内部：GPUInferWorker 生命周期管理
    # ------------------------------------------------------------------

    def _acquire_infer_worker(self, model_name: str) -> GPUInferWorker:
        """获取或创建对应模型的 GPUInferWorker，引用计数 +1"""
        if model_name not in self.MODEL_REGISTRY:
            raise ValueError(f"未知模型: {model_name}，可选: {list(self.MODEL_REGISTRY)}")

        if model_name not in self._infer_workers:
            cfg = self.MODEL_REGISTRY[model_name]

            logger.info(
                f"[StreamManager] 加载模型 {model_name}: "
                f"backend_type={cfg['backend_type']}, backend_kwargs={cfg['backend_kwargs']}"
            )

            backend = create_backend(cfg["backend_type"], **cfg["backend_kwargs"])
            backend.load(cfg["path"])
            self._backends[model_name] = backend

            worker = GPUInferWorker(
                model_name=model_name,
                backend=backend,
                batch_size=self._batch_size,
                batch_timeout=self._batch_timeout,
            )
            worker.start()

            self._infer_workers[model_name] = worker
            self._model_refcount[model_name] = 0
            logger.info(f"模型 {model_name} 已加载")

        self._model_refcount[model_name] += 1
        return self._infer_workers[model_name]

    def _release_infer_worker(self, model_name: str) -> None:
        """引用计数 -1，归零时停止 worker 并释放资源"""
        if model_name not in self._model_refcount:
            return

        self._model_refcount[model_name] -= 1
        if self._model_refcount[model_name] > 0:
            return

        worker = self._infer_workers[model_name]
        backend = self._backends[model_name]

        worker.stop()
        worker.join(timeout=5)
        backend.release()

        del self._infer_workers[model_name]
        del self._backends[model_name]
        del self._model_refcount[model_name]

        logger.info(f"模型 {model_name} 已释放")

    # ------------------------------------------------------------------
    # 内部：其他
    # ------------------------------------------------------------------

    def _get_stream_worker(self, camera_id: str) -> StreamWorker:
        worker = self._stream_workers.get(camera_id)
        if worker is None:
            raise KeyError(f"流 {camera_id} 不存在")
        return worker

    def _build_strategy(self, strategy_name: str) -> BaseTriggerStrategy:
        cfg = self.STRATEGY_REGISTRY.get(strategy_name)
        if cfg is None:
            raise ValueError(
                f"未知策略: {strategy_name}，可选: {list(self.STRATEGY_REGISTRY)}"
            )
        return create_strategy(strategy_name, **cfg)

    def _build_artemis_config(self) -> ArtemisConfig | None:
        """从配置文件的 hikvision 节构造 ArtemisConfig，未配置则返回 None"""
        hik_cfg = self._cfg.get("hikvision")
        if not hik_cfg:
            return None

        required = ("host", "app_key", "app_secret")
        missing = [k for k in required if not hik_cfg.get(k)]
        if missing:
            raise ValueError(f"hikvision 配置缺少必填字段: {missing}")

        return ArtemisConfig(
            host=hik_cfg["host"],
            app_key=hik_cfg["app_key"],
            app_secret=hik_cfg["app_secret"],
            https=hik_cfg.get("https", True),
        )