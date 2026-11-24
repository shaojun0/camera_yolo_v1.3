from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np
import time
from inference.backend_base import Detection


@dataclass
class FrameEntry:
    '''
    单帧图像
    :param frame: 帧图像
    :param detections: 检测结果
    :param timestamp: 时间戳
    '''
    frame: np.ndarray
    detections: list[Detection]
    # timestamp: int = field(default_factory=lambda: int(time.time() * 1000))
    timestamp: float = field(default_factory=time.time)



@dataclass
class Clip:
    '''
    视频片段
    :param camera_id: 摄像头 ID
    :param event_detections: 触发这个 clip 的那帧检测结果
    :param trigger_frame: 触发帧
    :param triggered_at: 触发时间戳
    :param frames: clip中的所有帧
    '''
    camera_id: str
    event_detections: list[Detection]
    trigger_frame: FrameEntry
    frames: list[FrameEntry]
    triggered_at: int = field(init=False)

    event_code: str = ""
    event_name: str = ""
    algorithm_name: str = ""
    vlm_review: Optional[dict] = None  # VLM 二次复核结论(AlertWorker 关卡写入),随 MQ payload 附送

    def __post_init__(self):
        self.triggered_at = self.trigger_frame.timestamp

    


class FrameBuffer:
    """
    每路摄像头独立一个实例。
    持续接收帧，检测到事件时提取前后帧打包成 Clip。
    params:
    - camera_id: 摄像头 ID，用于标识和存储
    - pre_frames: 事件前帧数
    - post_frames: 事件后帧数
    - cooldown: 触发冷却时间，单位秒
    - on_clip_ready: 触发 Clip 回调函数
    """

    def __init__(
        self,
        camera_id: str,
        pre_frames: int = 5,
        post_frames: int = 5,
        cooldown: float = 30.0,
        on_clip_ready: Optional[Callable[[Clip], None]] = None,
        event_meta: dict | None = None,
    ):
        self.camera_id = camera_id
        self.pre_frames = pre_frames
        self.post_frames = post_frames
        self.cooldown = cooldown
        self.on_clip_ready = on_clip_ready

        self._pre_buffer: deque[FrameEntry] = deque(maxlen=pre_frames)
        self._capturing = False
        self._post_buffer: list[FrameEntry] = []
        self._event_detections: list[Detection] = []
        self._last_triggered_at: float = 0.0
        self._trigger_entry: FrameEntry | None = None  # 新增：记录触发帧

        event_meta = event_meta or {}
        self.event_code = event_meta.get("event_code", "")
        self.event_name = event_meta.get("event_name", "")
        self.algorithm_name = event_meta.get("algorithm_name", "")

    def push(self, frame: np.ndarray, detections: list[Detection]) -> None:
        """每帧推理完之后调用，由 GPUInferWorker 驱动。"""
        # entry ： 单帧图像
        entry = FrameEntry(frame=frame, detections=detections)

        if self._capturing:
            self._post_buffer.append(entry)
            if len(self._post_buffer) >= self.post_frames:
                self._finalize()
        else:
            self._pre_buffer.append(entry)

    def set_event_meta(self, event_meta: dict | None):
        """mq 推送事件元数据时调用。"""
        event_meta = event_meta or {}
        self.event_code = event_meta.get("event_code", "")
        self.event_name = event_meta.get("event_name", "")
        self.algorithm_name = event_meta.get("algorithm_name", "")

    def trigger(self, frame: np.ndarray, detections: list[Detection]) -> bool:
        """
        GPUInferWorker 判断需要触发时调用。
        返回 True 表示触发成功，False 表示冷却期内忽略。
        """
        now = time.time()
        if self._capturing:
            return False
        if now - self._last_triggered_at < self.cooldown:
            return False

        self._trigger_entry = FrameEntry(frame=frame, detections=detections)  # 新增：记录触发帧
        self._capturing = True
        self._event_detections = detections
        self._post_buffer = []
        self._last_triggered_at = now
        return True

    def reset(self) -> None:
        """Worker 停止时清理状态。"""
        self._pre_buffer.clear()
        self._post_buffer.clear()
        self._capturing = False
        self._event_detections = []
        self._trigger_entry = None  # 新增：清理触发帧

    def latest_entry(self) -> FrameEntry | None:
        """返回最新一帧，供 WebSocket 取检测结果。"""
        if self._capturing and self._post_buffer:
            return self._post_buffer[-1]
        if self._pre_buffer:
            return self._pre_buffer[-1]
        return None

    def _finalize(self) -> None:
        pre = list(self._pre_buffer)
        # 触发帧夹在 pre 和 post 之间
        frames = pre + [self._trigger_entry] + self._post_buffer  # 改动：加入触发帧

        clip = Clip(
            camera_id=self.camera_id,
            event_detections=self._event_detections,
            trigger_frame=self._trigger_entry,   # 改动：精确的触发帧
            frames=frames,
            event_code=self.event_code,      # mq 推送事件元数据时调用
            event_name=self.event_name,
            algorithm_name=self.algorithm_name,
        )
        self._capturing = False
        self._post_buffer = []
        self._event_detections = []
        self._trigger_entry = None               # 新增：清理

        if self.on_clip_ready:
            self.on_clip_ready(clip)