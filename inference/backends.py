import torch
# import torch_npu
import threading
import numpy as np
from ultralytics import YOLO
from inference.backend_base import BaseBackend, Detection, parse_result


class CUDABackend(BaseBackend):

    def __init__(self, device: str = "cuda:0", conf: float = 0.25, iou: float = 0.7):
        self.device = device
        self.conf = conf  # 置信度阈值，过滤低分碎框
        self.iou = iou    # NMS IoU 阈值，越小抑制重叠框越狠（推荐 0.45~0.5）
        self.model = None
        self.task = "detect"
        self._lock = threading.Lock()

    def load(self, model_path: str) -> None:
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.task = getattr(self.model, "task", "detect")  # detect/segment/pose

    def infer(self, frame: np.ndarray) -> list[Detection]:
        with self._lock:
            return parse_result(
                self.model(frame.copy(), verbose=False, conf=self.conf, iou=self.iou)[0],
                self.task,
            )

    def infer_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        """batch 推理，一次处理多帧"""
        with self._lock:
            results = self.model(frames.copy(), verbose=False, conf=self.conf, iou=self.iou)
        return [parse_result(r, self.task) for r in results]

    def release(self) -> None:
        del self.model
        self.model = None


class NPUBackend(BaseBackend):

    def __init__(self, device: str = "npu:0", conf: float = 0.25, iou: float = 0.7):
        self.device = device
        self.conf = conf
        self.iou = iou
        self.model = None
        self.task = "detect"
        self._lock = threading.Lock()

    def load(self, model_path: str) -> None:
        assert torch.npu.is_available(), "NPU 不可用"
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.task = getattr(self.model, "task", "detect")
        print(f"✅ 模型已加载到 {self.device} (task={self.task})")

    def infer(self, frame: np.ndarray) -> list[Detection]:
        with self._lock:
            result = self.model(
                frame.copy(), verbose=False, device=self.device,
                conf=self.conf, iou=self.iou,
            )[0]
        return parse_result(result, self.task)

    def infer_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        with self._lock:
            results = self.model(
                frames.copy(), verbose=False, device=self.device,
                conf=self.conf, iou=self.iou,
            )
        return [parse_result(r, self.task) for r in results]

    def release(self) -> None:
        if self.model:
            del self.model
            torch.npu.empty_cache()
            self.model = None