from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Keypoint:
    """归一化关键点 (0~1)，x 乘宽、y 乘高还原像素坐标"""
    x: float
    y: float
    confidence: float

@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    task: str = "detect"  # detect / segment / pose / obb
    mask_polygon: list[tuple[float, float]] = field(default_factory=list)  # seg: 归一化多边形点
    keypoints: list[Keypoint] = field(default_factory=list)  # pose: 归一化关键点
    obb: tuple[float, float, float, float, float] | None = None  # obb: cx,cy,w,h,rot(rad); bbox 为其轴对齐包络

    @property
    def has_mask(self) -> bool:
        return len(self.mask_polygon) >= 3

    @property
    def has_keypoints(self) -> bool:
        return len(self.keypoints) > 0


def parse_result(result, task: str | None = None) -> list[Detection]:
    """统一解析 ultralytics 的 Results 对象，兼容 detect / segment / pose / obb 模型。

    task 参数：
    - 显式传入 ("detect"/"segment"/"pose"/"obb")：直接采用，推荐（后端 load 时从 model.task 读取）
    - 不传 (None)：按结果内容自动推断——有 obb 视为 obb，有 keypoints 视为 pose，
      有 masks 视为 segment，否则 detect
    OBB 结果: bbox 填轴对齐包络, 旋转框 (cx,cy,w,h,r) 存 Detection.obb
    """
    names = result.names
    detections: list[Detection] = []

    # OBB 任务的结果里 boxes 恒为 None(检测数据在 result.obb, (N,7): xywhr+conf+cls)
    obb = getattr(result, "obb", None)
    src = result.boxes if obb is None else obb

    # 显式指定优先，未指定则按结果内容自动推断
    if task is None:
        if obb is not None:
            task = "obb"
        elif getattr(result, "keypoints", None) is not None:
            task = "pose"
        elif getattr(result, "masks", None) is not None:
            task = "segment"
        else:
            task = "detect"

    # 防御: 迭代源为 None(异常结果)时直接返回,避免迭代崩溃
    if src is None:
        return detections

    masks_xyn = masks if (masks := getattr(result, "masks", None)) is not None and task == "segment" else None

    kpts_xyn, kpts_conf = None, None
    if task == "pose" and (kpts := getattr(result, "keypoints", None)) is not None:
        kpts_xyn = kpts.xyn  # (N, K, 2)
        kpts_conf = kpts.conf  # (N, K) 可能为 None

    for i, box in enumerate(src):
        cls_id = int(box.cls)
        det = Detection(
            class_id=cls_id,
            class_name=names[cls_id],
            confidence=float(box.conf),
            bbox=tuple(map(int, box.xyxy[0])),
        )

        if task == "obb":
            det.task = "obb"
            det.obb = tuple(float(v) for v in box.xywhr[0])

        if masks_xyn is not None and i < len(masks_xyn):
            det.task = "segment"
            det.mask_polygon = [(float(x), float(y)) for x, y in masks_xyn[i]]

        if kpts_xyn is not None and i < len(kpts_xyn):
            det.task = "pose"
            for k in range(len(kpts_xyn[i])):
                kx, ky = kpts_xyn[i][k]
                conf = float(kpts_conf[i][k]) if kpts_conf is not None else 1.0
                det.keypoints.append(Keypoint(x=float(kx), y=float(ky), confidence=conf))

        detections.append(det)

    return detections

class BaseBackend(ABC):
    """推理后端抽象接口，所有后端必须实现这三个方法"""

    @abstractmethod
    def load(self, model_path: str) -> None:
        """加载模型权重"""
        ...

    @abstractmethod
    def infer(self, frame: np.ndarray) -> list[Detection]:
        """
        输入: BGR 格式的帧 (H, W, 3)
        输出: 标准化的检测结果列表
        """
        ...

    @abstractmethod
    def release(self) -> None:
        """释放显存/NPU内存"""
        ...

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()