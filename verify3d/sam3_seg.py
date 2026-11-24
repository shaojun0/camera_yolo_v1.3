# verify3d/sam3_seg.py
"""SAM3 分割封装——基于 ultralytics 内置 SAM3(替代 sam3 源码包依赖)。

ultralytics 8.4.x 内置 SAM3 完整架构与权重(sam3.pt),支持 box prompt:
一次调用传 N 个 bbox 返回 N 张 mask(predictor 语义=每框一个 mask,
不存在源码版"返回全画面检出需 IoU 挑选"的问题)。
权重 sam3.pt 首次使用自动下载;内网部署手动放置到运行目录或传绝对路径
(可用环境变量 SAM3_WEIGHTS 覆盖)。
"""

import logging
import os
import time

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

SAM3_WEIGHTS = os.environ.get(
    "SAM3_WEIGHTS", r"E:\modelscope\hub\models\sam3\sam3.pt"
)
SAM3_DEVICE = os.environ.get("SAM3_DEVICE", "")  # 空=ultralytics 自动;服务器可设 cpu / npu:卡号
# 注: 此为 Meta 原始 checkpoint(modelscope 镜像),ultralytics 的 _load_checkpoint
# 可直接加载(detector.* key 剥离 + 严格度 False),无需申请 HuggingFace 门控权重。


class Sam3Segmenter:
    """ultralytics SAM3 封装: YOLO 框作 box prompt,输出贴身 mask 过滤点云背景。"""

    def __init__(self, weights=SAM3_WEIGHTS):
        from ultralytics import SAM

        self.model = SAM(weights)

    def masks_for_boxes(self, frame_bgr, boxes) -> list:
        """boxes: [(x1,y1,x2,y2), ...] 像素坐标 → [bool(H,W) mask 或 None]。

        一次调用完成全部框的分割(SAM3 图像编码只跑一次)。
        某个框无 mask 输出时对应位置为 None。
        """
        boxes = [tuple(map(int, b)) for b in boxes]
        if not boxes:
            return []

        # 鲲鹏 CPU 上 torch 2.1 aarch64 的 oneDNN/ACL 创建 matmul primitive 失败,
        # SAM3 推理期间临时关闭 mkldnn 走原生 CPU 核(本场景性能差异可忽略)
        prev_mkldnn = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        t0 = time.perf_counter()
        try:
            results = self.model(frame_bgr, bboxes=boxes, verbose=False, device=SAM3_DEVICE or None)
        finally:
            torch.backends.mkldnn.enabled = prev_mkldnn
        # 3D 轮每 refresh_interval 一条,NPU/CUDA 帧预算核算观测点
        logger.info("[SAM3] %d 框分割 %.2fs", len(boxes), time.perf_counter() - t0)
        r = results[0]
        h, w = frame_bgr.shape[:2]

        out = []
        for i in range(len(boxes)):
            mask = None
            if r.masks is not None and i < len(r.masks):
                m = r.masks.data[i].float().cpu().numpy() > 0.5
                if m.shape != (h, w):  # 模型分辨率与原图不一致时对齐
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                if m.any():
                    mask = m
            out.append(mask)
        return out

    def mask_from_box(self, frame_bgr, x1: int, y1: int, x2: int, y2: int):
        """单框兼容接口: 返回 bool(H,W) mask 或 None。"""
        return self.masks_for_boxes(frame_bgr, [(x1, y1, x2, y2)])[0]
