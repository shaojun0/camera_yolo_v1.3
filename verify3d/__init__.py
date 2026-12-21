# verify3d —— 氧气瓶倒伏 3D 几何判定模块(MoGe 点云重力 + SAM3 分割 + PCA/几何轴向)
# 来源: paramnet_yolo 项目(F:\project\paramnet_yolo) vendor 进本仓库;
# 服务器 NPU 部署使用社区适配 fork:
#   MoGe  → github.com/970334745/MoGe2-Ascend-NPU   (utils3d_moge 同源)
#   SAM3  → github.com/970334745/SAM3-Ascend-NPU    (torch_npu 直迁 + UltraFast 视频加速)

from .gravity import GravityEstimator, MoGeGravity, resolve_device
from .geometry import judge_mask_geometry
from .tipping import (
    TippingJudge,
    merge_collinear_segments,
    obb_polygon,
    seg_quality_gate,
    split_mask_components,
)

__all__ = [
    "GravityEstimator",
    "MoGeGravity",
    "TippingJudge",
    "judge_mask_geometry",
    "merge_collinear_segments",
    "obb_polygon",
    "seg_quality_gate",
    "split_mask_components",
]


def __getattr__(name):
    # sam3_seg 惰性导入:SAM3 加载较重,不用 --sam3 时不付出 import 代价
    if name == "Sam3Segmenter":
        from .sam3_seg import Sam3Segmenter

        return Sam3Segmenter
    raise AttributeError(name)
