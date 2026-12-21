# trigger/oxygen3d.py
"""氧气瓶倒伏 3D 判定策略——融合 paramnet_yolo 三维方案(技术方案 v2 三速架构精简版)。

节奏(对齐 §8 哨兵/复核/巡逻):
  哨兵层(每次评估,廉价): OBB 轴向与重力场的 2D 夹角(优先,检测带 obb 时);
                          无 obb 或管线未就绪时退 bbox 宽/高比。不跑 SAM3/MoGe。
  复核层(立即):        2D 哨兵报警 → 立即跑一轮 SAM3+MoGe 3D 定案。每次报警情节
                          (2D 报警→解除)只复核一次,避免每帧重跑。
  巡逻层(refresh_interval,默认 60 秒): 到点跑一轮 3D,兜住 2D 判据的盲区
                          (顺视线躺倒 bbox 宽高比不变、2D 夹角也测不出)。
  两轮 3D 之间:          哨兵结论即最终结论。

初始化: 首帧起后台线程加载 MoGe/SAM3/ParamNet 权重(约 40 秒),期间哨兵用 bbox 回答,
不阻塞推理线程、前端不冻结。verify3d 依赖缺失时永久 bbox 兜底并告警一次。

判定优先级: 3D(本轮) > 2D 哨兵 > bbox。
"""

import logging
import os
import threading
import time

import numpy as np

from inference.backend_base import Detection
from trigger.trigger_base import BaseTriggerStrategy

logger = logging.getLogger(__name__)


class OxygenTank3DStrategy(BaseTriggerStrategy):
    """氧气瓶倒伏 3D 判定(源 paramnet_yolo 方案)。

    confidence: 氧气瓶检出置信度门槛;angle_threshold: 倒伏夹角阈值(度);
    bbox_ratio: bbox 哨兵的宽/高比阈值;refresh_interval: 巡逻层 3D 轮询周期(秒);
    elongation_min: 3D 伸长比可信下限,低于此值在理由中标注"建议人工复核";
    gate_axis_dev/gate_coverage: 分割质量门禁(裁后 mask 主轴 vs OBB 长轴偏差上限/度、
    mask 与 OBB 旋转框最低覆盖率;另有泄漏比检查固定 0.5),不过则退回哨兵结论
    (防遮挡物混入 mask 污染 PCA 轴向);
    patrol_confirm_rounds: 巡逻轮(无 2D 证据)3D 报警需连续 N 轮一致,1=旧行为。
    geometry_rule: 3D 几何链,``pca``=原 PCA 逻辑;``2d_cyl``=2D minrect AND
    法向圆柱;``2d``=只看 2D minrect。后两者使用 verify3d.geometry 的新实现。
    geometry_min_points/geometry_min_whole_points: 2D+圆柱规则的簇点数门和
    整 mask 小样本门。
    """

    def __init__(
        self,
        confidence: float = 0.7,
        angle_threshold: float = 45.0,
        bbox_ratio: float = 2.0,
        refresh_interval: float = 60.0,
        elongation_min: float = 2.0,
        gate_axis_dev: float = 25.0,
        gate_coverage: float = 0.4,
        patrol_confirm_rounds: int = 2,
        geometry_rule: str = "pca",
        geometry_min_points: int = 50,
        geometry_min_whole_points: int = 0,
    ):
        if geometry_rule not in ("pca", "2d", "2d_cyl"):
            raise ValueError(
                f"geometry_rule must be pca/2d/2d_cyl, got {geometry_rule!r}"
            )
        self.confidence = confidence
        self.angle_threshold = angle_threshold
        self.bbox_ratio = bbox_ratio
        self.refresh_interval = refresh_interval
        self.elongation_min = elongation_min
        self.gate_axis_dev = gate_axis_dev
        self.gate_coverage = gate_coverage
        self.patrol_confirm_rounds = max(int(patrol_confirm_rounds), 1)
        self.geometry_rule = geometry_rule
        self.geometry_min_points = int(geometry_min_points)
        self.geometry_min_whole_points = int(geometry_min_whole_points)
        self._pipe = None               # (est, seg, judge),后台线程构建完成才赋值
        self._pipe_failed = False       # 初始化失败后不再重试
        self._init_started = False      # 防止重复启动初始化线程
        self._last_3d = float("-inf")   # 上次 3D 轮次时间
        self._confirmed_2d_alarm = False  # 当前报警情节已复核过 3D
        self._patrol_streak = 0         # 巡逻轮 3D 报警连续一致计数
        self._last_reasons = []
        self._last_triggered = []

    # ------------------------------------------------------------------
    # 管线初始化(后台线程,不阻塞推理)
    # ------------------------------------------------------------------

    def _start_pipeline_init(self, frame: np.ndarray):
        """返回就绪的管线;未就绪/失败返回 None(哨兵用 bbox 回答)。"""
        if self._pipe is not None:
            return self._pipe
        if self._pipe_failed or self._init_started:
            return None
        self._init_started = True

        def _build():
            try:
                # NPU 部署: 服务器版 ultralytics 会引入 transfer_to_npu,把 .to("cuda")
                # 映射到"当前 NPU 设备"(默认 npu:0)。共享服务器上 0 号卡常被其他业务
                # 占用,这里显式切到与 YOLO 相同的卡号,避免设备初始化失败(507033)。
                try:
                    import torch
                    import torch_npu
                    torch.npu.set_device(int(os.environ.get("VERIFY3D_NPU_DEVICE", "7")))
                except ImportError:
                    pass  # 非 NPU 环境(CUDA/CPU)无 torch_npu,跳过
                from verify3d import MoGeGravity, Sam3Segmenter, TippingJudge
                from verify3d.gravity import resolve_device

                est = MoGeGravity(device=resolve_device()).calibrate([frame])
                if est.ground_fit_ok:
                    src = f"地面拟合(内点率 {est.inlier_ratio:.0%})"
                else:
                    src = "ParamNet兜底(地面拟合不可用)"
                self._pipe = (est, Sam3Segmenter(), TippingJudge(est, self.angle_threshold))
                logger.info("[Oxygen3D] 3D 管线就绪,重力来源: %s", src)
            except Exception:
                self._pipe_failed = True
                logger.exception("[Oxygen3D] 3D 管线初始化失败,退回 bbox 哨兵")

        threading.Thread(target=_build, daemon=True, name="oxygen3d-init").start()
        return None

    # ------------------------------------------------------------------
    # 哨兵层(每帧,廉价): OBB 轴向角 / bbox 宽高比
    # ------------------------------------------------------------------

    def _bbox_verdict(self, det: Detection) -> dict:
        x1, y1, x2, y2 = map(int, det.bbox)
        ratio = (y2 - y1) / max(x2 - x1, 1e-6)
        tipped = ratio < 1.0 / max(self.bbox_ratio, 1e-6)
        return {
            "tipped": bool(tipped),
            "reason": (
                f"宽高比{ratio:.2f}低于1/{self.bbox_ratio:.1f},疑似倒伏(bbox哨兵)"
                if tipped
                else f"宽高比{ratio:.2f}未达倒伏(1/{self.bbox_ratio:.1f})(bbox哨兵)"
            ),
            "src": "bbox",
        }

    def _sentinel_verdict(self, pipe, det: Detection) -> dict:
        if pipe is not None and det.obb is not None:
            est, seg, judge = pipe
            tipped2d, angle2d = judge.judge_by_obb(*det.obb)
            if tipped2d is not None:
                return {
                    "tipped": bool(tipped2d),
                    "reason": (
                        f"2D OBB轴向夹角{angle2d:.1f}°超过阈值{self.angle_threshold}°"
                        if tipped2d
                        else f"2D OBB轴向夹角{angle2d:.1f}°未超阈值{self.angle_threshold}°"
                    ),
                    "src": "2D",
                }
        return self._bbox_verdict(det)

    # ------------------------------------------------------------------
    # 3D 轮次: SAM3 → 3D → 2D → bbox 逐级兜底
    # ------------------------------------------------------------------

    def _judge_one(self, pipe, frame: np.ndarray, det: Detection, mask=None) -> dict:
        """mask: 预先批量分割好的该目标 mask(bool H×W),None 时降级 2D/bbox。"""
        est, seg, judge = pipe

        if mask is not None:
            mask = mask.astype(np.uint8)

        # 3D: mask 切点云,按连通域逐块判(粘连防御),取夹角最大的块下结论
        if mask is not None and mask.sum() >= 10:
            # 遮挡门禁:有 OBB 才做(2D 检测器无 OBB 时保持旧行为)。
            # mask 先裁进 OBB 旋转框,再查轴向一致性/覆盖率;不过→退回哨兵结论,
            # 防遮挡物混入 mask 把 PCA 轴向带斜造成误报。
            if det.obb is not None:
                from verify3d import seg_quality_gate

                ok, ginfo = seg_quality_gate(
                    mask, det.obb, self.gate_axis_dev, self.gate_coverage
                )
                logger.debug(
                    "[Oxygen3D] 门禁 cov=%.2f dev=%s ok=%s",
                    ginfo["coverage"], ginfo["axis_dev"], ok,
                )
                if not ok:
                    v = self._sentinel_verdict(pipe, det)
                    v["reason"] = f"3D跳过({ginfo['reason']}),{v['reason']}"
                    return v
                mask = ginfo["mask"].astype(np.uint8)

            # 新几何链:可选 2D minrect AND 法向圆柱(或仅 2D minrect)。
            # 这是完整判定路径,不再走下面的 PCA/2D 逐级降级;unknown 时保守不报警。
            if self.geometry_rule != "pca":
                r = judge.judge_by_geometry(
                    mask,
                    rule=self.geometry_rule,
                    min_points=self.geometry_min_points,
                    min_whole_points=self.geometry_min_whole_points,
                )
                return {
                    "tipped": bool(r["tipped"]),
                    "reason": (
                        f"几何规则{self.geometry_rule}: {r['reason']}"
                    ),
                    "src": "3D",
                }

            from verify3d import merge_collinear_segments, split_mask_components

            # 连通域拆分(粘连防御) → 共线段合并成整体(遮挡隔断防御) → 逐簇判
            segments = []
            for comp in split_mask_components(mask):
                pts = est.points_in_mask(comp.astype(bool), margin=0.5)
                if len(pts) >= 50:
                    segments.append(np.asarray(pts, dtype=np.float64))

            best = None        # (angle, elong, tipped) 仅收录伸长比达标的簇
            n_low_elong = 0
            for bottle_pts in merge_collinear_segments(segments):
                tipped3d, angle3d, elong3d = judge.judge_by_3d(
                    bottle_pts, elongation_min=self.elongation_min
                )
                if tipped3d is None:
                    continue
                if elong3d < self.elongation_min:
                    # 团状簇(SAM3 噪声粘连/泄漏块)的 PCA 轴向近乎随机,
                    # 参与取最大夹角会引入误报 → 不得进入定论
                    n_low_elong += 1
                    continue
                if best is None or angle3d > best[0]:
                    best = (angle3d, elong3d, tipped3d)
            if best is not None:
                angle, elong, tipped = best
                return {
                    "tipped": bool(tipped),
                    "reason": (
                        f"3D夹角{angle:.1f}°{'超过' if tipped else '未超'}阈值{self.angle_threshold}°(伸长比{elong:.1f})"
                    ),
                    "src": "3D",
                }
            if n_low_elong:
                # 全部为团状分量 → 3D 不可信,不在此下结论,落到下方 2D mask 降级
                logger.debug(
                    "[Oxygen3D] %d 个连通域均为团状(伸长比<%s),3D 降级", n_low_elong, self.elongation_min
                )

        # 2D 降级: mask 长轴与该处重力场夹角
        if mask is not None:
            tipped2d, angle2d, _ = judge.judge_by_mask(mask)
            if tipped2d is not None:
                return {
                    "tipped": bool(tipped2d),
                    "reason": (
                        f"2D轴向夹角{angle2d:.1f}°{'超过' if tipped2d else '未超'}阈值"
                        f"{self.angle_threshold}°(3D点不足,降级)"
                    ),
                    "src": "2D",
                }

        return self._bbox_verdict(det)

    # ------------------------------------------------------------------
    # 策略接口
    # ------------------------------------------------------------------

    def evaluate(self, detections: list[Detection], frame=None) -> bool:
        hits = [
            d for d in detections
            if d.class_name == "oxygen_tank" and d.confidence >= self.confidence
        ]
        self._last_reasons = []
        self._last_triggered = []
        if not hits:
            return False

        try:
            if os.environ.get("VERIFY3D_NPU_DEVICE"):
                import torch_npu
                torch.npu.set_device(int(os.environ["VERIFY3D_NPU_DEVICE"]))
        except ImportError:
            pass
        except Exception:
            pass  # 设备对齐失败不阻断

        pipe = self._start_pipeline_init(frame) if frame is not None else None
        now = time.monotonic()

        # 哨兵层(每帧,廉价,不跑 SAM3/MoGe)
        verdicts = [self._sentinel_verdict(pipe, d) for d in hits]
        any_2d_alarm = any(v["tipped"] for v in verdicts)

        # 3D 轮次: 2D 报警 → 立即复核(每个报警情节一轮);否则巡逻周期到点才跑
        run_3d = False
        if pipe is not None:
            patrol_due = (now - self._last_3d) >= self.refresh_interval
            confirm = any_2d_alarm and not self._confirmed_2d_alarm
            run_3d = patrol_due or confirm

        if run_3d:
            est, seg, _judge = pipe
            est.refresh(frame)
            self._last_3d = now
            self._confirmed_2d_alarm = any_2d_alarm
            # 批量分割: 一次调用取全部目标 mask(SAM3 图像编码只跑一次)
            try:
                seg_masks = seg.masks_for_boxes(frame, [tuple(map(int, d.bbox)) for d in hits])
            except Exception:
                logger.exception("[Oxygen3D] SAM3 分割异常,本轮全部目标降级 2D/bbox")
                seg_masks = [None] * len(hits)
            for d, v, mask in zip(hits, verdicts, seg_masks):
                r3 = self._judge_one(pipe, frame, d, mask=mask)
                v["tipped"] = r3["tipped"]
                v["reason"] = r3["reason"]
                v["src"] = r3["src"]
        elif not any_2d_alarm:
            # 2D 报警解除 → 复位,下次报警重新触发一轮 3D 复核
            self._confirmed_2d_alarm = False

        # 巡逻轮(无2D证据)的 3D 报警需连续 patrol_confirm_rounds 轮一致才生效;
        # confirm 路径(2D已报警)不受限。有2D证据的轮次将计数复位。
        if not any_2d_alarm:
            if any(v["tipped"] and v["src"] == "3D" for v in verdicts):
                self._patrol_streak += 1
                if self._patrol_streak < self.patrol_confirm_rounds:
                    for v in verdicts:
                        if v["tipped"] and v["src"] == "3D":
                            v["tipped"] = False
                            v["reason"] += (
                                f"(巡逻第{self._patrol_streak}/{self.patrol_confirm_rounds}轮,待连续确认)"
                            )
            else:
                self._patrol_streak = 0
        else:
            self._patrol_streak = 0

        self._last_reasons = [
            {
                "class_name": d.class_name,
                "confidence": round(d.confidence, 3),
                "reason": v["reason"],
                "src": v["src"],
            }
            for d, v in zip(hits, verdicts)
        ]
        self._last_triggered = [d for d, v in zip(hits, verdicts) if v["tipped"]]
        return bool(self._last_triggered)

    def get_triggered_detections(self, detections: list[Detection]) -> list[Detection]:
        return self._last_triggered

    def describe(self, detections: list[Detection]) -> dict:
        return {
            "strategy": type(self).__name__,
            "params": dict(vars(self)),
            "reasons": list(self._last_reasons),
        }
