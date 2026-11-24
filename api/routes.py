import asyncio
import base64
import os
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from core.stream_manager import StreamManager, StreamConfig, StreamInfo

router = APIRouter()
manager: StreamManager = None


# ------------------------------------------------------------------
# 请求/响应模型
# ------------------------------------------------------------------

class AddStreamRequest(BaseModel):
    url: str | int | None = None
    model: str
    strategy: str
    allowed_classes: list[str] | None = None
    camera_id: str | None = None
    pre_frames: int = 30
    post_frames: int = 30
    cooldown: float = 30.0
    fps_limit: int = 10

class SwapModelRequest(BaseModel):
    model: str

class SwapStrategyRequest(BaseModel):
    strategy: str

class SwapAllowedClassesRequest(BaseModel):
    allowed_classes: list[str] | None = None

class AddStreamResponse(BaseModel):
    camera_id: str


# ------------------------------------------------------------------
# 视频流路由
# ------------------------------------------------------------------

@router.post("/streams", response_model=AddStreamResponse,
    summary="启动一路视频流")
def add_stream(req: AddStreamRequest):
    if not req.url and not req.camera_id:
        raise HTTPException(status_code=400, detail="url 和 camera_id 至少提供一个")

    config = StreamConfig(
        # url 优先直接拉流（本地视频/RTSP）；为空时由 camera_id 走海康取流
        url=req.url,
        model=req.model,
        strategy=req.strategy,
        allowed_classes=req.allowed_classes,
        pre_frames=req.pre_frames,
        post_frames=req.post_frames,
        cooldown=req.cooldown,
        fps_limit=req.fps_limit,
        # 指定了就用指定 id；否则自动生成（本地视频场景仍会返回一个 id 给下游）
        camera_id=req.camera_id or str(uuid.uuid4())[:8],
    )
    try:
        camera_id = manager.add(config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return AddStreamResponse(camera_id=camera_id)


@router.delete("/streams/{camera_id}",
    summary="停止一路视频流")
def remove_stream(camera_id: str):
    try:
        manager.remove(camera_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"detail": f"{camera_id} 已停止"}


@router.put("/streams/{camera_id}/model",
    summary="热切换模型")
def swap_model(camera_id: str, req: SwapModelRequest):
    try:
        manager.swap_model(camera_id, req.model)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        # 拉流线程未能及时退出，切换已中止，流保持原状态
        raise HTTPException(status_code=503, detail=str(e))
    return {"detail": f"{camera_id} 模型已切换为 {req.model}"}


@router.put("/streams/{camera_id}/strategy",
    summary="热切换策略")
def swap_strategy(camera_id: str, req: SwapStrategyRequest):
    try:
        manager.swap_strategy(camera_id, req.strategy)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"detail": f"{camera_id} 策略已切换为 {req.strategy}"}


@router.put("/streams/{camera_id}/classes",
    summary="热切换关注类别")
def swap_classes(camera_id: str, req: SwapAllowedClassesRequest):
    try:
        manager.swap_allowed_classes(camera_id, req.allowed_classes)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"detail": f"{camera_id} classes 已更新为 {req.allowed_classes}"}


@router.put("/streams/{camera_id}/pause",
    summary="暂停视频流")
def pause_stream(camera_id: str):
    try:
        manager.pause_stream(camera_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"detail": f"{camera_id} 已暂停"}


@router.put("/streams/{camera_id}/resume",
    summary="恢复视频流")
def resume_stream(camera_id: str):
    try:
        manager.resume_stream(camera_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"detail": f"{camera_id} 已恢复"}


@router.get("/streams", response_model=list[StreamInfo],
    summary="查看所有活跃流")
def list_streams():
    return manager.list_streams()


# ------------------------------------------------------------------
# 资源查询
# ------------------------------------------------------------------

@router.get("/models", summary="查看可用模型")
def list_models():
    return {"models": manager.list_models()}


@router.get("/strategies", summary="查看可用策略")
def list_strategies():
    return {"strategies": manager.list_strategies()}


@router.get("/videos", summary="查看可用本地视频")
def list_videos():
    video_dir = "media/video"
    if not os.path.exists(video_dir):
        return {"videos": []}
    files = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mkv'))]
    return {"videos": files}


# ------------------------------------------------------------------
# WebSocket 视频推流
# ------------------------------------------------------------------

# COCO 姿态骨架连接 (关键点索引对)，仅绘制存在的索引
POSE_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # 头部
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # 上肢
    (5, 11), (6, 12), (11, 12),               # 躯干
    (11, 13), (13, 15), (12, 14), (14, 16),   # 下肢
]

# 归一化多边形/关键点 -> 像素坐标
def _to_px(pt: tuple[float, float], w: int, h: int) -> tuple[int, int]:
    return int(pt[0] * w), int(pt[1] * h)


def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    h, w = frame.shape[:2]
    overlay = frame.copy()

    for d in detections:
        # seg: 半透明填充掩码多边形
        if d.has_mask:
            pts = np.array([_to_px(p, w, h) for p in d.mask_polygon], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], (180, 105, 255))  # 粉紫色
        # pose: 绘制关键点和骨架连线
        elif d.has_keypoints:
            kpts_px = [_to_px((k.x, k.y), w, h) if k.confidence > 0.3 else None
                       for k in d.keypoints]
            for a, b in POSE_SKELETON:
                if a < len(kpts_px) and b < len(kpts_px) and kpts_px[a] and kpts_px[b]:
                    cv2.line(frame, kpts_px[a], kpts_px[b], (0, 255, 0), 2)
            for p in kpts_px:
                if p:
                    cv2.circle(frame, p, 3, (0, 0, 255), -1)

    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)  # 掩码半透明叠加

    for d in detections:
        color = (0, 229, 255)
        if d.task == "segment":
            color = (255, 105, 180)
        elif d.task == "pose":
            color = (0, 255, 0)

        if d.obb is not None:
            # obb: 画旋转框(与瓶身贴合)。d.obb 的 rot 已是弧度,直接用
            cx, cy, bw, bh, rot = d.obb
            ang = float(rot)
            rot_m = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            hw, hh = bw / 2.0, bh / 2.0
            corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
            pts = np.int32((corners @ rot_m.T) + np.array([cx, cy]))
            cv2.polylines(frame, [pts], True, color, 2)
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        else:
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{d.class_name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return frame


@router.websocket("/streams/{camera_id}/ws")
async def stream_ws(websocket: WebSocket, camera_id: str):
    await websocket.accept()

    if manager._stream_workers.get(camera_id) is None:
        await websocket.close(code=4004)
        return

    try:
        while True:
            # 统一从 StreamManager 取帧和检测结果
            frame, detections = manager.get_latest(camera_id)

            if frame is None:
                await asyncio.sleep(0.03)
                continue

            annotated = draw_detections(frame.copy(), detections)
            _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
            b64 = base64.b64encode(buf).decode()

            try:
                await websocket.send_json({
                    "frame": b64,
                    "detections": [
                        {
                            "class_name": d.class_name,
                            "confidence": round(d.confidence, 3),
                            "bbox": list(d.bbox),
                        }
                        for d in detections
                    ],
                })
            except Exception:
                # 客户端断开/传输已关闭: 退出该查看器循环,不刷 traceback
                break

            await asyncio.sleep(0.033)

    except WebSocketDisconnect:
        pass