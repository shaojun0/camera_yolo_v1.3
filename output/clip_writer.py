# output/clip_writer.py
import os
import json
import cv2
import threading
import queue
from core.frame_buffer import Clip

import logging
logger = logging.getLogger(__name__)

class ClipWriter:
    """
    存本地
    """
    def __init__(self, output_dir: str = "media", sample_frames: int = 3):
        self.output_dir = output_dir
        self.sample_frames = sample_frames
        os.makedirs(output_dir, exist_ok=True)

    def write(self, clip: Clip):
        """落盘帧图片 + meta.json,返回标注告警帧(供 VLM 复核关卡使用)"""
        alert_frame = self.write_alert_frame(clip)

        clip_dir = os.path.join(self.output_dir, "clips", f"{clip.camera_id}_{clip.triggered_at:.2f}")
        os.makedirs(clip_dir, exist_ok=True)

        # 抽帧
        frames = self._sample(clip)
        for i, entry in enumerate(frames):
            cv2.imwrite(os.path.join(clip_dir, f"{i:03d}.jpg"), entry.frame)

        # 写 meta
        meta = {
            "camera_id": clip.camera_id,
            "triggered_at": clip.triggered_at,
            "total_frames": len(clip.frames),
            "sampled_frames": len(frames),
            "event_detections": [
                {"class_name": d.class_name, "confidence": d.confidence, "bbox": list(d.bbox)}       
                for d in clip.event_detections
            ]
        }
        with open(os.path.join(clip_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return alert_frame

    def write_alert_frame(self, clip: Clip):
        '''
        保存触发告警帧，带框（OBB 检出画旋转多边形，与直播视图一致）。
        返回标注帧(np.ndarray BGR)——VLM 复核关卡用同一张图。
        '''
        import math

        alert_dir = os.path.join(self.output_dir, "alerts")
        os.makedirs(alert_dir, exist_ok=True)

        frame = clip.trigger_frame.frame.copy()

        # 画框
        for detection in clip.event_detections:
            color = (0, 229, 255)
            if detection.obb is not None:
                cx, cy, bw, bh, rot = detection.obb
                pts = cv2.boxPoints(((cx, cy), (bw, bh), math.degrees(rot)))
                pts = pts.astype(int)
                x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
                cv2.polylines(frame, [pts], True, color, 2)
            else:
                x1, y1, x2, y2 = detection.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        filename = f"{clip.camera_id}_{clip.triggered_at:.2f}_alert.jpg"
        cv2.imwrite(os.path.join(alert_dir, filename), frame)
        return frame


    def _sample(self, clip: Clip):
        frames = clip.frames
        total = len(frames)
        if total <= self.sample_frames:
            return frames
        indices = [round(i * (total - 1) / (self.sample_frames - 1)) for i in range(self.sample_frames)]
        return [frames[i] for i in indices]
    

