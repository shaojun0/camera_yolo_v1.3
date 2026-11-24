# core/stream_worker_av.py

import queue
import threading
import time
import logging
import numpy as np
import av

from core.gpu_infer_worker import InferTask
from utils.hikvision import get_preview_url, ArtemisConfig

logger = logging.getLogger(__name__)


class StreamWorker(threading.Thread):

    def __init__(
        self,
        camera_id: str,
        url: str | None,
        infer_queue: queue.Queue,
        fps_limit: int = 10,
        artemis_config: ArtemisConfig | None = None,
    ):
        super().__init__(daemon=True, name=f"stream-{camera_id}")

        self.camera_id = camera_id
        self._raw_url = url      # 原始 url（本地视频 / 普通 RTSP）
        self.infer_queue = infer_queue
        self.fps_limit = fps_limit
        self._artemis_config = artemis_config   # ✅ 海康配置改为形参传入

        self._stop_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_lock = threading.Lock()
        self._dropped_frames = 0
        # 文件源判定只做一次(视频文件按时间轴实时播放并循环; RTSP/海康为实时流)
        self._is_file = bool(self._raw_url) and not str(self._raw_url).startswith("rtsp")

    # --------------------------------------------------

    def stop(self):
        """请求停止线程。

        只设置事件，不做任何 container 操作——PyAV 的 container 不是
        线程安全的，从其他线程 close 正在解码的 container 会导致
        段错误/进程直接退出；且 PyAV 不暴露 FFmpeg 的 interrupt_callback。

        线程退出依赖两点：
        1. 解码循环每层迭代都检查 _stop_event（正常情况毫秒级退出）
        2. 网络卡死时由 stimeout 兜底：读超时抛异常，run() 检测到停止事件后退出
        """
        self._stop_event.set()

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames
    # --------------------------------------------------

    def _get_stream_url(self) -> str:
        """
        ✅ 如果有固定 url 就直接用
        ✅ 如果没有（None），说明走海康 camera_id，需要 artemis_config
        """
        if self._raw_url:
            return self._raw_url

        if self._artemis_config is None:
            raise ValueError(
                f"[{self.camera_id}] url 为空且未提供 artemis_config，无法取流"
            )

        # ✅ 动态获取海康 RTSP
        return get_preview_url(self._artemis_config, self.camera_id)

    # --------------------------------------------------

    def run(self) -> None:

        while not self._stop_event.is_set():

            container = self._open_container()

            if container is None:
                if self._stop_event.is_set():
                    break  # stop() 触发的打开失败，不再重试
                logger.info(f"[{self.camera_id}] 打开失败，2秒后重试")
                time.sleep(2)
                continue

            try:
                self._decode_loop(container)
            except Exception as e:
                # interrupt_callback 触发/stop 后的 I/O 中断会走到这里，属正常退出
                if self._stop_event.is_set():
                    break
                logger.error(f"[{self.camera_id}] 解码异常: {e}")
            finally:
                # container 只由本线程打开和关闭（PyAV 非线程安全）
                try:
                    container.close()
                except Exception:
                    pass

            if not self._stop_event.is_set():
                if self._is_file:
                    # 视频文件播完立即循环重开(不等重连间隔),保证前端始终有画面
                    logger.info(f"[{self.camera_id}] 文件播放结束,0.1秒后循环")
                    time.sleep(0.1)
                else:
                    logger.info(f"[{self.camera_id}] 断线，准备重连...")
                    time.sleep(2)

        logger.info(f"[{self.camera_id}] 已停止")

    # --------------------------------------------------

    def _open_container(self):

        try:
            stream_url = self._get_stream_url()

            logger.info(f"[{self.camera_id}] 正在打开流")

            container = av.open(
                stream_url,
                options={
                    "rtsp_transport": "tcp",
                    "fflags": "nobuffer",
                    "flags": "low_delay",
                    "max_delay": "0",
                    # stimeout(微秒): socket 读超时，网络卡死时抛异常触发重连/退出，
                    # 同时保证 stop() 后线程最多 stimeout 内退出
                    "stimeout": "5000000",
                },
            )

            logger.info(f"[{self.camera_id}] 打开成功")
            return container

        except Exception as e:
            logger.error(f"[{self.camera_id}] 打开失败: {e}")
            return None

    # --------------------------------------------------

    def _decode_loop(self, container):

        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        source_fps = float(stream.average_rate or 25)
        skip_every = max(1, round(source_fps / max(1, self.fps_limit)))

        frame_idx = 0
        decoded_idx = 0

        # 文件源：按视频时间轴实时播放，防止全速解码导致画面快进
        is_file = self._is_file
        time_base = float(stream.time_base or 0) if stream.time_base else 0
        start_wall = time.monotonic()
        first_pts = None

        for packet in container.demux(stream):

            if self._stop_event.is_set():
                break

            for frame in packet.decode():

                if self._stop_event.is_set():
                    break

                # 文件源节流：视频时间 vs 真实时间
                if is_file and frame.pts is not None and time_base > 0:
                    if first_pts is None:
                        first_pts = frame.pts
                    video_elapsed = (frame.pts - first_pts) * time_base
                    wall_elapsed = time.monotonic() - start_wall
                    if video_elapsed > wall_elapsed:
                        time.sleep(min(video_elapsed - wall_elapsed, 0.5))

                decoded_idx += 1
                img = frame.to_ndarray(format="bgr24")

                with self._latest_lock:
                    self._latest_frame = img

                if decoded_idx % skip_every != 0:
                    continue

                frame_idx += 1

                task = InferTask(
                    camera_id=self.camera_id,
                    frame_idx=frame_idx,
                    frame=img,
                )

                try:
                    self.infer_queue.put_nowait(task)
                except queue.Full:
                    self._dropped_frames += 1
                    try:
                        self.infer_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.infer_queue.put_nowait(task)
                    except queue.Full:
                        pass