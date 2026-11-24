import os
from contextlib import asynccontextmanager
from fastapi import FastAPI

from api.routes import router
from core.frame_buffer import Clip
from core.stream_manager import StreamManager
from output.clip_writer import ClipWriter
from output.clip_publisher import ClipPublisher
from output.alert_worker import AlertWorker
from output.vlm_gate import VLMReviewGate

from fastapi.middleware.cors import CORSMiddleware
from utils.my_logger import setup_logger
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


# 配置路径: 环境变量 CAMERA_YOLO_CONFIG 可覆盖,默认本地开发用 local.yaml
CONFIG_PATH = os.environ.get("CAMERA_YOLO_CONFIG", r"config/local.yaml")

logger = setup_logger()
logger.info("启动服务")
clip_writer = ClipWriter()
clip_publisher = ClipPublisher(CONFIG_PATH)
vlm_gate = VLMReviewGate(CONFIG_PATH)
# alert_worker = AlertWorker(clip_writer=clip_writer, write_full_clip=True)
alert_worker = AlertWorker(clip_writer=clip_writer, clip_publisher=clip_publisher, write_full_clip=True, vlm_gate=vlm_gate)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动
    import api.routes as r
    # r.manager = StreamManager(on_clip_ready=on_clip_ready)
    r.manager = StreamManager(on_clip_ready=alert_worker.submit, batch_size=4, config_path=CONFIG_PATH)

    alert_worker.start()
    yield
    # 关闭
    r.manager.shutdown()
    alert_worker.stop()
    logger.info("[StreamManager] 全部停止")

app = FastAPI(title="视频分析服务", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/front", StaticFiles(directory="front"), name="front")
app.include_router(router)


@app.get("/")
def index():
    return FileResponse(r"front/index.html")
# uvicorn main:app --reload
# uvicorn main:app --host localhost --port 8000

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000)

# modelscope download --model apple/deeplabv3-mobilevit-small README.md --local_dir ./dir
# modelscope download --model facebook/sam3 --local_dir D:\load\modelscope\hub\models\sam3