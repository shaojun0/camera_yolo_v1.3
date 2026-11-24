# _test_e2e_3d.py 端到端冒烟: YOLO OBB → parse_result → OxygenTank3DStrategy(真实权重)
# 多图循环: 每图独立策略(重力按各自首帧地面拟合/ParamNet兜底);
# patrol_confirm_rounds=1 —— 本脚本验门禁不验巡逻连续确认(连续确认已有桩测试覆盖)
import logging
import sys
import time

sys.path.insert(0, ".")

import cv2
from ultralytics import YOLO

from inference.backend_base import parse_result
from trigger.oxygen3d import OxygenTank3DStrategy

logging.basicConfig(level=logging.INFO)
logging.getLogger("trigger.oxygen3d").setLevel(logging.DEBUG)  # 放出门禁 cov/dev 日志

IMAGES = [
    r"D:\PycharmProjects\yolo_26\ultralytics\test_image\91.png",      # 回归: 站立瓶, 不应报
    r"F:\project\paramnet_yolo\data\test3d_2.jpg",                    # 躺倒回归: 应报 TIPPED(3653.png 已删除,改用同批备选)
    r"F:\project\paramnet_yolo\data\test3d_3.jpg",                    # 躺倒回归: 应报 TIPPED
    r"D:\PycharmProjects\yolo_26\ultralytics\test_image\08_mq.jpg",   # 遮挡误报帧: 应不再报
    r"D:\PycharmProjects\yolo_26\ultralytics\test_image\54_mq.jpg",   # YOLO置信度误报: 仅记录行为
]

model = YOLO("models/v11m_obb_oxygentank_1030_ft_v2.pt")

for IMG in IMAGES:
    print("=" * 70)
    print(f"[图] {IMG}")
    frame = cv2.imread(IMG)
    if frame is None:
        print("  读不到图, 跳过")
        continue

    t0 = time.time()
    result = model.predict(frame, conf=0.4, iou=0.45, verbose=False)[0]
    dets = parse_result(result, model.task)
    print(f"[{time.time()-t0:.0f}s] 检测 {len(dets)} 个")
    for d in dets:
        print(f"  bbox={d.bbox} conf={d.confidence:.3f} obb字段={'有' if d.obb else '无'}")

    s = OxygenTank3DStrategy(
        confidence=0.7, angle_threshold=45.0, bbox_ratio=2.0,
        refresh_interval=0.0, patrol_confirm_rounds=1,
    )
    tipped = s.evaluate(dets, frame=frame)
    print(f"[{time.time()-t0:.0f}s] 首次评估(bbox哨兵), 触发={tipped} — 后台管线初始化中")

    # 等待管线就绪(每图独立策略, 需重载 MoGe+SAM3 权重)
    while s._pipe is None and not s._pipe_failed:
        time.sleep(1)
        if time.time() - t0 > 420:
            break
    if s._pipe_failed:
        print("  3D 管线初始化失败, 跳过该图")
        continue
    print(f"[{time.time()-t0:.0f}s] 3D 管线就绪, 第二次评估:")

    tipped = s.evaluate(dets, frame=frame)
    print(f"[{time.time()-t0:.0f}s] evaluate 完成, 触发={tipped}")
    for r in s.describe(dets)["reasons"]:
        print(f"  [{r['src']}] conf={r['confidence']} {r['reason']}")

print("=" * 70)
print("e2e 冒烟完成")
