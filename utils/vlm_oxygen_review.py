# vlm_oxygen_review.py 氧气瓶倒伏 VLM 复核——本地部署 Qwen3.5VL(OpenAI 兼容接口)。
# 两种用法:
#   1) 服务内二次复核关卡: output/vlm_gate.py 的 VLMReviewGate 调 OxygenVLMReviewer
#   2) CLI 自测: python vlm_oxygen_review.py img1.jpg img2.png   (逐图判定,打印 JSON 结论)

import argparse
import base64
import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional

import cv2

Path("log").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    filename="log/vlm_review.log",
    filemode="a",
    encoding="utf-8"
)
logger = logging.getLogger("VLM_OxygenReview")

MODEL_NAME = os.environ.get("VLM_REVIEW_MODEL", "Qwen3.5VL-27B")
BASE_URL = os.environ.get("VLM_REVIEW_BASE_URL", "http://10.48.205.241:1025/qwenvl/v1")

# 复核提示词: 盲评(不带管线结论),判定标准与 3D 管线对齐(偏离竖直约45°以上为倒伏)
OXYGEN_REVIEW_PROMPT = """你是工业安全监控系统的复核员。请判断画面中是否存在"倒伏"的氧气瓶。

判定标准:
- 氧气瓶: 工业钢制高压气瓶,直立时瓶身竖直、瓶头朝上,顶部常有瓶帽或减压阀,瓶身常有蓝色/灰色涂装和环状条纹。
- 倒伏: 瓶身横躺于地面/台面,或明显倾斜(偏离竖直方向约45度以上),不再正常直立。
- 不算倒伏: 靠墙近直立斜靠的、放在推车/瓶架上正常摆放的、瓶头朝上放置的。
- 注意区分: 其他圆柱形物体(风机、水桶、油漆桶、灭火器、钢管)不是氧气瓶;画面中的人不算。

请输出 JSON(不要输出其他内容):
{"has_tank": 检出氧气瓶总数是否>0, "total_tanks": 氧气瓶总数(int), "tipped": 是否存在倒伏氧气瓶, "tipped_count": 倒伏数量(int), "confidence": "high或medium或low", "reason": "一句话中文理由,说明看到几瓶、姿态如何"}"""


# ── 基础工具 ──────────────────────────────────────────────────────────────

def encode_image_path(image_path: str) -> str:
    """读图 → data URL(自带正确 mime,避免服务端误判格式)。"""
    path = Path(image_path)
    media_map = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    media_type = media_map.get(path.suffix.lower(), "image/jpeg")
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return f"data:{media_type};base64,{data}"


def _clean(raw: str) -> str:
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    return raw.strip()


def _extract_json(text: str) -> Optional[dict]:
    """宽松提取 JSON:直接 parse → 截取首个 {...} 块。"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


class OxygenVLMReviewer:
    """同步 VLM 复核客户端: 报警线程直调,不可用/超时/解析失败由调用方 fail-open 兜底。"""

    def __init__(self, base_url: str, model: str, timeout: int = 120, api_key: str = "EMPTY"):
        from openai import OpenAI

        self.model = model
        self.timeout = timeout
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def review_frame_bgr(self, frame_bgr, max_tokens: int = 512) -> dict:
        """单帧(np.ndarray BGR)复核——生产链路入口。"""
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return {"parse_error": True, "raw": "cv2.imencode failed"}
        b64 = base64.b64encode(buf).decode()
        return self._review([f"data:image/jpeg;base64,{b64}"], max_tokens)

    def review_image_paths(self, image_paths: List[str], max_tokens: int = 512) -> dict:
        """按图片路径复核(可多张联合判断)——CLI 入口。"""
        urls = [encode_image_path(p) for p in image_paths]
        return self._review(urls, max_tokens)

    def _review(self, image_urls: List[str], max_tokens: int) -> dict:
        raw = self._call(image_urls, OXYGEN_REVIEW_PROMPT, max_tokens)
        verdict = _extract_json(raw)
        if verdict is None:
            verdict = {"parse_error": True, "raw": raw[:300]}
        return verdict

    def _call(self, image_urls: List[str], prompt: str, max_tokens: int) -> str:
        logger.info(f"vlm prompt:{prompt}")
        content = [{"type": "text", "text": prompt}]
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})

        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            timeout=self.timeout,
            temperature=0.2,
            messages=[{"role": "user", "content": content}],
        )
        try:
            # vLLM 对 response_format 支持随版本而异,不支持则降级重试
            response = self.client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs
            )
        except Exception as e:
            logger.warning(f"response_format 请求失败,降级重试: {e}")
            response = self.client.chat.completions.create(**kwargs)

        msg = response.choices[0].message
        raw = getattr(msg, "reasoning", None) or msg.content or ""
        logger.info(f"vlm response:{raw}")
        return _clean(raw)


# ── CLI 自测入口 ──────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="氧气瓶倒伏 VLM 复核自测(本地 Qwen3.5VL)")
    ap.add_argument("images", nargs="+", help="图片路径(可多张)")
    ap.add_argument("--multi", action="store_true", help="全部图片合并为一次调用联合判断")
    ap.add_argument("--timeout", type=int, default=120, help="单次调用超时(秒)")
    ap.add_argument("--base-url", default=BASE_URL, help="OpenAI 兼容端点")
    ap.add_argument("--model", default=MODEL_NAME, help="served model 名")
    args = ap.parse_args()

    reviewer = OxygenVLMReviewer(base_url=args.base_url, model=args.model, timeout=args.timeout)
    groups = [args.images] if args.multi else [[p] for p in args.images]
    ok = 0
    for paths in groups:
        v = reviewer.review_image_paths(paths)
        v["images"] = paths
        flag = "?" if v.get("parse_error") else ("TIPPED" if v.get("tipped") else "OK")
        print(f"[{flag}] {paths[0]}")
        print(f"    {json.dumps(v, ensure_ascii=False)}")
        ok += 0 if v.get("parse_error") else 1
    print(f"\n{ok}/{len(groups)} 组解析成功;日志在 log/vlm_review.log")


if __name__ == "__main__":
    main()
