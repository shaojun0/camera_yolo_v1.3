import hashlib
import hmac
import base64
import time
import uuid
import json
import requests

# 关闭 SSL 警告（海康私有平台常用自签证书）
requests.packages.urllib3.disable_warnings()


class ArtemisConfig:
    def __init__(self, host, app_key, app_secret, https=True):
        # host 只要 "10.29.3.19:443" 这种形式，不带协议头
        self.host = host
        self.app_key = app_key
        self.app_secret = app_secret
        self.scheme = "https" if https else "http"


def _sign(app_secret: str, method: str, headers: dict, path: str, accept="application/json", content_type="application/json"):
    """
    海康 Artemis 签名算法：
    StringToSign = METHOD\nAccept\nContent-MD5\nContent-Type\nDate\n
                   x-ca-key:xxx\nx-ca-nonce:xxx\nx-ca-timestamp:xxx\n
                   path
    对 headers 按 key 字典序排序后拼接
    """
    lines = [method, accept, "", content_type, ""]
    for k in sorted(headers.keys()):
        lines.append(f"{k}:{headers[k]}")
    lines.append(path)
    string_to_sign = "\n".join(lines)

    digest = hmac.new(
        app_secret.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return base64.b64encode(digest).decode("utf-8")


def artemis_post(config: ArtemisConfig, path: str, body: dict):
    method = "POST"
    accept = "application/json"
    content_type = "application/json"
    timestamp = str(int(time.time() * 1000))
    nonce = str(uuid.uuid4())

    custom_headers = {
        "x-ca-key": config.app_key,
        "x-ca-timestamp": timestamp,
        "x-ca-nonce": nonce,
    }

    signature = _sign(config.app_secret, method, custom_headers, path, accept, content_type)

    headers = {
        "Accept": accept,
        "Content-Type": content_type,
        "x-ca-key": config.app_key,
        "x-ca-timestamp": timestamp,
        "x-ca-nonce": nonce,
        "x-ca-signature-headers": "x-ca-key,x-ca-timestamp,x-ca-nonce",
        "x-ca-signature": signature,
    }

    full_url = f"{config.scheme}://{config.host}{path}"
    resp = requests.post(
        full_url,
        headers=headers,
        data=json.dumps(body),
        verify=False,  # 自签证书需要关闭校验，正式环境建议换成 CA 证书校验
        timeout=10,
    )
    return resp.json()

def get_preview_url(config: ArtemisConfig, camera_index_code: str,
                     stream_type=0, protocol="rtsp", transmode=1):
    path = "/artemis/api/video/v1/cameras/previewURLs"
    body = {
        "cameraIndexCode": camera_index_code,
        "streamType": stream_type,   # 0=主码流 1=子码流
        "protocol": protocol,        # 建议rtsp，OpenCV兼容性更好
        "transmode": transmode,      # 0=UDP 1=TCP
    }
    result = artemis_post(config, path, body)
    print("接口返回:", result)

    if result.get("code") == "0":
        return result["data"]["url"]
    else:
        raise RuntimeError(f"取流失败: code={result.get('code')}, msg={result.get('msg')}")


if __name__ == "__main__":
    config = ArtemisConfig(
        host="10.29.3.19:443",
        app_key="28518587",
        app_secret="jCPbEFQ7OeniRD128alO",
        https=True,
    )

    camera_index_code = "44158106581314001579"
    url = get_preview_url(config, camera_index_code)
    print("取流地址:", url)