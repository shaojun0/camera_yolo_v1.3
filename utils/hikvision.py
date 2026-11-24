import hashlib
import hmac
import base64
import time
import uuid
import json
import requests

requests.packages.urllib3.disable_warnings()


class ArtemisConfig:
    def __init__(self, host, app_key, app_secret, https=True):
        self.host = host
        self.app_key = app_key
        self.app_secret = app_secret
        self.scheme = "https" if https else "http"


def _sign(app_secret: str, method: str, headers: dict, path: str,
          accept: str = "application/json", content_type: str = "application/json") -> str:
    """
    海康 Artemis 签名算法：
    StringToSign = METHOD\nAccept\nContent-Type\n
                   x-ca-key:xxx\nx-ca-nonce:xxx\nx-ca-timestamp:xxx\n
                   path
    """
    lines = [method, accept, content_type]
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
    timestamp = str(int(time.time() * 1000))
    nonce = str(uuid.uuid4())

    custom_headers = {
        "x-ca-key": config.app_key,
        "x-ca-timestamp": timestamp,
        "x-ca-nonce": nonce,
    }

    signature = _sign(config.app_secret, method, custom_headers, path)

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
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
        verify=False,
        timeout=10,
    )

    return resp.json()


def get_preview_url(config: ArtemisConfig, camera_index_code: str):

    path = "/artemis/api/video/v1/cameras/previewURLs"

    body = {
        "cameraIndexCode": camera_index_code,
        "streamType": 0,
        "protocol": "rtsp",
        "transmode": 1,
    }

    result = artemis_post(config, path, body)

    if result.get("code") != "0":
        raise RuntimeError(
            f"取流失败: code={result.get('code')} msg={result.get('msg')}"
        )

    return result["data"]["url"]