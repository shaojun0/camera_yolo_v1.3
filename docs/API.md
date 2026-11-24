# 视频分析服务 接口文档

> 版本：v1.3 ｜ 更新日期：2026-09-01
>
> 服务基于 FastAPI，启动后自带交互式文档：
> - Swagger UI: `http://{host}:8000/docs`
> - ReDoc: `http://{host}:8000/redoc`

## 目录

- [通用说明](#通用说明)
- [0. 页面入口](#0-页面入口)
- [1. 流管理](#1-流管理)
  - [1.1 启动视频流](#11-启动视频流-post-streams)
  - [1.2 停止视频流](#12-停止视频流-delete-streamscamera_id)
  - [1.3 查看所有活跃流](#13-查看所有活跃流-get-streams)
  - [1.4 热切换模型](#14-热切换模型-put-streamscamera_idmodel)
  - [1.5 热切换策略](#15-热切换策略-put-streamscamera_idstrategy)
  - [1.6 热切换关注类别](#16-热切换关注类别-put-streamscamera_idclasses)
  - [1.7 暂停/恢复视频流](#17-暂停恢复视频流)
- [2. 资源查询](#2-资源查询)
- [3. WebSocket 实时画面](#3-websocket-实时画面)
- [4. MQ 告警消息格式](#4-mq-告警消息格式)
- [附录：错误码与枚举值](#附录错误码与枚举值)

---

## 通用说明

- **Base URL**: `http://{host}:8000`
- **请求/响应格式**: `application/json`，UTF-8
- **CORS**: 已开放全部来源（`allow_origins=["*"]`）

### camera_id 说明

`camera_id` 是流的唯一标识：

- 请求时**不传** `camera_id` 且 `url` 为普通地址（RTSP/本地视频路径）→ 服务端自动生成 8 位 UUID 短码
- 请求时**传了** `camera_id`（海康 `cameraIndexCode`）→ 走海康 Artemis 取流，此时忽略 `url`

### 可用 model 枚举（以配置文件为准）

| model | 说明 | 事件 |
|---|---|---|
| `v8s_belt` | 安全带检测 | DFB0001 不系安全带 |
| `helmet` | 安全帽检测 | DFB0002 不戴安全帽 |
| `pipe_burst` | 水管喷水（分割） | DFB0003 水管喷水 |
| `oxygen_tank` | 氧气瓶检测 | DFB0004 氧气瓶倒伏 |

### 可用 strategy 枚举（以配置文件为准）

| strategy | 触发条件 | 默认置信度 |
|---|---|---|
| `no_belt` | 检出 `no_belt` | 0.7 |
| `no_helmet` | 检出 `head` | 0.85 |
| `pipe_burst` | 检出 `pipe_burst` | 0.7 |
| `oxygen_tank_fallen` | 检出 `oxygen_tank` 且 bbox 宽/高 > 2（横躺） | 0.85 |

---

## 0. 页面入口

### `GET /` — 前端页面

返回 `front/index.html`，浏览器直接访问 `http://{host}:8000/` 即是可视化调试界面（多路流预览/启停/切换模型策略）。

配套静态资源挂载在 `/front`（JS/CSS），一般无需直接访问。

---

## 1. 流管理

### 1.1 启动视频流 `POST /streams`

#### 请求体

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `url` | `string \| int` | 二选一* | | RTSP/rtmp/本地视频文件路径 |
| `camera_id` | `string` | 二选一* | | 海康 cameraIndexCode；传了则忽略 `url` |
| `model` | `string` | ✅ | | 模型名，见枚举 |
| `strategy` | `string` | ✅ | | 触发策略名，见枚举 |
| `allowed_classes` | `string[] \| null` | | `null` | 只关注这些类别；`null`=全部 |
| `pre_frames` | `int` | | `30` | 事件前缓冲帧数 |
| `post_frames` | `int` | | `30` | 事件后采集帧数 |
| `cooldown` | `float` | | `30.0` | 触发冷却时间（秒） |
| `fps_limit` | `int` | | `10` | 取流/推理帧率上限 |

> *`url` 与 `camera_id` 至少提供一个；`url` 仅校验类型，不校验连通性。

#### 响应

```json
{ "camera_id": "18db0101" }
```

#### 错误

| 状态码 | 场景 |
|---|---|
| 400 | model/strategy 不存在，或启动失败（流打不开等） |

#### 示例

```bash
# 海康摄像头
curl -X POST http://localhost:8000/streams \
  -H "Content-Type: application/json" \
  -d '{
    "camera_id": "18db0101xxxxx",
    "model": "helmet",
    "strategy": "no_helmet"
  }'

# 本地视频
curl -X POST http://localhost:8000/streams \
  -H "Content-Type: application/json" \
  -d '{
    "url": "media/video/test.mp4",
    "model": "pipe_burst",
    "strategy": "pipe_burst",
    "cooldown": 60,
    "fps_limit": 5
  }'
```

---

### 1.2 停止视频流 `DELETE /streams/{camera_id}`

#### 响应

```json
{ "detail": "18db0101 已停止" }
```

#### 错误

| 状态码 | 场景 |
|---|---|
| 404 | camera_id 不存在 |

---

### 1.3 查看所有活跃流 `GET /streams`

#### 响应

```json
[
  {
    "camera_id": "18db0101",
    "url": null,
    "model": "helmet",
    "strategy": "no_helmet",
    "allowed_classes": null,
    "running": true,
    "dropped_frames": 3
  }
]
```

| 字段 | 说明 |
|---|---|
| `running` | 取流线程是否存活 |
| `dropped_frames` | 推理积压导致的丢帧计数（持续增长说明算力不足或 fps_limit 过高） |

---

### 1.4 热切换模型 `PUT /streams/{camera_id}/model`

切换后流不中断；若目标模型的推理 worker 未启动会先自动创建（首次有加载延迟）。

#### 请求体

```json
{ "model": "pipe_burst" }
```

#### 响应

```json
{ "detail": "18db0101 模型已切换为 pipe_burst" }
```

#### 错误

| 状态码 | 场景 |
|---|---|
| 400 | 模型名不存在 / 切换失败 |

---

### 1.5 热切换策略 `PUT /streams/{camera_id}/strategy`

#### 请求体

```json
{ "strategy": "oxygen_tank_fallen" }
```

#### 响应

```json
{ "detail": "18db0101 策略已切换为 oxygen_tank_fallen" }
```

#### 错误

| 状态码 | 场景 |
|---|---|
| 400 | 策略名不存在 |

---

### 1.6 热切换关注类别 `PUT /streams/{camera_id}/classes`

#### 请求体

```json
{ "allowed_classes": ["helmet", "head"] }
```

传 `null` 表示恢复关注全部类别。

#### 响应

```json
{ "detail": "18db0101 classes 已更新为 ['helmet', 'head']" }
```

#### 错误

| 状态码 | 场景 |
|---|---|
| 404 | camera_id 不存在 |

---

### 1.7 暂停/恢复视频流

#### `PUT /streams/{camera_id}/pause`

```json
{ "detail": "18db0101 已暂停" }
```

#### `PUT /streams/{camera_id}/resume`

```json
{ "detail": "18db0101 已恢复" }
```

暂停时取流线程挂起、不消费不推理；恢复后继续。两个接口出错均为 404（camera_id 不存在）。

---

## 2. 资源查询

### 2.1 `GET /models` — 可用模型

```json
{ "models": ["v8s_belt", "oxygen_tank", "helmet", "pipe_burst"] }
```

### 2.2 `GET /strategies` — 可用策略

```json
{ "strategies": ["no_belt", "no_helmet", "pipe_burst", "oxygen_tank_fallen"] }
```

### 2.3 `GET /videos` — 本地视频列表

扫描 `media/video/` 下的 `.mp4 / .avi / .mkv`，可直接作为 `POST /streams` 的 `url`（推荐带 `media/video/` 前缀写法需与服务端实现一致）。

```json
{ "videos": ["gate_test.mp4", "workshop.mp4"] }
```

---

## 3. WebSocket 实时画面

### `WS /streams/{camera_id}/ws`

服务端以约 30fps 向客户端推送**画了检测框的 JPEG** (base64) + 检测结果。

#### 服务端消息格式

```json
{
  "frame": "<base64 编码的 JPEG>",
  "detections": [
    {
      "class_name": "pipe_burst",
      "confidence": 0.91,
      "bbox": [213, 378, 551, 743]
    }
  ]
}
```

| 字段 | 说明 |
|---|---|
| `frame` | BGR→JPEG(q=75) 后的 base64，客户端 `<img src="data:image/jpeg;base64,...">` 直接显示 |
| `bbox` | `[x1, y1, x2, y2]` 像素坐标（原图分辨率） |

#### 关闭码

| code | 含义 |
|---|---|
| `4004` | camera_id 对应的流不存在或未在运行 |

#### 前端示例

```javascript
const ws = new WebSocket("ws://localhost:8000/streams/18db0101/ws");
ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  imgEl.src = "data:image/jpeg;base64," + msg.frame;   // 画面
  renderBoxes(msg.detections);                          // 检测框列表
};
```

---

## 4. MQ 告警消息格式

服务触发告警后向 RabbitMQ 推送（连接等参数见 `config` 的 `rabbitmq` 段）。该格式即 Java 端收到的消息体，与 `ClipPublisher._build_payload` 完全一致：

```json
{
  "camera_id": "18db0101",
  "triggered_at": 1787816907.56,
  "eventCode": "DFB0003",
  "eventName": "设施内部AI算法(水管喷水)",
  "algorithm_name": "水管喷水识别算法",
  "event_detections": [
    { "class_name": "pipe_burst", "confidence": 0.91, "bbox": [213, 378, 551, 743] }
  ],
  "trigger_frame_b64": "<base64 编码的 JPEG，质量 q=80>"
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `camera_id` | string | 触发事件的摄像头 ID |
| `triggered_at` | float | 触发帧时间戳（Unix 秒，浮点） |
| `eventCode` | string | 事件码 DFB0001~DFB0004，见附录 |
| `eventName` | string | 事件名 |
| `algorithm_name` | string | 算法名 |
| `event_detections` | array | 触发该事件的检测结果（可能多条） |
| `trigger_frame_b64` | string | 触发帧原图 base64 |

字典表说明：`class_name` 和 `bbox` 里是模型原始输出；若配置了 `label_names` 映射，**此处的 class_name 已转换为中文标签**（如 `no_belt → 未佩戴安全带`）。

注意：MQ 推送使用 broker confirm + mandatory，消息不可路由时会落盘到 `logs/failed_messages/failed_YYYY-MM-DD.jsonl`。

---

## 附录：错误码与枚举值

### HTTP 状态码汇总

| 状态码 | 含义 |
|---|---|
| 200 | 成功 |
| 400 | 参数错误 / 枚举不存在 / 流启动失败 |
| 404 | camera_id 不存在 |
| WebSocket 4004 | 流不存在 |

### 事件码

| eventCode | 事件 | 触发策略 |
|---|---|---|
| DFB0001 | 不系安全带 | `no_belt` |
| DFB0002 | 不戴安全帽 | `no_helmet` |
| DFB0003 | 水管喷水 | `pipe_burst` |
| DFB0004 | 氧气瓶倒伏 | `oxygen_tank_fallen` |
