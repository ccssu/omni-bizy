# BizyAir 多模态网关 — 纯 aiohttp 设计方案

> 对标 `bizyair2openai.py`（`http.server` + `curl` 子进程）的重写方案：**去掉 curl / http.server，改为 `aiohttp` 异步服务端 + 异步客户端**。

## 1. 目标

把 BizyAir ModelZoo（357 个端点）暴露成两套**社区兼容**的协议，覆盖四种模态：

| 模态 | bizyair2openai | bizyair2google |
| --- | --- | --- |
| 文本 | `/v1/chat/completions` | `models/{m}:generateContent` / `:streamGenerateContent` |
| 图片 | `/v1/images/generations`、`/v1/images/edits` | `generateContent`（内联 base64 / file 输入） |
| 视频 | `/v1/videos/generations`（社区约定） | `upload/v1beta/files` + `generateContent` |
| 音频 | `/v1/audio/speech`(TTS)、`/v1/audio/transcriptions`(ASR) | `text:synthesize`（TTS）、STT |

原则：**协议层只做翻译，不做业务**；上游只有一组通用的异步 ModelZoo 客户端；所有出站用 `aiohttp`，不 fork `curl`。

## 2. 总体架构

```
 [OpenAI SDK / 社区前端]   [google-genai / curl]   [LobeChat/new-api/one-api]
        │                        │                        │
        ▼                        ▼                        ▼
 ┌────────────────────────────────────────────────────────────────┐
 │                     aiohttp.web 网关 (单进程)                    │
 │  routes → auth(Bearer 透传) → 协议处理器(openai|google)         │
 │          → ModelRouter(按路由表选 endpoint + 参数映射)          │
 └──────────────┬─────────────────────────────────────────────────┘
                ▼
 ┌────────────────────────────────────────────────────────────────┐
 │  ModelZooClient(aiohttp.ClientSession 复用连接)                  │
 │   create_task → task_job 异步轮询 → 取 outputs                    │
 └──────┬──────────────────────────────┬──────────────────────────┘
        ▼                               ▼
   api.bizyair.ai/v1/modelzoo           meta.bizyair.ai
        │                               │
        ▼                               ▼
   create/openapi/{slug}  GET 任务      上传: token → OSS SigV4 PUT → commit
```

## 3. 目录结构

```
bizyair-openai-gateway/
├─ bizyair2openai.py        # 旧版（curl），保留作对照
├─ DESIGN.md                # 本文档
├─ pyproject.toml           # 依赖: aiohttp
├─ config.json               # 路由/并发/超时/缓存
├─ omni_bizy/
│  ├─ app.py                # aiohttp.web 应用工厂 + 路由注册 + 生命周期
│  ├─ config.py             # 配置加载并校验
│  ├─ auth.py               # Bearer 透传
│  ├─ errors.py             # 统一异常 → OpenAI/Google 错误形状
│  ├─ tasks.py              # 任务注册表 + asyncio 轮询任务 + 信号量
│  ├─ modelzoo.py           # 上游异步客户端（create/poll/outputs）
│  ├─ upload.py             # 纯 aiohttp SigV4 OSS 上传 + meta commit
│  ├─ schemas.py            # 注册表拉取 + 目录过滤
│  ├─ router.py             # 请求(model/参数) → endpoint + 字段映射
│  └─ protocol/
│     ├─ openai/{models,images,chat,videos,audio}.py
│     └─ google/{generate,image,video,audio}.py
└─ tools/{oss_upload.py, query_task.py}   # 本地上传 OSS 转换器 & 查任务
```

## 4. 上游契约（async，已据现有脚本核对）

基址 `api.bizyair.ai`，`Authorization: Bearer <BizyAir_key>` 透传。

| 动作 | 请求 | 说明 |
| --- | --- | --- |
| 建任务 | `POST /v1/modelzoo/tasks/openapi/{slug}`，JSON=**扁平参数**（`prompt`/`image_size`/`batch_size`/`seed`/`image_urls`…） | 返回 `data.request_id` |
| 查任务 | `GET /v1/modelzoo/tasks/openapi/{rid}` | `status`: `Queuing/Preparing/Running/Pending/Saving`→`Success/Failed/Canceled` |
| 产出 | `GET /v1/modelzoo/tasks/openapi/{rid}/outputs`（兜底） | `data.outputs[].object_url` |
| 注册表 | `GET /v1/modelzoo/schemas` | OpenAPI3.1 YAML，`x-endpoints` 目录 + `components.schemas` 逐字段 JSON Schema |
| 上传 token | `GET /v1/upload/token?file_name=&file_type=inputs_temp` | 返回 STS 临时凭证 + OSS 地址 |
| 直传 | `PUT https://{bucket}.{endpoint}/{object_key}` with **AWS SigV4** | `x-amz-*` 头 + `Authorization`，`x-amz-content-sha256`=body sha256 |
| 元提交 | `POST meta.bizyair.ai/v1/input_resource/commit` `{name,object_key}` | 返回 `data.url`（即 `access_url`） |

## 5. 统一异步 ModelZoo 客户端（`modelzoo.py`）

```python
class ModelZooClient:
    def __init__(self, cfg, session: aiohttp.ClientSession): ...
    async def create_task(self, slug, params) -> str: ...
    async def poll(self, rid) -> TaskState: ...   # 单次
    async def wait(self, rid, on_update=None) -> list[str]: ...
```

要点：
- 用**一个** `ClientSession`（`TCPConnector(limit, limit_per_host, ttl_dns_cache)`）复用连接。
- 轮询不阻塞事件循环：`await asyncio.sleep(backoff)`，间隔按 `status ∈ {Queuing,Preparing}: 3s / Running: 2s / Pending,Saving: 1s`。
- 统一结果信封 `{code, message, status, data}`；`code 20000/20002` 视为成功，其余按错误码抛业务异常。

## 6. 纯 aiohttp SigV4 OSS 上传（`upload.py`）—— 替代 curl

去掉 curl 的关键：手写 SigV4 签名（标准库 `hmac`/`hashlib`），用 `session.put` 发二进制。同一签名器可复用于 OSS（S3 兼容）与 google-upload。

```python
def sign_aws4(secret, region, service, amz_date, signed_headers, canonical_headers, canonical_uri, payload_sha): ...

async def upload_local(session, cred: UploadCredential, blob, filename) -> str:
    # 1. token → 2. PUT (x-amz-content-sha256=sha256(blob), x-amz-date, x-amz-security-token,
    #    Authorization=sign_aws4(...)) → 3. meta commit → return access_url
```

对大文件用文件句柄分块流式读，避免整包进内存。

## 7. 模型路由（`router.py` / `schemas.py`）

- 注册表启动时或按 TTL 拉取缓存；按尾段白名单暴露：`text-to-image / image-to-image(+layer-decomposition) / text-to-video / image-to-video / text-to-speech / audio-to-text / chat(llm)` 等。
- 每个公开模型的 **endpoint↔协议**映射表（`config`）；**schema 驱动参数映射**：`required`/`x-field-type`/`x-field-options.values` 决定如何把 OpenAI/Google 请求字段翻译成上游平铺参数（`size`→`image_size`，`n`→`batch_size`，`seed`，`voice`，`speed`…），未知必填字段给默认值或报 400。

## 8. 任务生命周期与并发（`tasks.py`）

- 协议处理器**异步发起**：`rid = await client.create_task(...)`，随后 `asyncio.create_task(client.wait(rid, on_update=SSE))`。
- 全局 `asyncio.Semaphore`（默认 8）+ 每用户 `Semaphore`，超过并行上限返回 429（业务码 `30040`）。
- 内存任务表：`{rid: {status, started, handler, url, cancellable}}`，支持 `cancel`/`interrupt`。
- 终态清理：存活窗口 + 后台 GC。

## 9. 错误与重试（`errors.py`）

| 上游 code | 含义 | OpenAI 形状 | 是否重试 |
| --- | --- | --- | --- |
| 30008 / 20052 | 未登录/无效 key | 401 `invalid_request_error` | 否 |
| 20049 | 余额不足 | 402 `insufficient_quota` | 否 |
| 30039/30040/59006 | 排队/并行超限 | 429 `rate_limit_error` | 是(指数退避) |
| 50600/50601 | 限流 | 429 | 是 |
| 50503/50517 | Redis/上游超时 | 502/503 | 是 |
| 20021/30094 | 内容/节点 | 403 | 否 |
| 30009 | 任务不存在 | 404 | 否 |

## 10. OpenAI 协议处理器

- **`GET /v1/models`**：`data[].id` = 过滤后的 `bizyair/...` 列表（目录缓存 600s，失败回退白名单）。
- **`POST /v1/images/generations`**：`{model,prompt,n,size,seed,response_format}` → t2i 任务 → 同步轮询 → `{created,data:[{url}|{b64_json}]}`；`b64_json` 用 `session.get` 下载并 base64（不 curl）。
- **`POST /v1/images/edits`**：`multipart/form-data`（用 `request.multipart()` 解析，替代 `email.BytesParser`）→ 参考图 `upload_local` 三步上传 → i2i 任务（`image_urls`）→ 轮询；输出固定 `b64_json`。
- **`POST /v1/chat/completions`**：`messages[]`→ 拼 `input/prompt`，映射 LLM 端点；`stream=true` 走 SSE。
- **视频**：`POST /v1/videos/generations`（one-api/new-api 生态）→ t2v/i2v/ref2v → 返回视频 URL/base64。
- **音频**：`/v1/audio/speech`（TTS）、`/v1/audio/transcriptions`（multipart ASR）。

## 11. Google(Gemini) 协议处理器（契约桩）

- **文本/多模态** `POST /v1beta/models/{model}:generateContent`：`contents[]+(parts.text|inline_data|file_data)` → 选 LLM/图文端点；`:streamGenerateContent?alt=sse`。响应 `{candidates:[{content:{parts:[{text|inline_data}]}}]}`。
- **图片**：文生图出 `inline_data.image`（base64）；图输入用本地上传→`file_data.file_uri`。
- **视频**：`POST /upload/v1beta/files`（分段上传，复用上传器）→ `file_uri` + `generateContent`。
- **音频**：Google TTS `POST /v1/text:synthesize`→`audioContent` base64；ASR 走 STT 语义。

## 12. 本地→OSS 转换器（`tools/oss_upload.py`）

一传多用：把本地文件上传一次拿到 `access_url`，按 `file sha256` 缓存到 `~/.bizyair_cache.json`，之后所有协议直接引用 URL，避免重复上传与重复算费。

```bash
python -m tools.oss_upload ref.png            # 上传并打印 URL(带缓存)
python -m tools.oss_upload --no-cache a.mp4   # 强制重传
```

纯 aiohttp 三步（复用 `upload.py`），无 curl。

## 13. 旧版 → aiohttp 改造清单

| 旧做法 | 新做法 |
| --- | --- |
| `subprocess.run(["curl",...])` | `session.request(...)` 一个连接池 |
| `ThreadingHTTPServer`+线程 | `aiohttp.web` + asyncio |
| `curl` SigV4 头拼装 | `upload.sign_aws4()` 纯函数 + `session.put` |
| `email.BytesParser` 解 multipart | `await request.multipart()` |
| `time.sleep` 阻塞线程轮询 | `asyncio.sleep` + 后台 `asyncio.Task` |
| 下载 b64 | `session.get(url)` + `base64` |

## 14. 依赖

```
python >= 3.11
aiohttp >= 3.10,<4
# 可选: PyYAML(读 schemas YAML / 配置)
```

无第三方云 SDK、无 curl。

## 15. 安全 / 生产

- 不 log 明文 key；`x-billable` 字段确认后再出站（避免误扣费）。
- 出站域白名单（`api/meta.bizyair.ai`、OSS、google-upload）防 SSRF。
- CORS、请求体上限、Content-Length 校验。
- https://www.bizyair.ai/modelzoo/minimax-h3-lora-channel/reference-to-video/llms.txt?lang=python 文件上传,和调用

> 注：现为 src 布局（src/omni_bizy/），tools 并入包内（omni_bizy/tools/）。
