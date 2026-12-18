# omni-bizy

**Every BizyAir model, speaking OpenAI and Gemini.**

单进程纯 aiohttp 网关：把 [BizyAir ModelZoo](https://www.bizyair.ai) 的全部自部署模型翻译成两套社区协议，四种模态一览：

| 模态 | OpenAI 协议 | Google (Gemini) 协议 |
| --- | --- | --- |
| 文本 | `GET /v1/models`、`POST /v1/chat/completions`（SSE）、`POST /v1/responses`（SSE） | `:generateContent`、`:streamGenerateContent?alt=sse` |
| 图片 | `/v1/images/generations`、`/v1/images/edits`（multipart→OSS 官方三步上传） | `generateContent`（inlineData / fileData）、`/upload/v1beta/files` |
| 视频 | `/v1/videos` + `/{id}` + `/{id}/content`（Sora 生命周期契约） | `:predictLongRunning` + `GET /v1beta/{id}` |
| 音频 | `/v1/audio/speech` (TTS)、`/v1/audio/transcriptions` (ASR) | `text:synthesize`、`speech:recognize` |

- 鉴权：请求方 `Authorization: Bearer <BizyAir key>`（或 `x-api-key` / `x-goog-api-key`）**原样透传**给上游，网关不保存密钥。
- 参数映射全部由 `/v1/modelzoo/schemas` 的 JSON-Schema 驱动——上游新增端点无需改网关代码。
- multipart 参考图走官方三步上传（`/v1/upload/token` → OSS AWS SigV4 PUT → `meta.bizyair.ai/v1/input_resource/commit`），纯 Python，零 curl、零云 SDK。

## 安装与运行

```bash
python -m omni_bizy --port 18443          # 源码运行（Python ≥ 3.11）
pip install . && omni-bizy --port 18443   # 安装后
```

画布类前端（如 infinite-canvas）新建渠道时填 `http://127.0.0.1:18443` + BizyAir Key；`GET /v1/models` 列出全部模型 id。

## 工具

```bash
export BIZYAIR_API_KEY=sk-...
python -m omni_bizy.tools.oss_upload a.png   # 本地文件上传一次，按 sha256 缓存复用
python -m omni_bizy.tools.query_task <rid>    # 查询上游任务状态（--json 全量）
```

## 自检与配置

```bash
```

可选配置：工作目录放 `config.json`（不入库，同名字段覆盖默认值，dict 字段合并），不放即用内置默认；字段见 `src/omni_bizy/config.py`。上游契约见各模型页 `…/llms.txt`。

## 在 infinite-canvas 中使用 Gemini（Google）协议

画布添加模型后默认调用方式为 OpenAI 协议脚本（`openai-image` / `openai-video` / `openai-text` / `openai-chat-audio`），
只有名称含 gemini / nano-banana 的图片模型默认用 `gemini-image`；渠道的「列表格式」只是拉取模型列表的接口，不改变调用协议。

要走网关的 Google/Gemini 协议（`/v1beta/*`），在「渠道 → 模型 → 选择调用方式」里手动选择对应脚本：

| 画布脚本 | 网关端点 |
| --- | --- |
| Gemini 协议生图 (`gemini-image`) | `POST /v1beta/models/{model}:generateContent`（`responseModalities:["TEXT","IMAGE"]` → `inlineData` base64） |
| Gemini 协议文本 (`gemini-text`) | `POST /v1beta/models/{model}:streamGenerateContent?alt=sse` |
| Gemini 协议视频 (`gemini-video`) | `POST /v1beta/models/{model}:predictLongRunning` + `GET /v1beta/{id}` |

`GET /v1beta/models`（`x-goog-api-key`）返回与 `GET /v1/models` 相同的 265 个模型。
