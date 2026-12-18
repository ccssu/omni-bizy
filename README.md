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
python -m omni_bizy.selfcheck   # SigV4 固定向量 + 参数映射断言
```

`config.json`（可省略，内置同值默认）：`expose_categories` 暴露类目、并发上限、轮询间隔/超时、模型别名 `aliases`、失败回退白名单。详见 [DESIGN.md](DESIGN.md)；上游契约见各模型页 `…/llms.txt`。
