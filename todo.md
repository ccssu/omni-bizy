/Users/fengwen/Desktop/gen_img/repos/bizyair-openai-gateway



解析 https://api.bizyair.ai/v1/modelzoo/schemas 

API = "https://api.bizyair.ai"

- GET  /v1/models             → BizyAir 自部署目录（/v1/modelzoo/schemas），仅暴露网关支持的
                                text-to-image / image-to-image 尾段
- POST /v1/images/generations → BizyAir Model-API t2i：create task → 同步轮询 → OpenAI 格式
- POST /v1/images/edits       → 参考图官方三步上传（token → OSS AWS4 → meta commit）→ i2i → 同步轮询


bizyair2openai 生图, 生视频, 文本,音频
bizyair2google 生图, 生视频, 文本,音频 
转换器本地上传 oss 然后快速使用 为了兼容社区开源 不要curl 纯python aiohttp python 实现

测试: 使用 开源软件 /Users/fengwen/Desktop/gen_img/repos/basketikun-infinite-canvas 不要改任何开源软件代码code, 使用这个

bizyair.ai 测试key: <BIZYAIR_TEST_KEY> 

参考设计重新实现 /Users/fengwen/Desktop/gen_img/repos/bizyair-openai-gateway/DESIGN.md