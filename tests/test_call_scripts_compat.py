"""Offline TestClient smoke test: every infinite-canvas call-script request shape
(OpenAI + Google protocols) against monkeypatched upstream — no network needed.

Usage: python3 tests/test_call_scripts_compat.py   (requires httpx; SKIP if absent)
"""
import os
import sys

try:
    import fastapi  # noqa: F401
    from fastapi.testclient import TestClient  # noqa: F401
except ImportError:
    print("SKIP: fastapi/httpx TestClient unavailable")
    raise SystemExit(0)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from omni_bizy import core, app as appmod
from omni_bizy.config import Config

SCHEMAS = """
x-endpoints:
  - endpoint: test/img-model/image-to-image
    category: Image to Image
    model_name: img-model
  - endpoint: test/flf-model/flf-to-video
    category: FLF to Video
    model_name: flf-model
  - endpoint: test/chat-model/llm
    category: Large Language Models
    model_name: chat-model
components:
  schemas:
    test__img-model__image-to-image:
      properties:
        prompt: {type: string}
        image_urls: {type: array, x-field-type: images}
        aspect_ratio: {type: string, enum: ["1:1", "16:9", "auto", ""]}
        resolution: {type: string, enum: ["1k", "2k", ""]}
        quality: {type: string}
      required: [prompt]
    test__flf-model__flf-to-video:
      properties:
        prompt: {type: string}
        first_frame_url: {type: array, x-field-type: images, maxItems: 1}
        last_frame_url: {type: array, x-field-type: images, maxItems: 1}
        duration: {type: integer, x-field-options: {min: 4, max: 10}}
        aspect_ratio: {type: string}
        resolution: {type: string, enum: ["720p", "1080p", ""]}
      required: [prompt]
    test__chat-model__llm:
      properties:
        prompt: {type: string}
        images: {type: array, x-field-type: images}
        system_prompt: {type: string}
      required: [prompt]
"""

CAPTURED = {}

async def fake_fetch(self, key):
    return SCHEMAS

async def fake_upload_bytes(session, api_base, meta_base, key, blob, filename):
    return f"https://fake-oss/{filename}"

async def fake_create_task(self, key, endpoint, params):
    CAPTURED.setdefault("tasks", []).append({"endpoint": endpoint, "params": params})
    return "rid-123"

async def fake_get_task(self, key, rid):
    return {"request_id": rid, "status": "Success",
            "outputs": {"images": ["https://fake-out/img.png"],
                        "videos": ["https://fake-out/v.mp4"],
                        "texts": ["hello answer"]}}

async def fake_wait_task(self, key, rid, deadline, kind="default"):
    return await fake_get_task(self, key, rid)

async def fake_fetch_outputs(self, key, rid):
    return []

async def fake_download(self, url, timeout=180.0):
    return b"\x89PNG-fake-bytes"

core.Registry._fetch = fake_fetch
core.upload_bytes = fake_upload_bytes
core.ModelZooClient.create_task = fake_create_task
core.ModelZooClient.get_task = fake_get_task
core.ModelZooClient.wait_task = fake_wait_task
core.ModelZooClient.fetch_outputs = fake_fetch_outputs
core.Pipeline.download = fake_download
import omni_bizy.openai_api as _oapi
_oapi.upload_bytes = fake_upload_bytes


HEADERS = {"Authorization": "Bearer test-key-123456"}
application = appmod.create_app(Config())

fails = []
def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        fails.append(name)

with TestClient(application) as c:
    # S22/S23 list models
    r = c.get("/v1/models", headers=HEADERS)
    ids = [m["id"] for m in r.json()["data"]]
    check("models lists all 3 test models", all(x in ids for x in
          ("test/img-model/image-to-image", "test/flf-model/flf-to-video", "test/chat-model/llm")))

    # S21 grok-image generations: JSON body, image ref dict, data: URL -> upload
    CAPTURED.clear()
    r = c.post("/v1/images/generations", headers=HEADERS, json={
        "model": "test/img-model/image-to-image", "prompt": "p",
        "n": 1, "response_format": "url", "aspect_ratio": "16:9", "resolution": "1k",
        "quality": "medium",
        "image": {"type": "image_url", "url": "data:image/png;base64,QUJD"}})
    ok = r.status_code == 200 and r.json()["data"][0]["url"] == "https://fake-out/img.png"
    p = CAPTURED["tasks"][0]["params"] if ok else {}
    check("S21 generations json+dataurl", ok and p.get("image_urls") == ["https://fake-oss/ref.png"]
          and p.get("resolution") == "1k")

    # S13 agnes generations: extra_body.image + size token
    CAPTURED.clear()
    r = c.post("/v1/images/generations", headers=HEADERS, json={
        "model": "test/img-model/image-to-image", "prompt": "p", "size": "1024x1024",
        "extra_body": {"image": ["https://real.example/a.png"], "response_format": "b64_json"},
        "return_base64": True})
    p = CAPTURED["tasks"][0]["params"]
    check("S13 extra_body.image + size->aspect", p.get("image_urls") == ["https://real.example/a.png"]
          and p.get("aspect_ratio") == "1:1" and "size" not in p)

    # S0 edits: multipart with TWO files under image[] (multi-image bug fix)
    CAPTURED.clear()
    r = c.post("/v1/images/edits", headers=HEADERS,
               data={"model": "test/img-model/image-to-image", "prompt": "p", "n": "1",
                     "output_format": "png", "response_format": "b64_json"},
               files=[("image[]", ("a.png", b"AAA", "image/png")),
                      ("image[]", ("b.png", b"BBB", "image/png"))])
    p = CAPTURED["tasks"][0]["params"]
    check("S0 edits multipart image[]x2", r.status_code == 200
          and p.get("image_urls") == ["https://fake-oss/a.png", "https://fake-oss/b.png"])

    # S21 edits JSON
    CAPTURED.clear()
    r = c.post("/v1/images/edits", headers=HEADERS, json={
        "model": "test/img-model/image-to-image", "prompt": "p",
        "images": [{"url": "https://real.example/x.png"}]})
    p = CAPTURED["tasks"][0]["params"]
    check("S21 edits json images[{url}]", r.status_code == 200
          and p.get("image_urls") == ["https://real.example/x.png"])

    # S5 chat-image: content parts, data: URL image + system message
    CAPTURED.clear()
    r = c.post("/v1/chat/completions", headers=HEADERS, json={
        "model": "test/chat-model/llm", "modalities": ["text", "image"], "stream": False,
        "messages": [
            {"role": "system", "content": "draw nicely"},
            {"role": "user", "content": [
                {"type": "text", "text": "make a cat"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,REVG"}}]}]})
    p = CAPTURED["tasks"][0]["params"]
    check("S5 chat data: url image", r.status_code == 200
          and p.get("images") == ["https://fake-oss/ref.png"]
          and "draw nicely" in p.get("prompt", ""))

    # S6 responses image_generation tool (non-stream) — image_generation_call contract
    CAPTURED.clear()
    r = c.post("/v1/responses", headers=HEADERS, json={
        "model": "test/img-model/image-to-image", "stream": False,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "a cat"},
                                               {"type": "input_image", "image_url": "https://r/1.png"}]}],
        "tools": [{"type": "image_generation", "output_format": "png", "size": "1024x1024"}],
        "tool_choice": {"type": "image_generation"}})
    body = r.json()
    ok = (r.status_code == 200 and body["status"] == "completed"
          and body["output"] and body["output"][0]["type"] == "image_generation_call"
          and body["output"][0]["status"] == "completed"
          and body["output"][0]["result"])
    p = CAPTURED["tasks"][0]["params"]
    check("S6 responses image_generation_call", ok and p.get("image_urls") == ["https://r/1.png"]
          and p.get("aspect_ratio") == "1:1" and p.get("resolution") == "1k")

    # S15 agnes videos: JSON body -> flf model, response video_id
    CAPTURED.clear()
    r = c.post("/v1/videos", headers=HEADERS, json={
        "model": "test/flf-model/flf-to-video", "prompt": "p", "mode": "keyframe",
        "seconds": "5", "size": "1080P", "aspect_ratio": "16:9",
        "first_frame": "https://r/f.png", "last_frame": "https://r/l.png"})
    p = CAPTURED["tasks"][0]["params"]
    d = r.json()
    check("S15 videos json flf", r.status_code == 200 and d.get("video_id") == "rid-123"
          and d.get("id") == "rid-123" and p.get("first_frame_url") == ["https://r/f.png"]
          and p.get("last_frame_url") == ["https://r/l.png"] and p.get("duration") == 5
          and p.get("resolution") == "1080p")

    # S2/S22/S23 videos query contract ({root}/{id} GET)
    r = c.get("/v1/videos/rid-123", headers=HEADERS)
    d = r.json()
    check("S2/S22/S23 videos get shape", r.status_code == 200 and d["status"] == "done"
          and d["video"]["url"] == "https://fake-out/v.mp4"
          and d["video"]["respect_moderation"] is True)

    # S11 gemini streamGenerateContent keeps systemInstruction
    CAPTURED.clear()
    r = c.post("/v1beta/models/test/chat-model/llm:streamGenerateContent?alt=sse",
               headers={"x-goog-api-key": "test-key-123456"},
               json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                     "systemInstruction": {"parts": [{"text": "be brief"}]}})
    p = CAPTURED["tasks"][0]["params"]
    check("S11 systemInstruction kept", r.status_code == 200
          and "be brief" in p.get("prompt", "") and "hi" in p.get("prompt", ""))

    # S4 openai-audio speech with voice clone fields (glm-tts regression)
    CAPTURED.clear()
    schemas_tts = SCHEMAS.replace("      required: [prompt]\n    test__chat-model__llm", """      required: [prompt]
    test__tts-clone__text-to-speech:
      properties:
        input: {type: string}
        ref_audios: {type: array, x-field-type: audios, maxItems: 1}
        ref_text: {type: string}
        voice: {type: string}
        speed: {type: number, x-field-options: {min: 0.5, max: 2}}
        response_format: {type: string}
      required: [input, ref_audios, ref_text]
    test/chat-model""").replace("""  - endpoint: test/chat-model/llm
    category: Large Language Models
    model_name: chat-model""", """  - endpoint: test/chat-model/llm
    category: Large Language Models
    model_name: chat-model
  - endpoint: test/tts-clone/text-to-speech
    category: Text to Speech
    model_name: tts-clone""")
    async def fetch_tts(self, key):
        return schemas_tts
    core.Registry._fetch = fetch_tts
    application.state.registry._catalog = None  # force refetch
    r = c.post("/v1/audio/speech", headers=HEADERS, json={
        "model": "test/tts-clone/text-to-speech", "input": "read this",
        "voice": "alloy", "response_format": "mp3", "speed": 1.5,
        "ref_audios": ["https://voice.example/ref.wav"], "ref_text": "the ref transcript"})
    p = CAPTURED["tasks"][0]["params"]
    check("S4 speech voice-clone fields", r.status_code == 200
          and p.get("ref_audios") == ["https://voice.example/ref.wav"]
          and p.get("ref_text") == "the ref transcript"
          and p.get("input") == "read this")

print()
print("FAILURES:", fails if fails else "NONE")
sys.exit(1 if fails else 0)
