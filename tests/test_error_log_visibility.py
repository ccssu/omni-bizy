"""Offline check for issue #20: GatewayError reasons must appear in server logs.

Usage: python3 tests/test_error_log_visibility.py   (requires httpx; SKIP if absent)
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

from loguru import logger

from omni_bizy import core, app as appmod
from omni_bizy.config import Config

SCHEMAS = """
x-endpoints:
  - endpoint: test/clone-tts/text-to-speech
    category: Text to Speech
    model_name: clone-tts
components:
  schemas:
    test__clone-tts__text-to-speech:
      properties:
        input: {type: string}
        ref_audios: {type: array, x-field-type: audios, maxItems: 1}
        ref_text: {type: string}
        voice: {type: string}
      required: [input, ref_audios, ref_text]
"""

LOGS: list[str] = []
logger.add(lambda m: LOGS.append(str(m)), level="INFO")


async def fake_fetch(self, key):
    return SCHEMAS


async def fake_get_task(self, key, rid):
    return {"request_id": rid, "status": "Success", "outputs": {}}


async def fake_wait_task(self, key, rid, deadline, kind="default"):
    return await fake_get_task(self, key, rid)


core.Registry._fetch = fake_fetch
core.ModelZooClient.get_task = fake_get_task
core.ModelZooClient.wait_task = fake_wait_task

application = appmod.create_app(Config())
HEADERS = {"Authorization": "Bearer test-key-123456"}
fails = []


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


with TestClient(application) as c:
    LOGS.clear()
    r = c.post("/v1/audio/speech", headers=HEADERS, json={
        "model": "test/clone-tts/text-to-speech", "input": "hello", "voice": "alloy"})
    check("speech still 400 to client", r.status_code == 400
          and "ref_audios" in r.json()["error"]["message"])
    check("speech reason visible in log (WARNING)",
          any("ref_audios" in line and "WARNING" in line for line in LOGS))

    LOGS.clear()
    r = c.post("/v1/chat/completions", headers=HEADERS, json={
        "model": "test/clone-tts/text-to-speech", "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "mp3"},
        "messages": [{"role": "user", "content": "hello"}]})
    check("chat-audio still 400 to client", r.status_code == 400)
    check("chat-audio reason visible in log (WARNING)",
          any("ref_audios" in line and "WARNING" in line for line in LOGS))

    LOGS.clear()
    r = c.post("/v1/audio/speech", headers=HEADERS, json={"model": "none-such"})
    check("model-not-found logged with err_type",
          any("not_found_error" in line and "WARNING" in line for line in LOGS))

print()
print("FAILURES:", fails if fails else "NONE")
sys.exit(1 if fails else 0)
