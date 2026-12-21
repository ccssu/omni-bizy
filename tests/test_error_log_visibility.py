"""Offline check for issue #20: GatewayError reasons + stack traces in server logs.

Usage: python3 tests/test_error_log_visibility.py   (requires httpx; SKIP if absent)
"""
import os
import sys
import traceback as _tb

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

RECORDS: list[dict] = []
logger.add(lambda m: RECORDS.append(m.record), level="INFO")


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


def hit(substring):
    return [r for r in RECORDS if substring in str(r["message"])]


def stack_names(record):
    exc = record.get("exception")
    if not exc:
        return []
    tb = exc[1].__traceback__ or exc[2]
    return {frame.name for frame in _tb.extract_tb(tb)}


with TestClient(application) as c:
    RECORDS.clear()
    r = c.post("/v1/audio/speech", headers=HEADERS, json={
        "model": "test/clone-tts/text-to-speech", "input": "hello", "voice": "alloy"})
    check("speech still 400 to client", r.status_code == 400
          and "ref_audios" in r.json()["error"]["message"])
    check("speech reason logged as WARNING", any(
        r_["level"].name == "WARNING" and "ref_audios" in str(r_["message"]) for r_ in RECORDS))
    rec = hit("ref_audios")[0] if hit("ref_audios") else {}
    check("speech log carries exception stack", bool(rec.get("exception")))
    check("stack points at raise site (build_params)",
          "build_params" in stack_names(rec) if rec else False)
    check("message includes voice-clone remedy hint",
          "voice-clone" in str(rec.get("message", "")))

    RECORDS.clear()
    r = c.post("/v1/chat/completions", headers=HEADERS, json={
        "model": "test/clone-tts/text-to-speech", "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "mp3"},
        "messages": [{"role": "user", "content": "hello"}]})
    check("chat-audio still 400 to client", r.status_code == 400)
    check("chat-audio reason + stack in WARNING log", any(
        r_["level"].name == "WARNING" and "ref_audios" in str(r_["message"])
        and r_.get("exception") for r_ in RECORDS))

    RECORDS.clear()
    r = c.post("/v1/audio/speech", headers=HEADERS, json={"model": "none-such"})
    check("model-not-found logged with err_type + stack", any(
        "not_found_error" in str(r_["message"]) and r_.get("exception")
        for r_ in RECORDS if r_["level"].name == "WARNING"))

print()
print("FAILURES:", fails if fails else "NONE")
sys.exit(1 if fails else 0)
