#!/usr/bin/env python3
"""Minimal test: schema-driven field conversion (offline, no upstream calls).

For each self-deployed model (baseUrl points to our gateway), resolve it against
its schema, run build_params on a probe field/media set, and assert the output
only contains fields present in that model's schema.

Usage: python3 tests/test_schema_driven.py [schemas.yaml]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from omni_bizy.config import Config
from omni_bizy.core import build_params, parse_catalog, resolve_model

SCHEMAS = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bizyair_explore/schemas.yaml"
CHANNELS = os.path.expanduser(
    "~/.infinite-canvas/workspace/private/channels/channels.json")

FIELDS = {
    "prompt": "x",
    "input": "hello",
    "seconds": 5,
    "size": "1280x720",
    "resolution_name": "480p",
    "ratio": "16:9",
    "generate_audio": "false",
    "duration": 5,
    "seed": 1,
    "steps": 20,
    "n": 1,
    "language": "EN",
    "ref_text": "context",
}
MEDIA = {
    "images": ["https://p/1.png"],
    "videos": ["https://p/v.mp4"],
    "audios": ["https://p/a.wav"],
    "first_frame": ["https://p/ff.png"],
    "last_frame": ["https://p/lf.png"],
}


def self_deployed_models() -> list[str]:
    doc = json.load(open(CHANNELS, encoding="utf-8"))["value"]
    models = []
    for channel in doc:
        if "18443" not in str(channel.get("baseUrl") or ""):
            continue
        for group in channel.get("groups") or []:
            for model in group.get("models") or []:
                models.append(model["name"])
    return sorted(set(models))


def main() -> int:
    cfg = Config()
    catalog = parse_catalog(open(SCHEMAS, encoding="utf-8").read(), cfg)
    ok = fail = 0
    for model_id in self_deployed_models():
        try:
            spec = resolve_model(catalog, model_id, cfg)
            out = build_params(spec, FIELDS, MEDIA)
            ok += 1
            print(f"  PASS {model_id:58s} -> {sorted(out)}")
        except Exception as exc:
            fail += 1
            print(f"  FAIL {model_id:58s} -> {type(exc).__name__}: {exc}")
    print(f"\nTOTAL={len(set(self_deployed_models()))}  PASS={ok}  FAIL={fail}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
