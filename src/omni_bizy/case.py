from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class Case:
    endpoint: str
    script: str
    modality: str = "video"
    cache: bool = True
    audio_with_ref_video: bool = False

    def audio_fields(self, has_ref_video: bool) -> tuple[str, ...]:
        if self.audio_with_ref_video and has_ref_video:
            return ("ref_video_audios", "audio_urls", "ref_audios", "audios")
        return ("audio_urls", "ref_audios", "audios")


CASES: dict[str, Case] = {
    "minimax-h3-official/reference-to-video": Case(
        "minimax-h3-official/reference-to-video", "openai-multimodal-video"),
    "minimax-h3-lora-channel/reference-to-video": Case(
        "minimax-h3-lora-channel/reference-to-video", "openai-multimodal-video",
        audio_with_ref_video=True),
}


def case_for(endpoint: str) -> Case | None:
    return CASES.get(endpoint)


def fingerprint(endpoint: str, fields: dict, media: dict) -> str:
    payload = {
        "endpoint": endpoint,
        "fields": {k: v for k, v in sorted(fields.items()) if v is not None},
        "media": {k: sorted(set(v)) for k, v in sorted(media.items())},
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class CaseStore:
    def __init__(self, path: str):
        self.path = os.path.expanduser(path)
        self._inv: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        try:
            data = json.load(open(self.path, encoding="utf-8"))
            self._inv = data.get("invocations") if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self._inv = {}

    def _save(self) -> None:
        payload = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "invocations": self._inv,
        }
        tmp = self.path + ".tmp"
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            json.dump(payload, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def get(self, fp: str) -> dict | None:
        return self._inv.get(fp)

    def put(self, fp: str, entry: dict) -> None:
        if not self._inv:
            self._load()
        self._inv[fp] = entry
        self._save()

    def remember(self, fp: str, url: str) -> None:
        entry = self._inv.get(fp)
        if url and (entry is None or entry.get("url") != url):
            self.put(fp, {"url": url, "cached_at": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


class CaseRuntime:
    def __init__(self, store_path: str):
        self.cases = {c.endpoint: c for c in CASES.values()}
        self.store = CaseStore(store_path)
        self.hits: dict[str, dict] = {}
        self.rid_fp: dict[str, str] = {}

    def plan(self, endpoint: str, fields: dict, media: dict) -> tuple[Case | None, str | None]:
        case = case_for(endpoint)
        if case is None or not case.cache:
            return case, None
        return case, fingerprint(endpoint, fields, media)

    def cached(self, fp: str) -> dict | None:
        return self.store.get(fp)

    def remember(self, fp: str, url: str) -> None:
        self.store.remember(fp, url)

    def mark_hit(self, rid: str, entry: dict) -> None:
        self.hits[rid] = entry

    def hit(self, rid: str) -> dict | None:
        return self.hits.get(rid)

    def track(self, rid: str, fp: str) -> None:
        self.rid_fp[rid] = fp

    def fp_of(self, rid: str) -> str | None:
        return self.rid_fp.get(rid)
