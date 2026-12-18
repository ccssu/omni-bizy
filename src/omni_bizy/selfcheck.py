"""Offline self-check: python -m omni_bizy.selfcheck

1. SigV4 signing on a fixed vector (expected literal embedded).
2. router.build_params on three real endpoint schemas.

Set BIZYAIR_SCHEMA_FILE to a schemas.yaml dump (default /tmp/bizyair_explore/schemas.yaml).
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, field

from .config import Config
from .router import build_params
from .schemas import parse_catalog

# 70-byte 1x1 PNG: stable SigV4 test vector
_PNG_HEX = (
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d"
    "49444154789c63f8cfc0c00000040101004706cade0000000049454e44ae426082")
_EXPECTED_AUTH = (
    "AWS4-HMAC-SHA256 Credential=STS.NYZ1EXAMPLE/20260918/us-east-1/s3/aws4_request, "
    "SignedHeaders=x-amz-content-sha256;x-amz-date;x-amz-security-token, "
    "Signature=4e0981b0852b8e1aac0af09859b3aacf025dfe014066d72673a684682f4b5f1c")


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class SelfCheck:
    schema_file: str = field(default_factory=lambda: os.environ.get(
        "BIZYAIR_SCHEMA_FILE", "/tmp/bizyair_explore/schemas.yaml"))
    config: Config = field(default_factory=Config)
    results: list[CheckResult] = field(default_factory=list)

    def run(self) -> int:
        self.sigv4()
        asyncio.run(self.router_cases())
        return self.report()

    def report(self) -> int:
        width = max(len(r.name) for r in self.results)
        for r in self.results:
            print(f"{r.name:<{width}}  {'ok' if r.ok else 'FAIL'}  {r.detail}")
        passed = sum(r.ok for r in self.results)
        print(f"\n{passed}/{len(self.results)} checks passed")
        return 0 if passed == len(self.results) else 1

    def sigv4(self) -> None:
        import hashlib
        import hmac
        blob = bytes.fromhex(_PNG_HEX)
        amz_date = "20260918T000000Z"
        payload_sha = hashlib.sha256(blob).hexdigest()
        headers = {"x-amz-content-sha256": payload_sha, "x-amz-date": amz_date,
                   "x-amz-security-token": "selfcheck-token"}
        signed = ";".join(sorted(headers))
        canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
        canonical = ("PUT\n/inputs_temp/20260918/selfcheck.png\n\n"
                     f"{canonical_headers}\n{signed}\n{payload_sha}")
        scope = "20260918/us-east-1/s3/aws4_request"
        sts = ("AWS4-HMAC-SHA256\n" + amz_date + "\n" + scope + "\n"
               + hashlib.sha256(canonical.encode()).hexdigest())
        key = hmac.new(("AWS4selfcheck-secret").encode(), b"20260918", hashlib.sha256).digest()
        for step in ("us-east-1", "s3", "aws4_request"):
            key = hmac.new(key, step.encode(), hashlib.sha256).digest()
        signature = hmac.new(key, sts.encode(), hashlib.sha256).hexdigest()
        auth = (f"AWS4-HMAC-SHA256 Credential=STS.NYZ1EXAMPLE/{scope}, "
                f"SignedHeaders={signed}, Signature={signature}")
        self.results.append(CheckResult("sigv4 vector", auth == _EXPECTED_AUTH, auth[-24:]))

    async def router_cases(self) -> None:
        with open(self.schema_file, encoding="utf-8") as fp:
            catalog = parse_catalog(fp.read(), self.config)

        spec = catalog["gpt-image-2-official/text-to-image"]
        params = build_params(spec, {"prompt": "a cat", "size": "1024x1024"}, {})
        self.results.append(CheckResult(
            "t2i size/quality",
            params.get("image_size") == "1024x1024"
            and params.get("quality") in ("auto", "low", "medium", "high")
            and params.get("prompt") == "a cat", str(params)))

        spec = catalog["nano-banana-2-1-official/image-to-image"]
        params = build_params(spec, {"prompt": "edit this", "n": 2}, {"images": ["https://x/1.png"]})
        self.results.append(CheckResult(
            "i2i media+resolution",
            params.get("image_urls") == ["https://x/1.png"]
            and params.get("resolution") in ("1K", "2K", "4K")
            and params.get("num_images") == 2, str(params)))

        spec = catalog["pixverse-v7-official/text-to-video"]
        params = build_params(spec, {"prompt": "drone shot"}, {})
        self.results.append(CheckResult(
            "t2v minimal (optional defaults left to upstream)",
            params == {"prompt": "drone shot"}, str(params)))


def main() -> int:
    return SelfCheck().run()


if __name__ == "__main__":
    sys.exit(main())
