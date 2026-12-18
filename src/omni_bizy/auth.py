"""Key pass-through: every outbound call reuses the caller's own BizyAir key.

Accepts `Authorization: Bearer <key>` (OpenAI / community style), plus
`x-api-key` and `x-goog-api-key` (google-genai SDK) so a single channel works
for both protocols.
"""

from __future__ import annotations

from aiohttp import web

from .errors import GatewayError


def bearer_key(request: web.Request) -> str:
    auth = request.headers.get("Authorization") or ""
    if auth.startswith("Bearer ") and len(auth) > 16:
        return auth[7:].strip()
    for header in ("x-api-key", "x-goog-api-key"):
        value = request.headers.get(header) or ""
        if len(value) > 8:
            return value.strip()
    raise GatewayError(
        "Missing API key: send 'Authorization: Bearer <BizyAir key>' "
        "(or x-api-key / x-goog-api-key). The gateway forwards your key to BizyAir.",
        401, err_type="invalid_request_error",
    )
