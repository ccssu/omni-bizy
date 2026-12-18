"""Unified error model shared by every layer.

Two wire shapes are rendered from one GatewayError so the same failure reads
naturally under both community protocols:

* OpenAI   -> {"error": {"message", "type", "code"}}
* Google   -> {"error": {"code", "message", "status"}}

Upstream BizyAir business codes are folded into HTTP statuses once, here
(DESIGN.md §9), so handlers never repeat the mapping.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("omni_bizy.errors")

# BizyAir business code -> (http status, openai error type, retryable)
_UPSTREAM_CODE_MAP: dict[int, tuple[int, str, bool]] = {
    30008: (401, "invalid_request_error", False),   # not logged in / bad key
    20052: (401, "invalid_request_error", False),
    20049: (402, "insufficient_quota", False),      # out of balance
    30039: (429, "rate_limit_error", True),         # queue full
    30040: (429, "rate_limit_error", True),         # parallel limit
    59006: (429, "rate_limit_error", True),
    50600: (429, "rate_limit_error", True),
    50601: (429, "rate_limit_error", True),
    50503: (502, "api_error", True),                # redis / upstream timeout
    50517: (503, "service_unavailable", True),
    20021: (403, "content_policy_violation", False),
    30094: (403, "content_policy_violation", False),
    30009: (404, "not_found_error", False),
}

# Google RPC status strings per HTTP code (used for the /v1beta shape).
_GOOGLE_STATUS: dict[int, str] = {
    400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 402: "FAILED_PRECONDITION",
    403: "PERMISSION_DENIED", 404: "NOT_FOUND", 429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL", 502: "BAD_GATEWAY", 503: "UNAVAILABLE", 504: "DEADLINE_EXCEEDED",
}


class GatewayError(Exception):
    """One error type for the whole gateway; rendered per protocol on the way out."""

    def __init__(self, message: str, status: int = 502, *,
                 err_type: str = "api_error", code: str | None = None,
                 retryable: bool = False):
        super().__init__(message)
        self.message = message
        self.status = int(status)
        self.err_type = err_type
        self.code = code
        self.retryable = retryable

    # -- wire renderers ----------------------------------------------------
    def to_openai(self) -> dict[str, Any]:
        body: dict[str, Any] = {"message": self.message, "type": self.err_type}
        if self.code is not None:
            body["code"] = self.code
        return {"error": body}

    def to_google(self) -> dict[str, Any]:
        return {"error": {
            "code": self.status,
            "message": self.message,
            "status": _GOOGLE_STATUS.get(self.status, "INTERNAL"),
        }}


def from_upstream(payload: Any, *, default_status: int = 502) -> GatewayError:
    """Fold a non-success BizyAir envelope {code,message,...} into a GatewayError."""
    code = None
    message = "upstream error"
    if isinstance(payload, dict):
        code = payload.get("code")
        message = str(payload.get("message") or message)
        if not code and payload.get("error"):
            message = str(payload["error"])[:500]
    http_status, err_type, retryable = _UPSTREAM_CODE_MAP.get(
        code if isinstance(code, int) else -1,
        (default_status, "api_error", False),
    )
    return GatewayError(f"bizyair: {message}", http_status, err_type=err_type,
                        code=str(code) if code is not None else None, retryable=retryable)
