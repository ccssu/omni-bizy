"""Schema-driven parameter mapping (DESIGN.md §7). No per-model tables —
everything derives from the endpoint's live JSON-Schema properties, so new
upstream endpoints work without gateway changes. Request keys that match a
schema property (resolution, aspect_ratio, loras, ...) pass through verbatim.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .config import Config
from .errors import GatewayError
from .schemas import EndpointSpec

logger = logging.getLogger("omni_bizy.router")

_WXH = re.compile(r"^\s*(\d{2,5})\s*[xX×]\s*(\d{2,5})\s*$")

FIELDS: dict[str, tuple[str, ...]] = {
    "prompt": ("prompt", "input", "text"),
    "input": ("input", "prompt", "text"),
    "negative_prompt": ("negative_prompt",),
    "seed": ("seed",),
    "steps": ("steps",),
    "guidance_scale": ("guidance_scale", "cfg"),
    "max_tokens": ("max_tokens",),
    "temperature": ("temperature",),
    "speed": ("speed",),
    "duration": ("duration",),
    "seconds": ("duration",),
    "language": ("language",),
    "response_format": ("response_format", "output_format"),
    "instructions": ("instructions", "ref_text"),
    "system": ("system_prompt", "system"),
    "resolution_name": ("resolution",),
    "ratio": ("aspect_ratio",),
    "aspect_ratio": ("aspect_ratio",),
}

MEDIA: dict[str, tuple[str, ...]] = {
    "images": ("image_urls", "ref_images", "images"),
    "audios": ("audio_urls", "ref_audios", "audios"),
    "videos": ("ref_videos", "videos"),
    "first_frame": ("first_frame_url", "first_frame_urls"),
    "last_frame": ("last_frame_url", "last_frame_urls"),
}


def resolve_model(catalog: dict[str, EndpointSpec], model_id: str,
                  config: Config | None = None) -> EndpointSpec:
    target = (model_id or "").strip()
    if config:
        target = config.aliases.get(target, target)
    spec = catalog.get(target)
    if spec is None:
        spec = next((s for s in catalog.values() if s.endpoint.lower() == target.lower()
                     or s.endpoint.endswith("/" + target)), None)
    if spec is None:
        raise GatewayError(f"model {model_id!r} not found or not exposed; see GET /v1/models",
                           404, err_type="not_found_error")
    return spec


def build_params(spec: EndpointSpec, fields: dict[str, Any],
                 media: dict[str, list[str]] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for bucket, urls in (media or {}).items():
        urls = [u for u in urls if u]
        if not urls:
            continue
        ftype = "images" if bucket in ("images", "first_frame", "last_frame") else (
            "audios" if bucket == "audios" else "videos")
        name = next((n for n in MEDIA.get(bucket, ()) if n in spec.properties), None) \
            or next((n for n, p in spec.properties.items()
                     if (p or {}).get("x-field-type") == ftype and n not in params), None)
        if name:
            params[name] = urls
        else:
            logger.debug("%s: dropped %d %s item(s)", spec.endpoint, len(urls), bucket)
    for key, value in (fields or {}).items():
        if value is None:
            continue
        _map_field(spec, key, value, params)
    for name in sorted(spec.required):
        if params.get(name) in (None, "", []):
            params[name] = _default(spec, name)
        if params[name] in (None, "", []):
            raise GatewayError(f"model {spec.endpoint} requires {name!r} and no default exists;"
                               f" supply it in the request (doc: {spec.llms_url()})",
                               400, err_type="invalid_request_error")
    return params


def _map_field(spec: EndpointSpec, key: str, value: Any, params: dict[str, Any]) -> None:
    prop = spec.properties.get(key) or {}
    if key == "size" and isinstance(value, str) and _WXH.match(value):
        key = next((n for n in ("image_size", "image_sizes") if n in spec.properties), key)
        prop = spec.properties.get(key) or {}
    elif key in ("n", "count", "num_images", "batch_size"):
        target = next((n for n in ("batch_size", "num_images", "n") if n in spec.properties), None)
        if target:
            _place(spec, target, value, params)
        return
    elif key == "voice":
        target = next((n for n in ("voice", "voice_name") if n in spec.properties), None)
        if target:
            _place(spec, target, value, params)
        return
    if not prop:
        target = next((c for c in FIELDS.get(key, ()) if c in spec.properties), None)
        if target is None:
            logger.debug("%s: field %r not in schema; dropped", spec.endpoint, key)
            return
        key, prop = target, spec.properties.get(target) or {}
    _place(spec, key, value, params, prop)


def _place(spec: EndpointSpec, key: str, value: Any, params: dict[str, Any], prop: dict) -> None:
    enum = {v for v in (prop.get("enum") or ((prop.get("x-field-options") or {}).get("values") or [])) if v != ""}
    if enum and value not in enum:
        fallback = _default(spec, key)
        logger.info("%s: %s=%r not allowed (allowed: %s); using %r",
                    spec.endpoint, key, value, sorted(enum)[:8], fallback)
        value = fallback
    if prop.get("type") == "array" and isinstance(value, str):
        value = [value]
    if prop.get("type") == "boolean" and isinstance(value, str):
        value = value.strip().lower() in ("true", "1", "yes", "on")
    if prop.get("type") in ("integer", "number") and isinstance(value, str):
        number = _to_number(value)
        if number is not None:
            value = number
    params[key] = value


def _to_number(value: str) -> int | float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if number.is_integer() and "." not in value else number


def _default(spec: EndpointSpec, key: str) -> Any:
    prop = spec.properties.get(key) or {}
    if "default" in prop:
        return prop["default"]
    options = prop.get("x-field-options") or {}
    lo, hi = options.get("min"), options.get("max")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return round((lo + hi) / 2, 2)
    if lo is not None:
        return lo
    enum = [v for v in (prop.get("enum") or ((prop.get("x-field-options") or {}).get("values") or [])) if v != ""]
    if enum:
        return enum[0]
    return {"integer": 1, "number": 1.0, "boolean": False}.get(prop.get("type"))
