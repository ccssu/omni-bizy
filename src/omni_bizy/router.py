"""Model resolution + schema-driven parameter mapping (DESIGN.md §7).

No per-model tables: everything derives from the endpoint's live JSON-schema
properties, so newly added upstream endpoints work without gateway changes.
Requests may also carry upstream-native names (resolution, aspect_ratio, loras,
...) — any key that matches a schema property passes through unchanged.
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

# 请求字段 → 上游属性候选（取第一个存在于该 endpoint schema 的名字）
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
    "resolution_name": ("resolution", "resolution_name"),
    "ratio": ("aspect_ratio", "ratio"),
    "aspect_ratio": ("aspect_ratio", "ratio"),
}

# media 桶 → 上游属性候选（先属性名，后 x-field-type 兜底）
MEDIA: dict[str, tuple[str, ...]] = {
    "images": ("image_urls", "ref_images", "images"),
    "audios": ("audio_urls", "ref_audios", "audios"),
    "videos": ("ref_videos", "videos"),
    "first_frame": ("first_frame_url", "first_frame_urls"),
    "last_frame": ("last_frame_url", "last_frame_urls"),
}


def resolve_model(catalog: dict[str, EndpointSpec], model_id: str,
                  config: Config | None = None) -> EndpointSpec:
    """Find the EndpointSpec behind a client-supplied model id (aliases allowed)."""
    model_id = (model_id or "").strip()
    if not model_id:
        raise GatewayError("model id is empty", 404, err_type="not_found_error")
    target = (config.aliases if config else {}).get(model_id, model_id)
    spec = catalog.get(target) or catalog.get({k.lower(): v for k, v in catalog.items()}.get(target.lower(), ""))
    if spec is not None:
        return spec
    tail_hits = [s for s in catalog.values() if s.endpoint.endswith("/" + target)]
    if len(tail_hits) == 1:
        return tail_hits[0]
    if len(tail_hits) > 1:
        sample = ", ".join(sorted(s.endpoint for s in tail_hits)[:5])
        raise GatewayError(f"model {model_id!r} is ambiguous ({len(tail_hits)} matches, e.g. {sample});"
                           " use the full endpoint id from GET /v1/models", 404, err_type="not_found_error")
    raise GatewayError(f"model {model_id!r} not found or not exposed; see GET /v1/models",
                       404, err_type="not_found_error")


def build_params(spec: EndpointSpec, fields: dict[str, Any],
                 media: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Translate protocol-neutral fields + media into upstream flat params."""
    media = media or {}
    params: dict[str, Any] = {}

    for bucket, names in MEDIA.items():
        urls = [u for u in (media.get(bucket) or []) if isinstance(u, str) and u]
        if not urls:
            continue
        name = next((n for n in names if n in spec.properties), None)
        if name is None:
            name = _free_media_property(spec, _media_ftype(bucket), params)
        if name:
            params[name] = urls
        else:
            logger.debug("%s: no media property, dropped %d %s item(s)", spec.endpoint, len(urls), bucket)

    for key, value in (fields or {}).items():
        if value is None:
            continue
        _map_field(spec, key, value, params)

    _fill_required(spec, params)
    return params


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

def _media_ftype(bucket: str) -> str:
    if bucket in ("images", "first_frame", "last_frame"):
        return "images"
    return {"audios": "audios", "videos": "videos"}.get(bucket, "")


def _free_media_property(spec: EndpointSpec, ftype: str, taken: dict[str, Any]) -> str | None:
    """First schema property with the wanted x-field-type that is not already set."""
    for name, prop in spec.properties.items():
        if name in taken:
            continue
        if str((prop or {}).get("x-field-type") or "") == ftype:
            return name
    return None


def _map_field(spec: EndpointSpec, key: str, value: Any, params: dict[str, Any]) -> None:
    # size: only WxH shapes map to image_size; other spellings log-and-drop
    if key == "size" and isinstance(value, str) and _WXH.match(value):
        name = next((n for n in ("image_size", "image_sizes") if n in spec.properties), None)
        if name:
            params[name] = value
            return
    if key in ("n", "count", "num_images", "batch_size"):
        name = next((n for n in ("batch_size", "num_images", "n") if n in spec.properties), None)
        if name and not isinstance(value, bool):
            try:
                value = int(value)
            except (TypeError, ValueError):
                logger.debug("n=%r is not an integer; dropped", value)
                return
            if value >= 1:
                params[name] = value
        return
    if key == "voice":
        _place_enum_guarded(spec, next((n for n in ("voice", "voice_name") if n in spec.properties), None), value, params)
        return

    name = key if key in spec.properties else next(
        (c for c in FIELDS.get(key, ()) if c in spec.properties), None)
    if name is None:
        logger.debug("%s: field %r not in schema; dropped", spec.endpoint, key)
        return
    _place_enum_guarded(spec, name, value, params)


def _place_enum_guarded(spec: EndpointSpec, name: str | None, value: Any, params: dict[str, Any]) -> None:
    if name is None:
        return
    enum = _enum(spec, name)
    if enum is not None and value not in enum:
        fallback = _default(spec, name)
        logger.info("%s: %s=%r not allowed (allowed: %s); using %r",
                    spec.endpoint, name, value, enum[:8], fallback)
        value = fallback
    prop = spec.properties.get(name) or {}
    if prop.get("type") == "array" and isinstance(value, str):
        value = [value]
    if prop.get("type") == "boolean" and isinstance(value, str):
        value = value.strip().lower() in ("true", "1", "yes", "on")
    if prop.get("type") in ("integer", "number") and isinstance(value, str):
        value = _to_number(value, default=value)
    params[name] = value


def _to_number(value: str, default: Any) -> Any:
    try:
        number = float(value)
    except ValueError:
        return default
    return int(number) if number.is_integer() and "." not in value else number


def _enum(spec: EndpointSpec, name: str) -> list[Any] | None:
    prop = spec.properties.get(name) or {}
    values = prop.get("enum")
    if not values and isinstance(prop.get("x-field-options"), dict):
        values = prop["x-field-options"].get("values")
    return [v for v in values if v != ""] if isinstance(values, list) and values else None


def _default(spec: EndpointSpec, name: str) -> Any:
    prop = spec.properties.get(name) or {}
    if "default" in prop:
        return prop["default"]
    options = prop.get("x-field-options") if isinstance(prop.get("x-field-options"), dict) else {}
    if options:
        if isinstance(options.get("max"), (int, float)) and isinstance(options.get("min"), (int, float)):
            return round((options["min"] + options["max"]) / 2, 2)
        if options.get("min") is not None:
            return options["min"]
    enum = _enum(spec, name)
    if enum:
        return enum[0]
    return {"integer": 1, "number": 1.0, "boolean": False, "string": "",
            "array": []}.get(prop.get("type") or "")


def _absent(value: Any) -> bool:
    """Required-param check: 0 and False are real values, not gaps."""
    return value is None or value == "" or value == []


def _fill_required(spec: EndpointSpec, params: dict[str, Any]) -> None:
    """Satisfy every required param from the schema; 400 when impossible."""
    missing = [n for n in sorted(spec.required) if _absent(params.get(n))]
    for name in missing:
        params[name] = _default(spec, name)
    dead = [n for n in missing if _absent(params[name])]
    if dead:
        raise GatewayError(
            f"model {spec.endpoint} requires {', '.join(dead)} and no default exists;"
            f" supply it in the request (doc: {spec.llms_url()})",
            400, err_type="invalid_request_error")
