"""GET /v1/models — exposed catalog as an OpenAI model list."""

from __future__ import annotations

from aiohttp import web

from ..pipeline import Pipeline


def register(app: web.Application) -> None:
    app.router.add_get("/v1/models", models)


async def models(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    catalog = await pipe.catalog()
    return web.json_response({
        "object": "list",
        "data": [{"id": ep, "object": "model", "owned_by": "bizyair",
                  "category": spec.category, "modality": spec.modality}
                 for ep, spec in sorted(catalog.items())],
    })
