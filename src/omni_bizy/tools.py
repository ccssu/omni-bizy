from __future__ import annotations

import asyncio
import contextlib
import json
import sys

import aiohttp

from .config import Config
from .core import GatewayError, ModelZooClient, key_from_env, one_session, upload_file


def _cli_main(upload: bool) -> int:
    args = list(sys.argv[1:])
    if upload:
        paths = [a for a in args if not a.startswith("-")]
        use_cache = "--no-cache" not in args
        if not paths:
            print("usage: python -m omni_bizy.tools upload FILE...")
            return 2

        async def run_upload() -> int:
            key = key_from_env()
            config = Config.load()
            failed = 0
            async with one_session() as session:
                for path in paths:
                    url = await upload_file(session, config.api_base, config.meta_base,
                                            key, path, use_cache)
                    print(f"{path} -> {url}")
                    failed += 0 if url else 1
            return failed
        return asyncio.run(run_upload())

    rids = [a for a in args if not a.startswith("-")]
    as_json = "--json" in args
    if not rids:
        print("usage: python -m omni_bizy.tools query RID... [--json]")
        return 2

    async def run_query() -> int:
        key = key_from_env()
        config = Config.load()
        async with one_session() as session:
            client = ModelZooClient(session, config.api_base, config.poll_intervals)
            for rid in rids:
                data = await client.get_task(key, rid)
                if as_json:
                    print(json.dumps(data, ensure_ascii=False))
                else:
                    outputs = data.get("outputs") or {}
                    print(f"{rid}: {data.get('status')} outputs={list(outputs)} "
                          f"message={data.get('message') or '-'}")
        return 0
    return asyncio.run(run_query())
