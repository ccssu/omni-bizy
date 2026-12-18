"""python -m omni_bizy.tools.query_task REQUEST_ID...

Print the live task state from upstream; --json dumps the whole data block.
"""

from __future__ import annotations

import asyncio
import json
import sys

from ..config import Config
from ..modelzoo import ModelZooClient
from .common import key_from_env, one_session


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    rids = [a for a in args if not a.startswith("-")]
    if not rids:
        print(__doc__)
        return 2
    key = key_from_env()
    config = Config.load()

    async def run() -> int:
        async with one_session() as session:
            client = ModelZooClient(session, config.api_base, config.poll_intervals)
            failed = 0
            for rid in rids:
                data = await client.get_task(key, rid)
                if as_json:
                    print(json.dumps(data, ensure_ascii=False))
                else:
                    outputs = data.get("outputs") or {}
                    print(f"{rid}: {data.get('status')} outputs={list(outputs)} "
                          f"message={data.get('message') or '-'}")
                failed += 0 if data.get("status") == "Success" else 1
        return 0

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
