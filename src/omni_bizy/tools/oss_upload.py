"""python -m omni_bizy.tools.oss_upload FILE...

Upload local files once (sha256 cache at ~/.bizyair_cache.json), print the
resulting access URL each line — reusable in any task media parameter.
"""

from __future__ import annotations

import asyncio
import sys

from ..config import Config
from ..tools.common import one_session


def main(argv: list[str] | None = None) -> int:
    paths = [a for a in (argv if argv is not None else sys.argv[1:]) if not a.startswith("-")]
    use_cache = "--no-cache" not in (argv or sys.argv[1:] if argv is None else argv)
    if not paths:
        print(__doc__)
        return 2
    from ..upload import upload_file
    from ..auth import key_from_env
    key = key_from_env()
    config = Config.load()

    async def run() -> int:
        failed = 0
        async with one_session() as session:
            for path in paths:
                url = await upload_file(session, config.api_base, config.meta_base,
                                        key, path, use_cache)
                print(f"{path} -> {url}")
                failed += 0 if url else 1
        return failed

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
