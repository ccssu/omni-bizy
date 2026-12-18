from __future__ import annotations

import argparse
import logging
import sys


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    tool = args[0] if args and not args[0].startswith("-") else "serve"
    if tool in ("upload", "query"):
        sys.argv = [sys.argv[0]] + args[1:]
        from .tools import _cli_main
        return _cli_main(upload=(tool == "upload"))

    parser = argparse.ArgumentParser(prog="omni-bizy")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=18443)
    parser.add_argument("--config", default=None)
    parsed = parser.parse_args(args)
    import uvicorn
    from .app import create_app
    from .config import Config
    config = Config.load(parsed.config)
    if parsed.host:
        config.host = parsed.host
    config.port = parsed.port
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    print(f"omni-bizy on http://{config.host}:{config.port} — healthz /healthz", flush=True)
    uvicorn.run(create_app(config), host=config.host, port=config.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
