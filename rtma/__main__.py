"""Run the agent server: ``python -m rtma [--host H] [--port P]``."""

from __future__ import annotations

import argparse

import uvicorn

from .config import load_settings
from .server import create_app
from .util import hires_timer


def main() -> None:
    s = load_settings()
    ap = argparse.ArgumentParser(description="Realtime multimodal voice agent")
    ap.add_argument("--host", default=s.server.host)
    ap.add_argument("--port", type=int, default=s.server.port)
    ap.add_argument("--llm", choices=["hf", "openai", "mock"], help="override RTMA_LLM_BACKEND")
    args = ap.parse_args()
    if args.llm:
        s.llm.backend = args.llm
    s.server.host, s.server.port = args.host, args.port
    hires_timer()
    app = create_app(s)
    # ws_ping_interval keeps NATs/proxies from idling the socket out; the
    # application-level ping/pong is used for clock sync and liveness.
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", ws_ping_interval=10, ws_ping_timeout=20, ws_max_size=4 * 1024 * 1024)


if __name__ == "__main__":
    main()
