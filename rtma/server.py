"""FastAPI application: static web client, WebSocket endpoint, JSON APIs."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, load_settings
from .engines import load_engines
from .transport.ws import SessionRegistry, handle_ws
from .util import setup_logging

log = logging.getLogger("rtma.server")
ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"


def create_app(settings: Settings | None = None, engines=None) -> FastAPI:
    settings = settings or load_settings()
    setup_logging(settings.server.log_level)
    registry = SessionRegistry(settings.server.resume_ttl_s)
    runs_dir = Path(settings.server.runs_dir)
    state: dict = {"engines": engines}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["engines"] is None:
            state["engines"] = load_engines(settings)
        eng = state["engines"]
        llm_warm = getattr(eng.llm, "startup", None)
        if llm_warm is not None:
            await llm_warm()
        log.info("ready on http://%s:%d  (llm=%s)", settings.server.host, settings.server.port, eng.llm.name)
        yield
        await eng.close()

    app = FastAPI(title="Realtime Multimodal Voice Agent", lifespan=lifespan)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await handle_ws(ws, state["engines"], settings, registry, runs_dir)

    @app.get("/api/health")
    async def health():
        eng = state["engines"]
        return {"ok": eng is not None, "llm": getattr(eng.llm, "name", None) if eng else None, "sessions": len(registry.live)}

    @app.get("/api/config")
    async def config():
        return settings.public()

    @app.get("/api/sessions")
    async def sessions():
        return {sid: s.status() for sid, s in registry.live.items()}

    @app.get("/api/sim/{name:path}")
    async def sim_asset(name: str):
        """Simulation-mode assets (scenes, utterances) produced by bench/synth.py."""
        base = (settings.data_dir / "bench").resolve()
        p = (base / name).resolve()
        if base not in p.parents and p != base:
            raise HTTPException(404)
        if p.is_dir() or not p.exists():
            raise HTTPException(404, "run `python -m bench.synth` first")
        return FileResponse(p)

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.exception_handler(Exception)
    async def on_error(_, exc: Exception):  # pragma: no cover
        log.exception("unhandled error")
        return JSONResponse({"error": str(exc)}, status_code=500)

    return app
