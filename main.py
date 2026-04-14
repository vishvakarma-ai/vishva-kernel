"""
Vishva Kernel — FastAPI Entry Point

The kernel is the heart of the Vishvakarma AI Agent OS.
It runs as a local server on localhost:8000 and exposes:
  - REST API for agents, execution, settings, and marketplace proxy
  - Server-Sent Events (SSE) for streaming agent output
  - WebSocket endpoint for real-time status updates

Security: API keys are NEVER stored. They are passed per-request via
the X-LLM-API-Key header, forwarded directly to the LLM provider, and
immediately discarded after the request completes.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import agents, marketplace, run, settings, ws
from core.kernel import kernel
from db.local import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("vishva.kernel")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize kernel resources on startup and clean up on shutdown."""
    logger.info("Starting Vishva Kernel...")
    await init_db()
    await kernel.startup()
    logger.info("Vishva Kernel is ready.")
    yield
    logger.info("Shutting down Vishva Kernel...")
    await kernel.shutdown()


app = FastAPI(
    title="Vishva Kernel API",
    description="Local AI Agent runtime — the heart of Vishvakarma.",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# Allow the UI (localhost:3000) and CLI to talk to the kernel
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Run-ID"],
)

# Mount API routers
app.include_router(agents.router, prefix="/api/agents", tags=["agents"])
app.include_router(run.router, prefix="/api/run", tags=["run"])
app.include_router(settings.router, prefix="/api/settings", tags=["settings"])
app.include_router(marketplace.router, prefix="/api/marketplace", tags=["marketplace"])
app.include_router(ws.router, prefix="/ws", tags=["websocket"])


@app.get("/api/health", tags=["health"])
async def health_check():
    """Kernel health check endpoint."""
    return {
        "success": True,
        "data": {
            "status": "ok",
            "version": "0.1.0",
            "kernel": await kernel.status(),
        },
        "error": None,
    }
