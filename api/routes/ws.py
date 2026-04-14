"""
WebSocket Routes

Real-time status updates for agent runs, kernel state, and installation progress.

WS /ws/status     — Kernel status and agent list updates
WS /ws/run/{id}   — Live run output for a specific run
"""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from core.kernel import kernel

logger = logging.getLogger("vishva.routes.ws")
router = APIRouter()


class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self) -> None:
        self._connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.append(ws)
        logger.debug("WS connected. Total: %d", len(self._connections))

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self._connections:
            self._connections.remove(ws)
        logger.debug("WS disconnected. Total: %d", len(self._connections))

    async def broadcast(self, message: dict) -> None:
        dead: list[WebSocket] = []
        for ws in self._connections:
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


@router.websocket("/status")
async def status_ws(ws: WebSocket):
    """
    Broadcast kernel status every 5 seconds.
    Clients receive: {"type": "status", "data": {...}}
    """
    await manager.connect(ws)
    try:
        while True:
            status = await kernel.status()
            await ws.send_json({"type": "status", "data": status})
            await asyncio.sleep(5)
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception as exc:
        logger.error("Status WS error: %s", exc)
        manager.disconnect(ws)
