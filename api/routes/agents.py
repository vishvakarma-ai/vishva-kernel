"""
Agent API Routes

Endpoints for listing, inspecting, installing, and removing .vk agents.

GET    /api/agents            — List all installed agents
GET    /api/agents/{id}       — Get agent detail
POST   /api/agents/install    — Install from Hub (SSE progress stream)
DELETE /api/agents/{id}       — Remove an installed agent
POST   /api/agents/reload     — Reload all agents from disk
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from api.schemas.agent import ApiResponse, InstallRequest
from core.kernel import kernel

logger = logging.getLogger("vishva.routes.agents")
router = APIRouter()


@router.get("", response_model=ApiResponse)
async def list_agents():
    """Return all currently loaded (installed) agents."""
    agents = kernel.agent_loader.list_agents()
    return {
        "success": True,
        "data": [a.to_dict() for a in agents],
        "error": None,
    }


@router.get("/{agent_id}", response_model=ApiResponse)
async def get_agent(agent_id: str):
    """Return details for a specific agent."""
    agent = kernel.agent_loader.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
    return {"success": True, "data": agent.to_dict(), "error": None}


@router.post("/install")
async def install_agent(body: InstallRequest):
    """
    Install an agent from Vishva Hub.

    Returns a Server-Sent Events stream with progress updates.
    Each event is a JSON object: {"stage": str, "message": str, "percent": int}
    """
    async def event_stream():
        try:
            async for progress in kernel.package_manager.install_from_hub(
                body.agent_name, version=body.version
            ):
                data = json.dumps(progress.to_dict())
                yield f"data: {data}\n\n"

            # Reload the newly installed agent
            from pathlib import Path
            agent_dir = kernel.agents_dir / body.agent_name
            if agent_dir.exists():
                try:
                    await kernel.agent_loader.load_agent(agent_dir)
                except Exception as exc:
                    logger.error("Failed to load agent after install: %s", exc)

            yield f"data: {json.dumps({'stage': 'complete', 'message': 'Ready.', 'percent': 100})}\n\n"
        except Exception as exc:
            error_data = json.dumps({"stage": "error", "message": str(exc), "percent": 0})
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/{agent_id}", response_model=ApiResponse)
async def remove_agent(agent_id: str):
    """Remove an installed agent."""
    removed = await kernel.package_manager.remove(agent_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
    await kernel.agent_loader.unload_agent(agent_id)
    return {"success": True, "data": {"removed": agent_id}, "error": None}


@router.post("/reload", response_model=ApiResponse)
async def reload_agents():
    """Reload all agents from the agents directory."""
    kernel.agent_loader.loaded_agents.clear()
    await kernel.agent_loader.load_all()
    return {
        "success": True,
        "data": {"loaded": len(kernel.agent_loader.loaded_agents)},
        "error": None,
    }
