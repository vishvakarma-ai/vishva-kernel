"""
Run API Routes

Endpoints for executing agents and retrieving run history.

POST /api/run/{agent_id}       — Execute agent (SSE streaming output)
GET  /api/run/history          — Get all past runs
GET  /api/run/history/{run_id} — Get a specific run record
DELETE /api/run/history/{run_id} — Delete a run record

Security: The API key is read from X-LLM-API-Key header, used only for
the duration of this request, and never written to disk or logs.
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse

from api.schemas.run import ApiResponse, RunRequest
from core.agent_runner import AgentRunner
from core.kernel import kernel
from db.local import delete_run, get_run, get_runs

logger = logging.getLogger("vishva.routes.run")
router = APIRouter()

# Module-level runner instance (shares kernel's subsystems)
_runner: AgentRunner | None = None


def get_runner() -> AgentRunner:
    global _runner
    if _runner is None:
        _runner = AgentRunner(
            llm_router=kernel.llm_router,
            memory_manager=kernel.memory_manager,
        )
    return _runner


@router.post("/{agent_id}")
async def run_agent(
    agent_id: str,
    body: RunRequest,
    x_llm_api_key: str = Header(default="", alias="X-LLM-API-Key"),
    x_llm_provider: str = Header(default="openai", alias="X-LLM-Provider"),
):
    """
    Execute an agent and stream the output via Server-Sent Events.

    Required header:
      X-LLM-API-Key: <your-api-key>   (never stored by the kernel)

    Optional header:
      X-LLM-Provider: openai | anthropic | ollama | openai-compatible

    Each SSE event is a plain text token chunk.
    The stream ends with a special [DONE] event.
    """
    agent = kernel.agent_loader.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")

    # Use provider from header > body > default
    provider = x_llm_provider or body.provider or "openai"

    # For Ollama, no API key is needed; allow empty
    if provider != "ollama" and not x_llm_api_key:
        raise HTTPException(
            status_code=400,
            detail="X-LLM-API-Key header is required for non-Ollama providers.",
        )

    runner = get_runner()

    async def event_stream():
        try:
            async for token in runner.run(
                agent=agent,
                input_text=body.input,
                api_key=x_llm_api_key,
                provider=provider,
                model_override=body.model_override,
                session_id=body.session_id,
            ):
                # Escape newlines inside JSON-encoded token
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error("Streaming error for agent '%s': %s", agent_id, exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/history", response_model=ApiResponse)
async def get_history(
    agent_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """Return run history, optionally filtered by agent_id."""
    runs = await get_runs(agent_id=agent_id, limit=limit, offset=offset)
    return {"success": True, "data": runs, "error": None}


@router.get("/history/{run_id}", response_model=ApiResponse)
async def get_run_detail(run_id: str):
    """Return a single run record."""
    run = await get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"success": True, "data": run, "error": None}


@router.delete("/history/{run_id}", response_model=ApiResponse)
async def delete_run_record(run_id: str):
    """Delete a run record."""
    deleted = await delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"success": True, "data": {"deleted": run_id}, "error": None}
