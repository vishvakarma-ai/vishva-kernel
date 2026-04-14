"""
Marketplace Proxy Routes

Proxies requests to the Vishva Hub cloud API so the UI only needs
to talk to the local kernel.

GET  /api/marketplace/search          — Search agents on Vishva Hub
GET  /api/marketplace/featured        — Get featured agents
GET  /api/marketplace/agents/{id}     — Get agent detail from Hub
GET  /api/marketplace/categories      — List categories
"""

from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, HTTPException, Query

from db.local import get_settings

logger = logging.getLogger("vishva.routes.marketplace")
router = APIRouter()

DEFAULT_HUB_URL = "https://api.vishvakarma.ai"


async def _hub_url() -> str:
    settings = await get_settings()
    return settings.get("hub_url", DEFAULT_HUB_URL).rstrip("/")


@router.get("/search")
async def search_agents(
    q: str = Query(default="", description="Search query"),
    category: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    """Search agents on Vishva Hub."""
    hub = await _hub_url()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                f"{hub}/api/marketplace/search",
                params={"q": q, "category": category, "page": page, "page_size": page_size},
            )
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as exc:
        logger.warning("Hub search failed: %s", exc)
        # Return empty result gracefully when Hub is unreachable
        return {"success": True, "data": {"agents": [], "total": 0}, "error": None}


@router.get("/featured")
async def get_featured():
    """Get featured agents from Vishva Hub."""
    hub = await _hub_url()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{hub}/api/marketplace/featured")
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as exc:
        logger.warning("Hub featured failed: %s", exc)
        return {"success": True, "data": {"agents": []}, "error": None}


@router.get("/categories")
async def get_categories():
    """Return agent categories."""
    return {
        "success": True,
        "data": [
            "productivity", "research", "coding", "writing",
            "data-analysis", "automation", "communication", "education", "other",
        ],
        "error": None,
    }


@router.get("/agents/{agent_id}")
async def get_hub_agent(agent_id: str):
    """Get agent detail from Vishva Hub."""
    hub = await _hub_url()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{hub}/api/agents/{agent_id}")
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"Hub unreachable: {exc}") from exc
