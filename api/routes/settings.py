"""
Settings API Routes

Manage kernel configuration (LLM provider defaults, Ollama URL, Hub URL).

NOTE: API keys are NEVER stored here. They are managed exclusively in the
browser's localStorage and passed per-request via X-LLM-API-Key header.

GET  /api/settings   — Get current kernel settings
POST /api/settings   — Update kernel settings
"""

from __future__ import annotations

import logging

from fastapi import APIRouter

from api.schemas.settings import ApiResponse, SettingsUpdateRequest
from db.local import get_settings, upsert_setting

logger = logging.getLogger("vishva.routes.settings")
router = APIRouter()


@router.get("", response_model=ApiResponse)
async def get_kernel_settings():
    """Return the current kernel settings."""
    settings = await get_settings()
    return {"success": True, "data": settings, "error": None}


@router.post("", response_model=ApiResponse)
async def update_settings(body: SettingsUpdateRequest):
    """
    Update kernel settings.

    Only non-null fields in the request body are updated.
    API keys must NEVER be sent to this endpoint.
    """
    updated: dict = {}

    field_map = {
        "default_provider": body.default_provider,
        "ollama_base_url": body.ollama_base_url,
        "hub_url": body.hub_url,
        "default_temperature": body.default_temperature,
        "stream_enabled": body.stream_enabled,
    }

    for key, value in field_map.items():
        if value is not None:
            await upsert_setting(key, str(value))
            updated[key] = value

    return {"success": True, "data": updated, "error": None}
