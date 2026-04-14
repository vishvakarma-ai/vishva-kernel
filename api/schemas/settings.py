"""Pydantic v2 schemas for kernel settings API models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class KernelSettings(BaseModel):
    default_provider: str = Field(default="openai", description="Default LLM provider.")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server URL.")
    hub_url: str = Field(default="https://api.vishvakarma.ai", description="Vishva Hub API URL.")
    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream_enabled: bool = Field(default=True)


class SettingsUpdateRequest(BaseModel):
    default_provider: str | None = None
    ollama_base_url: str | None = None
    hub_url: str | None = None
    default_temperature: float | None = None
    stream_enabled: bool | None = None


class ApiResponse(BaseModel):
    success: bool
    data: Any = None
    error: str | None = None
