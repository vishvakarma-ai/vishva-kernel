"""Pydantic v2 schemas for agent-related API models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class RuntimeInfo(BaseModel):
    preferred_model: str
    min_model: str = "gpt-3.5-turbo"
    supports_ollama: bool = False
    supports_local: bool = False
    context_window: int = 4096
    streaming: bool = True


class AgentManifest(BaseModel):
    name: str
    version: str
    description: str
    author: str
    license: str = "MIT"
    runtime: RuntimeInfo
    tools: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    entrypoint: str = "agent.py"
    dependencies: list[str] = Field(default_factory=list)


class AgentSummary(BaseModel):
    id: str
    name: str
    version: str
    description: str
    author: str
    manifest: AgentManifest


class InstallRequest(BaseModel):
    agent_name: str = Field(..., description="Agent name to install from Vishva Hub")
    version: str = Field(default="latest", description="Version to install")


class ApiResponse(BaseModel):
    success: bool
    data: Any = None
    error: str | None = None
