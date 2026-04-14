"""Pydantic v2 schemas for agent run / execution API models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    input: str = Field(..., description="User's input / prompt for the agent.")
    provider: str = Field(default="openai", description="LLM provider: openai / anthropic / ollama / openai-compatible")
    model_override: str | None = Field(default=None, description="Override the agent's preferred model.")
    session_id: str | None = Field(default=None, description="Session ID for memory continuity.")
    base_url: str | None = Field(default=None, description="Custom base URL for openai-compatible providers.")


class RunRecord(BaseModel):
    run_id: str
    agent_id: str
    session_id: str
    input_text: str
    output_text: str | None = None
    status: str
    error: str | None = None
    started_at: datetime
    completed_at: datetime | None = None
    duration_ms: int | None = None


class ApiResponse(BaseModel):
    success: bool
    data: Any = None
    error: str | None = None
