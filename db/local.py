"""
Local SQLite Database

Manages the kernel's local SQLite database using SQLAlchemy (async) + aiosqlite.

Tables:
  - agents   — Metadata for installed agents (mirrors the manifest)
  - runs     — Execution history (input, output, status, timing)
  - memory   — Persistent conversation memory keyed by (agent_id, session_id)
  - settings — Key-value store for kernel configuration
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from sqlalchemy import Column, DateTime, Integer, String, Text, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

logger = logging.getLogger("vishva.db")

DB_PATH = Path(__file__).parent.parent / "vishva_local.db"
DATABASE_URL = f"sqlite+aiosqlite:///{DB_PATH}"

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class RunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------


class AgentRecord(Base):
    __tablename__ = "agents"

    id = Column(String, primary_key=True)  # agent name
    name = Column(String, nullable=False)
    version = Column(String, nullable=False)
    description = Column(Text, default="")
    author = Column(String, default="")
    manifest_json = Column(Text, default="{}")
    installed_at = Column(DateTime, default=lambda: datetime.now(UTC))


class RunRecord(Base):
    __tablename__ = "runs"

    run_id = Column(String, primary_key=True)
    agent_id = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=False, index=True)
    input_text = Column(Text, default="")
    output_text = Column(Text, default="")
    status = Column(String, default=RunStatus.RUNNING)
    error = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=False)
    completed_at = Column(DateTime, nullable=True)


class MemoryRecord(Base):
    __tablename__ = "memory"

    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_id = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=False, index=True)
    role = Column(String, nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class SettingRecord(Base):
    __tablename__ = "settings"

    key = Column(String, primary_key=True)
    value = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC))


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


async def init_db() -> None:
    """Create all tables if they don't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("SQLite database initialized at %s", DB_PATH)


# ---------------------------------------------------------------------------
# Run CRUD
# ---------------------------------------------------------------------------


async def save_run(
    run_id: str,
    agent_id: str,
    session_id: str,
    input_text: str,
    status: RunStatus,
    started_at: datetime,
) -> None:
    async with AsyncSessionLocal() as session:
        record = RunRecord(
            run_id=run_id,
            agent_id=agent_id,
            session_id=session_id,
            input_text=input_text,
            status=status.value,
            started_at=started_at,
        )
        session.add(record)
        await session.commit()


async def update_run_status(
    run_id: str,
    status: RunStatus,
    output_text: str = "",
    error: str | None = None,
) -> None:
    async with AsyncSessionLocal() as session:
        stmt = (
            update(RunRecord)
            .where(RunRecord.run_id == run_id)
            .values(
                status=status.value,
                output_text=output_text,
                error=error,
                completed_at=datetime.now(UTC),
            )
        )
        await session.execute(stmt)
        await session.commit()


async def get_run(run_id: str) -> dict | None:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RunRecord).where(RunRecord.run_id == run_id))
        record = result.scalar_one_or_none()
        return _run_to_dict(record) if record else None


async def get_runs(
    agent_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    async with AsyncSessionLocal() as session:
        stmt = select(RunRecord).order_by(RunRecord.started_at.desc()).limit(limit).offset(offset)
        if agent_id:
            stmt = stmt.where(RunRecord.agent_id == agent_id)
        result = await session.execute(stmt)
        return [_run_to_dict(r) for r in result.scalars().all()]


async def delete_run(run_id: str) -> bool:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(RunRecord).where(RunRecord.run_id == run_id))
        record = result.scalar_one_or_none()
        if not record:
            return False
        await session.execute(delete(RunRecord).where(RunRecord.run_id == run_id))
        await session.commit()
        return True


def _run_to_dict(r: RunRecord) -> dict:
    return {
        "run_id": r.run_id,
        "agent_id": r.agent_id,
        "session_id": r.session_id,
        "input_text": r.input_text,
        "output_text": r.output_text,
        "status": r.status,
        "error": r.error,
        "started_at": r.started_at.isoformat() if r.started_at else None,
        "completed_at": r.completed_at.isoformat() if r.completed_at else None,
    }


# ---------------------------------------------------------------------------
# Memory CRUD
# ---------------------------------------------------------------------------


async def get_memory_messages(agent_id: str, session_id: str) -> list[dict]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(MemoryRecord)
            .where(MemoryRecord.agent_id == agent_id, MemoryRecord.session_id == session_id)
            .order_by(MemoryRecord.created_at)
        )
        return [{"role": r.role, "content": r.content} for r in result.scalars().all()]


async def append_memory_message(
    agent_id: str,
    session_id: str,
    role: str,
    content: str,
) -> None:
    async with AsyncSessionLocal() as session:
        record = MemoryRecord(
            agent_id=agent_id,
            session_id=session_id,
            role=role,
            content=content,
        )
        session.add(record)
        await session.commit()


# ---------------------------------------------------------------------------
# Settings CRUD
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, str] = {
    "default_provider": "openai",
    "ollama_base_url": "http://localhost:11434",
    "hub_url": "https://api.vishvakarma.ai",
    "default_temperature": "0.7",
    "stream_enabled": "true",
}


async def get_settings() -> dict[str, Any]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(SettingRecord))
        stored = {r.key: r.value for r in result.scalars().all()}
    # Merge with defaults
    merged = dict(_DEFAULTS)
    merged.update(stored)
    return merged


async def upsert_setting(key: str, value: str) -> None:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(SettingRecord).where(SettingRecord.key == key))
        record = result.scalar_one_or_none()
        if record:
            record.value = value
            record.updated_at = datetime.now(UTC)
        else:
            session.add(SettingRecord(key=key, value=value))
        await session.commit()
