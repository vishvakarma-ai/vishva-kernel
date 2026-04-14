"""
Vishva Kernel Orchestrator

The main orchestrator that wires together all subsystems:
- Agent loader (reads .vk packages)
- LLM router (selects the correct provider)
- Memory manager (persists conversation history)
- Package manager (install/update/remove agents)

Exposes a singleton `kernel` instance used throughout the application.
"""

from __future__ import annotations

import logging
from pathlib import Path

from core.agent_loader import AgentLoader
from core.llm_router import LLMRouter
from core.memory_manager import MemoryManager
from core.package_manager import PackageManager

logger = logging.getLogger("vishva.kernel")

AGENTS_DIR = Path(__file__).parent.parent / "agents"


class VishvaKernel:
    """
    Central orchestrator for the Vishva Kernel.

    Manages the lifecycle of all subsystems and provides a unified
    interface for the API routes.
    """

    def __init__(self) -> None:
        self.agents_dir = AGENTS_DIR
        self.agent_loader = AgentLoader(agents_dir=self.agents_dir)
        self.llm_router = LLMRouter()
        self.memory_manager = MemoryManager()
        self.package_manager = PackageManager(agents_dir=self.agents_dir)
        self._started = False

    async def startup(self) -> None:
        """Initialize all subsystems. Called once on server startup."""
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        await self.agent_loader.load_all()
        logger.info(
            "Kernel started. Loaded %d agent(s).",
            len(self.agent_loader.loaded_agents),
        )
        self._started = True

    async def shutdown(self) -> None:
        """Clean up resources on server shutdown."""
        self._started = False
        logger.info("Kernel shutdown complete.")

    async def status(self) -> dict:
        """Return a dict summarising kernel state."""
        return {
            "started": self._started,
            "agents_loaded": len(self.agent_loader.loaded_agents),
            "agents_dir": str(self.agents_dir),
        }


# Module-level singleton — imported by all route modules
kernel = VishvaKernel()
