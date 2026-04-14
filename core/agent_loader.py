"""
Agent Loader

Discovers, parses, and validates .vk agent packages from the agents/ directory.
Each installed agent is a subdirectory containing agent.vk.yaml and agent.py.

The loader validates manifests against the Vishva Protocol JSON Schema before
accepting them into the loaded agent registry.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger("vishva.agent_loader")

# Path to the protocol schema (assumes vishva-protocol is sibling of vishva-kernel)
_SCHEMA_PATH = (
    Path(__file__).parent.parent.parent
    / "vishva-protocol"
    / "spec"
    / "v1.0"
    / "schema.json"
)


def _load_schema() -> dict | None:
    """Load the protocol JSON Schema if available."""
    if _SCHEMA_PATH.exists():
        with open(_SCHEMA_PATH, encoding="utf-8") as f:
            return json.load(f)
    logger.warning("Protocol schema not found at %s; skipping validation.", _SCHEMA_PATH)
    return None


class LoadedAgent:
    """Represents a successfully loaded and validated .vk agent."""

    def __init__(
        self,
        agent_id: str,
        manifest: dict[str, Any],
        agent_dir: Path,
        module: Any | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.manifest = manifest
        self.agent_dir = agent_dir
        self.module = module  # Imported Python module (may be None for lazy loading)

    @property
    def name(self) -> str:
        return self.manifest["name"]

    @property
    def version(self) -> str:
        return self.manifest["version"]

    @property
    def description(self) -> str:
        return self.manifest.get("description", "")

    @property
    def author(self) -> str:
        return self.manifest.get("author", "unknown")

    @property
    def entrypoint(self) -> Path:
        return self.agent_dir / self.manifest.get("entrypoint", "agent.py")

    def to_dict(self) -> dict:
        return {
            "id": self.agent_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "manifest": self.manifest,
        }


class AgentLoader:
    """
    Scans the agents/ directory, validates manifests, and imports agent modules.

    Agents are stored as subdirectories:
        agents/
          web-researcher/
            agent.vk.yaml
            agent.py
            ...
    """

    def __init__(self, agents_dir: Path) -> None:
        self.agents_dir = agents_dir
        self.loaded_agents: dict[str, LoadedAgent] = {}
        self._schema = _load_schema()

    async def load_all(self) -> None:
        """Scan agents_dir and load all valid agent packages."""
        if not self.agents_dir.exists():
            return

        for agent_dir in sorted(self.agents_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            manifest_path = agent_dir / "agent.vk.yaml"
            if not manifest_path.exists():
                manifest_path = agent_dir / "agent.vk.json"
            if not manifest_path.exists():
                logger.debug("Skipping %s: no agent.vk.yaml found.", agent_dir.name)
                continue
            try:
                await self.load_agent(agent_dir)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to load agent '%s': %s", agent_dir.name, exc)

    async def load_agent(self, agent_dir: Path) -> LoadedAgent:
        """Load a single agent from its directory."""
        manifest = self._parse_manifest(agent_dir)
        self._validate_manifest(manifest, agent_dir)

        agent_id = manifest["name"]
        module = self._import_module(agent_dir, manifest)

        loaded = LoadedAgent(
            agent_id=agent_id,
            manifest=manifest,
            agent_dir=agent_dir,
            module=module,
        )
        self.loaded_agents[agent_id] = loaded
        logger.info("Loaded agent: %s v%s", agent_id, manifest["version"])
        return loaded

    def get_agent(self, agent_id: str) -> LoadedAgent | None:
        """Return a loaded agent by ID, or None."""
        return self.loaded_agents.get(agent_id)

    def list_agents(self) -> list[LoadedAgent]:
        """Return all loaded agents."""
        return list(self.loaded_agents.values())

    async def unload_agent(self, agent_id: str) -> bool:
        """Unload an agent from the registry."""
        if agent_id in self.loaded_agents:
            del self.loaded_agents[agent_id]
            logger.info("Unloaded agent: %s", agent_id)
            return True
        return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_manifest(self, agent_dir: Path) -> dict:
        """Read and parse agent.vk.yaml from agent_dir."""
        for name in ("agent.vk.yaml", "agent.vk.yml", "agent.vk.json"):
            path = agent_dir / name
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    if name.endswith(".json"):
                        return json.load(f)
                    return yaml.safe_load(f)
        raise FileNotFoundError(f"No manifest found in {agent_dir}")

    def _validate_manifest(self, manifest: dict, agent_dir: Path) -> None:
        """Validate manifest against protocol schema if available."""
        if self._schema is None:
            return
        try:
            import jsonschema
            jsonschema.validate(manifest, self._schema)
        except jsonschema.ValidationError as exc:
            raise ValueError(
                f"Agent manifest in '{agent_dir}' failed schema validation: {exc.message}"
            ) from exc

    def _import_module(self, agent_dir: Path, manifest: dict) -> Any | None:
        """Dynamically import the agent's Python entrypoint module."""
        entrypoint = agent_dir / manifest.get("entrypoint", "agent.py")
        if not entrypoint.exists():
            logger.warning("Entrypoint '%s' not found; skipping module import.", entrypoint)
            return None

        module_name = f"vishva_agent_{manifest['name'].replace('-', '_')}"
        spec = importlib.util.spec_from_file_location(module_name, entrypoint)
        if spec is None or spec.loader is None:
            logger.warning("Could not create module spec for %s", entrypoint)
            return None

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            logger.error("Error importing agent module '%s': %s", module_name, exc)
            return None

        return module
