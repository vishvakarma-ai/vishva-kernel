"""
Package Manager

Handles installation, updating, and removal of .vk agent packages.
Packages can be installed from:
  - The Vishva Hub (cloud marketplace)
  - A local .vk tarball file path
  - A Git repository URL

Installation extracts the tarball into the agents/ directory and runs
any pip dependencies declared in the manifest.
"""

from __future__ import annotations

import asyncio
import io
import logging
import shutil
import tarfile
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx
import yaml

logger = logging.getLogger("vishva.package_manager")

# Default Vishva Hub API base URL
VISHVA_HUB_URL = "https://api.vishvakarma.ai"


class InstallProgress:
    """Represents a progress event during agent installation."""

    def __init__(self, stage: str, message: str, percent: int = 0) -> None:
        self.stage = stage
        self.message = message
        self.percent = percent

    def to_dict(self) -> dict:
        return {"stage": self.stage, "message": self.message, "percent": self.percent}


class PackageManager:
    """
    Manages the lifecycle of .vk agent packages.

    Agents are installed as subdirectories in agents_dir/.
    Each subdirectory contains agent.vk.yaml and agent.py.
    """

    def __init__(self, agents_dir: Path, hub_url: str = VISHVA_HUB_URL) -> None:
        self.agents_dir = agents_dir
        self.hub_url = hub_url

    async def install_from_hub(
        self,
        agent_name: str,
        version: str = "latest",
    ) -> AsyncGenerator[InstallProgress, None]:
        """
        Download and install an agent from Vishva Hub.

        Yields InstallProgress events for real-time UI feedback.
        """
        yield InstallProgress("fetch", f"Fetching '{agent_name}' from Vishva Hub...", 10)

        async with httpx.AsyncClient(timeout=60.0) as client:
            # Resolve version
            try:
                url = f"{self.hub_url}/api/agents/{agent_name}"
                if version != "latest":
                    url += f"?version={version}"
                resp = await client.get(url)
                resp.raise_for_status()
                agent_data = resp.json()["data"]
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Failed to fetch agent info: {exc}") from exc

            download_url = agent_data.get("download_url")
            if not download_url:
                raise RuntimeError(f"No download URL for agent '{agent_name}'")

            yield InstallProgress("download", f"Downloading package...", 30)

            try:
                pkg_resp = await client.get(download_url)
                pkg_resp.raise_for_status()
                pkg_bytes = pkg_resp.content
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Download failed: {exc}") from exc

        yield InstallProgress("extract", "Extracting package...", 60)
        await self._extract_package(agent_name, pkg_bytes)

        yield InstallProgress("deps", "Installing dependencies...", 80)
        await self._install_deps(agent_name)

        yield InstallProgress("done", f"Agent '{agent_name}' installed successfully.", 100)

    async def install_from_file(self, path: Path) -> AsyncGenerator[InstallProgress, None]:
        """Install an agent from a local .vk tarball file."""
        yield InstallProgress("read", f"Reading package '{path.name}'...", 20)

        with open(path, "rb") as f:
            pkg_bytes = f.read()

        # Peek at manifest to get the agent name
        agent_name = self._peek_name(pkg_bytes) or path.stem.split("-")[0]

        yield InstallProgress("extract", "Extracting package...", 60)
        await self._extract_package(agent_name, pkg_bytes)

        yield InstallProgress("deps", "Installing dependencies...", 80)
        await self._install_deps(agent_name)

        yield InstallProgress("done", f"Agent '{agent_name}' installed successfully.", 100)

    async def remove(self, agent_name: str) -> bool:
        """Remove an installed agent."""
        agent_dir = self.agents_dir / agent_name
        if not agent_dir.exists():
            return False
        shutil.rmtree(agent_dir)
        logger.info("Removed agent: %s", agent_name)
        return True

    async def update(self, agent_name: str) -> AsyncGenerator[InstallProgress, None]:
        """Remove and reinstall an agent (fetches latest from Hub)."""
        await self.remove(agent_name)
        async for progress in self.install_from_hub(agent_name, version="latest"):
            yield progress

    def list_installed(self) -> list[dict[str, Any]]:
        """Return a list of installed agent manifest dicts."""
        agents = []
        if not self.agents_dir.exists():
            return agents
        for agent_dir in sorted(self.agents_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            manifest_path = agent_dir / "agent.vk.yaml"
            if manifest_path.exists():
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = yaml.safe_load(f)
                agents.append({"id": agent_dir.name, **manifest})
        return agents

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _extract_package(self, agent_name: str, pkg_bytes: bytes) -> None:
        """Extract a .vk tarball into the agents directory."""
        dest = self.agents_dir / agent_name
        dest.mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._sync_extract, pkg_bytes, dest)

    @staticmethod
    def _sync_extract(pkg_bytes: bytes, dest: Path) -> None:
        """Synchronous tarball extraction (runs in thread pool)."""
        buf = io.BytesIO(pkg_bytes)
        with tarfile.open(fileobj=buf, mode="r:gz") as tar:
            for member in tar.getmembers():
                # Strip the top-level directory from paths
                parts = Path(member.name).parts
                if len(parts) > 1:
                    member.name = str(Path(*parts[1:]))
                elif len(parts) == 1 and member.isdir():
                    continue
                tar.extract(member, dest)

    async def _install_deps(self, agent_name: str) -> None:
        """Install pip dependencies declared in the agent manifest."""
        manifest_path = self.agents_dir / agent_name / "agent.vk.yaml"
        if not manifest_path.exists():
            return

        with open(manifest_path, encoding="utf-8") as f:
            manifest = yaml.safe_load(f)

        deps = manifest.get("dependencies", [])
        if not deps:
            return

        logger.info("Installing deps for '%s': %s", agent_name, deps)
        proc = await asyncio.create_subprocess_exec(
            "pip", "install", "--quiet", *deps,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            logger.warning("Dep install warning for '%s': %s", agent_name, stderr.decode())

    def _peek_name(self, pkg_bytes: bytes) -> str | None:
        """Try to read the agent name from the manifest inside the tarball."""
        try:
            buf = io.BytesIO(pkg_bytes)
            with tarfile.open(fileobj=buf, mode="r:gz") as tar:
                for member in tar.getmembers():
                    if member.name.endswith("agent.vk.yaml"):
                        f = tar.extractfile(member)
                        if f:
                            manifest = yaml.safe_load(f.read())
                            return manifest.get("name")
        except Exception:  # noqa: BLE001
            pass
        return None
