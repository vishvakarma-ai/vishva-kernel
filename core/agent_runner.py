"""
Agent Runner

Executes .vk agents and streams their output token by token.

Supports two agent interface types (auto-detected):
  1. LangGraph StateGraph — detected by `graph` attribute on the module
  2. Async generator `run()` function — detected by `run` coroutine on the module

The runner injects the API key, model, and memory context per-request.
API keys are NEVER stored; they live only in the scope of a single run call.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any, AsyncGenerator

from core.agent_loader import LoadedAgent
from core.llm_router import LLMRouter
from core.memory_manager import MemoryManager
from db.local import RunStatus, save_run, update_run_status

logger = logging.getLogger("vishva.agent_runner")


class AgentRunner:
    """
    Executes a loaded agent and streams string tokens as an async generator.

    Usage:
        runner = AgentRunner(llm_router, memory_manager)
        async for token in runner.run(agent, input_text, api_key, provider):
            print(token, end="", flush=True)
    """

    def __init__(self, llm_router: LLMRouter, memory_manager: MemoryManager) -> None:
        self.llm_router = llm_router
        self.memory_manager = memory_manager

    async def run(
        self,
        agent: LoadedAgent,
        input_text: str,
        api_key: str,
        provider: str = "openai",
        model_override: str | None = None,
        session_id: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Execute an agent and yield output tokens.

        Args:
            agent: The loaded agent to run.
            input_text: User's input prompt.
            api_key: LLM provider API key (not stored after this call).
            provider: LLM provider name (openai / anthropic / ollama).
            model_override: Override the agent's preferred model.
            session_id: Optional session ID for memory continuity.

        Yields:
            String tokens as they are produced by the agent.
        """
        run_id = str(uuid.uuid4())
        session_id = session_id or str(uuid.uuid4())
        started_at = datetime.now(UTC)

        # Determine the model to use
        runtime = agent.manifest.get("runtime", {})
        model = model_override or runtime.get("preferred_model", "gpt-4o")

        # Build kernel config passed into the agent
        memory_config: dict[str, Any] = {}
        if agent.manifest.get("memory", {}).get("enabled"):
            history = await self.memory_manager.get_history(agent.agent_id, session_id)
            memory_config = {"messages": history}

        config: dict[str, Any] = {
            "run_id": run_id,
            "session_id": session_id,
            "model": model,
            "provider": provider,
            "memory": memory_config,
        }

        # Persist run record (status: running)
        await save_run(
            run_id=run_id,
            agent_id=agent.agent_id,
            session_id=session_id,
            input_text=input_text,
            status=RunStatus.RUNNING,
            started_at=started_at,
        )

        full_output: list[str] = []
        try:
            async for token in self._dispatch(agent, input_text, api_key, model, provider, config):
                full_output.append(token)
                yield token

            output_text = "".join(full_output)
            await update_run_status(run_id, RunStatus.COMPLETED, output_text=output_text)

            # Persist to memory if enabled
            if agent.manifest.get("memory", {}).get("enabled"):
                await self.memory_manager.save_exchange(
                    agent_id=agent.agent_id,
                    session_id=session_id,
                    user_message=input_text,
                    assistant_message=output_text,
                    max_tokens=agent.manifest.get("memory", {}).get("max_tokens", 2000),
                )

        except Exception as exc:
            logger.error("Agent '%s' run failed: %s", agent.agent_id, exc)
            await update_run_status(run_id, RunStatus.FAILED, error=str(exc))
            yield f"\n\n[Error: {exc}]"

    async def _dispatch(
        self,
        agent: LoadedAgent,
        input_text: str,
        api_key: str,
        model: str,
        provider: str,
        config: dict,
    ) -> AsyncGenerator[str, None]:
        """
        Detect agent interface type and dispatch to the correct executor.

        Priority:
          1. module.graph (LangGraph StateGraph)
          2. module.run (async generator function)
        """
        module = agent.module
        if module is None:
            raise RuntimeError(f"Agent '{agent.agent_id}' has no loaded module.")

        # LangGraph graph interface
        if hasattr(module, "graph") and module.graph is not None:
            return self._run_langgraph(module.graph, input_text, api_key, model, provider, config)

        # Fallback: check if graph needs to be built (e.g. factory pattern)
        if hasattr(module, "_build_graph"):
            graph = module._build_graph(api_key=api_key, model=model)
            return self._run_langgraph(graph, input_text, api_key, model, provider, config)

        # Async run() function interface
        if hasattr(module, "run") and asyncio.iscoroutinefunction(module.run):
            return module.run(
                input=input_text,
                api_key=api_key,
                model=model,
                config=config,
            )

        raise RuntimeError(
            f"Agent '{agent.agent_id}' entrypoint must expose `graph` or async `run()`. "
            "Neither was found."
        )

    async def _run_langgraph(
        self,
        graph: Any,
        input_text: str,
        api_key: str,
        model: str,
        provider: str,
        config: dict,
    ) -> AsyncGenerator[str, None]:
        """Stream tokens from a LangGraph StateGraph."""
        from langchain_core.messages import HumanMessage

        initial_state = {"messages": [HumanMessage(content=input_text)]}
        run_config = {"configurable": {"api_key": api_key, "model": model}}

        async for event in graph.astream_events(initial_state, config=run_config, version="v2"):
            kind = event.get("event")
            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield chunk.content
