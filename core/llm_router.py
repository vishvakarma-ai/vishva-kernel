"""
LLM Router

Routes LLM calls to the correct provider based on user configuration.
Supported providers: openai, anthropic, ollama, and any OpenAI-compatible API.

SECURITY: API keys are injected per-request and never stored anywhere.
The router receives the key as a function argument and discards it after
constructing the client object for that single request.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("vishva.llm_router")

# Provider identifiers
PROVIDER_OPENAI = "openai"
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_OLLAMA = "ollama"
PROVIDER_COMPATIBLE = "openai-compatible"


class LLMRouter:
    """
    Selects and instantiates the correct LangChain LLM client.

    Usage:
        router = LLMRouter()
        llm = router.get_llm(
            provider="openai",
            model="gpt-4o",
            api_key="sk-...",
            streaming=True,
        )
    """

    def get_llm(
        self,
        provider: str,
        model: str,
        api_key: str,
        streaming: bool = True,
        base_url: str | None = None,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> Any:
        """
        Return a LangChain chat model configured for the given provider.

        Args:
            provider: One of openai / anthropic / ollama / openai-compatible.
            model: Model identifier string.
            api_key: Provider API key. Not stored after this call returns.
            streaming: Whether to enable streaming mode.
            base_url: Custom base URL (required for openai-compatible and ollama).
            temperature: Sampling temperature.

        Returns:
            A LangChain BaseChatModel instance ready for use.
        """
        provider = provider.lower().strip()

        if provider == PROVIDER_OPENAI:
            return self._openai(model, api_key, streaming, temperature, **kwargs)
        elif provider == PROVIDER_ANTHROPIC:
            return self._anthropic(model, api_key, streaming, temperature, **kwargs)
        elif provider == PROVIDER_OLLAMA:
            return self._ollama(model, streaming, base_url, temperature, **kwargs)
        elif provider == PROVIDER_COMPATIBLE:
            return self._openai_compatible(model, api_key, base_url, streaming, temperature, **kwargs)
        else:
            logger.warning("Unknown provider '%s'; defaulting to OpenAI.", provider)
            return self._openai(model, api_key, streaming, temperature, **kwargs)

    def _openai(
        self,
        model: str,
        api_key: str,
        streaming: bool,
        temperature: float,
        **kwargs: Any,
    ) -> Any:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            streaming=streaming,
            temperature=temperature,
            **kwargs,
        )

    def _anthropic(
        self,
        model: str,
        api_key: str,
        streaming: bool,
        temperature: float,
        **kwargs: Any,
    ) -> Any:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=api_key,
            streaming=streaming,
            temperature=temperature,
            **kwargs,
        )

    def _ollama(
        self,
        model: str,
        streaming: bool,
        base_url: str | None,
        temperature: float,
        **kwargs: Any,
    ) -> Any:
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=base_url or "http://localhost:11434",
            temperature=temperature,
            **kwargs,
        )

    def _openai_compatible(
        self,
        model: str,
        api_key: str,
        base_url: str | None,
        streaming: bool,
        temperature: float,
        **kwargs: Any,
    ) -> Any:
        from langchain_openai import ChatOpenAI

        if not base_url:
            raise ValueError("base_url is required for openai-compatible provider.")

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            streaming=streaming,
            temperature=temperature,
            **kwargs,
        )

    def detect_provider(self, model: str) -> str:
        """
        Attempt to infer the provider from the model identifier string.

        Returns one of the PROVIDER_* constants.
        """
        model_lower = model.lower()
        if model_lower.startswith("gpt-") or model_lower.startswith("o1") or model_lower.startswith("o3"):
            return PROVIDER_OPENAI
        if model_lower.startswith("claude-"):
            return PROVIDER_ANTHROPIC
        if ":" in model_lower or model_lower in ("llama3", "mistral", "phi3", "gemma"):
            return PROVIDER_OLLAMA
        return PROVIDER_OPENAI  # Safe default
