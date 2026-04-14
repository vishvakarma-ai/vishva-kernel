"""
Memory Manager

Manages conversation history for agents with memory enabled.
Supports two persistence modes:

  - conversation: In-session only. Stored in-process, cleared when the session ends.
  - persistent:   Stored to SQLite across sessions, keyed by (agent_id, session_id).

The manager respects the max_tokens limit defined in the agent manifest by
dropping the oldest messages when the token budget is exceeded.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

logger = logging.getLogger("vishva.memory_manager")

# Rough estimate: 1 token ≈ 4 characters (GPT tokenizer approximation)
_CHARS_PER_TOKEN = 4


class MemoryManager:
    """
    Manages agent conversation memory.

    Conversation-type memory is held in-process in `_session_store`.
    Persistent memory is read from / written to the SQLite database.
    """

    def __init__(self) -> None:
        # In-process store for conversation-type memory:
        # { (agent_id, session_id): [{"role": str, "content": str}, ...] }
        self._session_store: dict[tuple[str, str], list[dict]] = defaultdict(list)

    async def get_history(
        self,
        agent_id: str,
        session_id: str,
    ) -> list[dict]:
        """
        Return message history for an agent+session pair.

        First checks persistent SQLite storage; falls back to in-process store.
        """
        from db.local import get_memory_messages

        db_messages = await get_memory_messages(agent_id, session_id)
        if db_messages:
            return db_messages

        return list(self._session_store[(agent_id, session_id)])

    async def save_exchange(
        self,
        agent_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
        max_tokens: int = 2000,
    ) -> None:
        """
        Append a user/assistant exchange to memory and trim to the token budget.

        Args:
            agent_id: Agent identifier.
            session_id: Session identifier.
            user_message: The user's input.
            assistant_message: The agent's response.
            max_tokens: Maximum tokens to retain (rough estimate).
        """
        from db.local import append_memory_message

        await append_memory_message(agent_id, session_id, "user", user_message)
        await append_memory_message(agent_id, session_id, "assistant", assistant_message)

        # Trim excess messages from the in-process cache
        key = (agent_id, session_id)
        self._session_store[key].extend([
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ])
        self._trim(key, max_tokens)

    async def clear_session(self, agent_id: str, session_id: str) -> None:
        """Clear in-process memory for a session."""
        key = (agent_id, session_id)
        if key in self._session_store:
            del self._session_store[key]
        logger.debug("Cleared session memory: agent=%s session=%s", agent_id, session_id)

    def _trim(self, key: tuple[str, str], max_tokens: int) -> None:
        """Remove the oldest messages until the total is within the token budget."""
        messages = self._session_store[key]
        max_chars = max_tokens * _CHARS_PER_TOKEN

        while messages:
            total_chars = sum(len(m["content"]) for m in messages)
            if total_chars <= max_chars:
                break
            # Always remove in pairs to maintain user/assistant balance
            if len(messages) >= 2:
                messages.pop(0)
                messages.pop(0)
            else:
                messages.pop(0)
