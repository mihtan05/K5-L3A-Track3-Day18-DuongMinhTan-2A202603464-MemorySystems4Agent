from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    LIVE_SYSTEM,
    answer_offline,
    apply_message,
    call_model,
    estimate_tokens,
    is_request,
    sum_thread,
    thread_key,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ nhớ trong một thread.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.provider_input_tokens = 0  # live: token thật do provider báo, để đối chiếu ước lượng
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = thread_key(user_id, thread_id)
        return self._reply_live(key, message) if self.langchain_agent else self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        return sum_thread({key: s.token_usage for key, s in self.sessions.items()}, thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum_thread({key: s.prompt_tokens_processed for key, s in self.sessions.items()}, thread_id)

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._add_user_message(thread_id, message)
        texts = [m["content"] for m in session.messages if m["role"] == "user"]
        facts: dict[str, str] = {}
        for text in texts:
            facts = apply_message(facts, text)
        notes = [text for text in texts[:-1] if not is_request(text)]
        response = answer_offline(message, facts, notes)
        return self._finish_turn(session, message, response, "offline")

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._add_user_message(thread_id, message)
        try:
            response, used = call_model(self.langchain_agent, LIVE_SYSTEM, session.messages)
        except Exception:
            session.messages.pop()  # gọi lỗi: không để lại lượt dở dang khi người dùng thử lại
            raise
        self.provider_input_tokens += used
        return self._finish_turn(session, message, response, "live")

    def _add_user_message(self, thread_id: str, message: str) -> SessionState:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        return session

    def _finish_turn(self, session: SessionState, message: str, response: str, mode: str) -> dict[str, Any]:
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        if mode == "live":
            prompt_tokens += estimate_tokens(LIVE_SYSTEM)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _maybe_build_langchain_agent(self):
        """Live mode: chat model theo provider trong config; lịch sử do SessionState giữ."""

        return build_chat_model(self.config.model)
