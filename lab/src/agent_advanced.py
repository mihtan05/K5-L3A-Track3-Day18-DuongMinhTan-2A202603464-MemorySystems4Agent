from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    LIVE_SYSTEM,
    CompactMemoryManager,
    UserProfileStore,
    answer_offline,
    call_model,
    context_tokens,
    estimate_tokens,
    is_request,
    sum_thread,
    thread_key,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: nhớ trong thread, hồ sơ bền vững và compact memory.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        self.provider_input_tokens = 0  # live: token thật do provider báo, để đối chiếu ước lượng
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent:
            return self._run_turn(user_id, thread_id, message, "live")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum_thread(self.thread_tokens, thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum_thread(self.thread_prompt_tokens, thread_id)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        counts = {key: self.compact_memory.compaction_count(key) for key in self.compact_memory.state}
        return sum_thread(counts, thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._run_turn(user_id, thread_id, message, "offline")

    def _run_turn(self, user_id: str, thread_id: str, message: str, mode: str) -> dict[str, Any]:
        key = thread_key(user_id, thread_id)
        self.profile_store.remember(user_id, message, self.config.confidence_threshold)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        if mode == "live":
            prompt_tokens += estimate_tokens(LIVE_SYSTEM)
            try:
                response = self._live_response(user_id, thread_id)
            except Exception:
                # Gọi lỗi: không để lại lượt dở dang khi người dùng thử lại.
                self.compact_memory.context(key)["messages"].pop()
                raise
        else:
            response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _live_response(self, user_id: str, thread_id: str) -> str:
        context = self.compact_memory.context(thread_key(user_id, thread_id))
        system = (
            f"{LIVE_SYSTEM}\n\n<ho_so>\n{self.profile_store.read_text(user_id)}\n</ho_so>"
            f"\n<tom_tat>\n{context['summary']}\n</tom_tat>"
        )
        response, used = call_model(self.langchain_agent, system, context["messages"])
        self.provider_input_tokens += used
        return response

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Profile + summary + recent; message hiện tại đã nằm trong recent nên chỉ tính một lần."""

        context = self.compact_memory.context(thread_key(user_id, thread_id))
        return estimate_tokens(self.profile_store.read_text(user_id)) + context_tokens(context)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        context = self.compact_memory.context(thread_key(user_id, thread_id))
        notes = context["summary"].splitlines() + [
            m["content"]
            for m in context["messages"][:-1]
            if m["role"] == "user" and not is_request(m["content"])
        ]
        return answer_offline(message, self.profile_store.facts(user_id), notes)

    def _maybe_build_langchain_agent(self):
        """Live mode: chat model theo provider trong config.

        Đọc/ghi User.md và compact vẫn do code CP1 làm (không giao cho tool của model), nên so với
        offline chỉ khác bước sinh câu trả lời.
        """

        return build_chat_model(self.config.model)
