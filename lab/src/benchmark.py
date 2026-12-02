from __future__ import annotations

import json
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UNKNOWN, estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _hit_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    return sum(_normalize(item) in _normalize(answer) for item in expected) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """Đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có (hoặc expected rỗng) = 0."""

    ratio = _hit_ratio(answer, expected)
    return 1.0 if ratio == 1 else 0.5 if ratio > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """0–5 = 4 × tỉ lệ chuỗi kỳ vọng có mặt + 1 nếu gọn (≤80 token) và không từ chối; không trúng chuỗi nào = 0."""

    ratio = _hit_ratio(answer, expected)
    concise = estimate_tokens(answer) <= 80 and UNKNOWN not in answer
    return 4 * ratio + (1 if concise else 0) if ratio else 0.0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Mỗi conversation: train một thread, rồi mỗi câu recall một thread mới; tính mọi thread."""

    users = {c["user_id"] for c in conversations}
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []
    for index, conversation in enumerate(conversations):
        user = conversation["user_id"]
        train_thread = f"{index}-{conversation['id']}-train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user, train_thread, turn)
        for number, item in enumerate(conversation["recall_questions"]):
            recall_thread = f"{index}-{conversation['id']}-recall-{number}"
            threads.append(recall_thread)
            answer = agent.reply(user, recall_thread, item["question"])["response"]
            recalls.append(recall_points(answer, item["expected_contains"]))
            qualities.append(heuristic_quality(answer, item["expected_contains"]))
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=sum(recalls) / len(recalls) if recalls else 0.0,
        response_quality=sum(qualities) / len(qualities) if qualities else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) for user in users) - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github", disable_numparse=True)


def main(live: bool = False) -> None:
    """Chạy Standard và Long-Context Stress, mỗi agent mỗi suite một state tạm sạch.

    `--live` (bonus) chạy thêm cả hai agent với LLM cấu hình qua `LLM_PROVIDER`/`LLM_MODEL`.
    """

    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(Path(__file__).resolve().parents[2])
    if live and not config.live_mode:
        raise SystemExit("--live cần LLM_PROVIDER (kèm credentials) và LAB_FORCE_OFFLINE tắt.")
    if live:
        print(f"Live: {config.model.provider} / {config.model.model_name}\n")
    suites = {"Standard": "conversations.json", "Long-Context Stress": "advanced_long_context.json"}
    agents = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))
    runs = [(name, cls, True) for name, cls in agents]
    if live:
        runs += [(f"{name} (live)", cls, False) for name, cls in agents]
    for title, filename in suites.items():
        conversations = load_conversations(config.data_dir / filename)
        rows, notes = [], []
        for name, agent_class, offline in runs:
            with tempfile.TemporaryDirectory() as tmp:
                agent = agent_class(replace(config, state_dir=Path(tmp)), force_offline=offline)
                started = time.perf_counter()
                rows.append(run_agent_benchmark(name, agent, conversations, config))
                if not offline:
                    seconds = time.perf_counter() - started
                    notes.append(f"{name}: provider input tokens = {agent.provider_input_tokens}, {seconds:.0f}s")
        print("\n".join([f"## {title}\n", format_rows(rows), *notes, ""]), flush=True)


if __name__ == "__main__":
    main(live="--live" in sys.argv[1:])
