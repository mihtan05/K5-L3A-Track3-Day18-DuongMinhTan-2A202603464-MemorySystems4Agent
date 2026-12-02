from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, apply_message, estimate_tokens


def make_config(tmp_path: Path):
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=60,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(make_config(tmp_path).state_dir / "profiles")
    assert store.read_text("ha") == "" and store.file_size("ha") == 0

    path = store.write_text("ha", "# User\r\ntrà, trà\n")
    assert path.read_bytes() == "# User\r\ntrà, trà\n".encode("utf-8")
    assert store.edit_text("ha", "trà", "cà phê") is True
    assert store.read_text("ha") == "# User\r\ncà phê, trà\n"
    assert store.edit_text("ha", "nước cam", "x") is False
    assert store.edit_text("ha", "", "x") is False
    assert store.read_text("ha") == "# User\r\ncà phê, trà\n"


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t", "user", "Mình tên là Thu Hà.")
    assert manager.compaction_count("t") == 0

    texts = [f"Đoạn {i}: " + "nội dung dài cần được nén lại. " * 10 for i in range(8)]
    for text in texts:
        manager.append("t", "user", text)
    context = manager.context("t")
    assert context["compactions"] == manager.compaction_count("t") > 1
    assert [m["content"] for m in context["messages"]] == texts[-2:]
    assert "Thu Hà" in context["summary"]  # còn sau nhiều lần nén
    assert estimate_tokens(context["summary"]) < sum(estimate_tokens(t) for t in texts[:-2]) / 2
    assert manager.compaction_count("khác") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    question = "Mình tên gì và đang ở đâu?"
    fact = "Mình tên là Thu Hà, hiện ở Quảng Ngãi."

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("ha", "t1", fact)
    assert "Thu Hà" in baseline.reply("ha", "t1", question)["response"]
    assert "Thu Hà" not in baseline.reply("ha", "t2", question)["response"]
    assert not list(config.state_dir.rglob("User.md"))

    AdvancedAgent(config, force_offline=True).reply("ha", "t1", fact)
    answer = AdvancedAgent(config, force_offline=True).reply("ha", "t2", question)["response"]
    assert "Thu Hà" in answer and "Quảng Ngãi" in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agents = [cls(config, force_offline=True) for cls in (BaselineAgent, AdvancedAgent)]
    for i in range(20):
        for agent in agents:
            agent.reply("ha", "dài", f"Lượt {i}: " + "bối cảnh dự án rất dài. " * 12)
    baseline, advanced = agents
    assert advanced.compaction_count("dài") > 0 and baseline.compaction_count("dài") == 0
    assert 0 < advanced.prompt_token_usage("dài") < baseline.prompt_token_usage("dài") / 2


# --- Ca ngoài dataset ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "messages,expected",
    [
        (["Mình làm kế toán.", "Mình nghỉ kế toán rồi, giờ chuyển sang làm data analyst."], {"profession": "data analyst"}),
        (["Mình đang sống ở Cần Thơ.", "Mình vừa dọn nhà từ Cần Thơ ra Hải Phòng."], {"location": "Hải Phòng"}),
        (["Đồ uống mình thích không phải cà phê mà là trà sen."], {"favorite_drink": "trà sen"}),
        (["Mình ở Huế.", "Mình không còn ở Huế nữa."], {}),
        (["Mình ở Huế.", "Mình không còn ở Vinh nữa."], {"location": "Huế"}),
        (["Mình thích Rust và Go.", "Mình không còn thích Go nữa."], {"interests": "Rust"}),
        (["Mình làm developer. Mình chuyển sang làm ca sĩ. Đùa thôi!"], {"profession": "developer"}),
        (["Mình ở Huế.", "Mình đang ở Hà Nội công tác ba ngày.", "Bạn mình sống ở Đà Nẵng."], {"location": "Huế"}),
        (["Mình ở Huế.", "Trước đây mình sống ở Vinh.", "Mình ước được sống ở Tokyo."], {"location": "Huế"}),
        (["Mình sống ở Vinh phải không", "Mình có ở Seoul không?"], {}),
        (["Mình làm backend engineer cho startup AI."], {"profession": "backend engineer"}),  # "AI" không phải "ai"
        (["Hãy trả lời chi tiết.", "Từ giờ hãy trả lời ngắn gọn."], {"response_style": "ngắn gọn"}),
    ],
)
def test_corrections_and_noise_outside_dataset(messages, expected) -> None:
    facts: dict[str, str] = {}
    for message in messages:
        facts = apply_message(facts, message)
    assert facts == expected


def test_similar_user_ids_and_shared_thread_id_stay_separate(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir)
    ids = ["a/b", "a_b", "a\\b", "A_B", "a.b", "con", "CON", ""]
    assert len({str(store.path_for(i)).casefold() for i in ids}) == len(ids)

    for cls in (BaselineAgent, AdvancedAgent):
        agent = cls(config, force_offline=True)
        agent.reply("ha", "chung", "Mình tên là Thu Hà. Dự án Sao Mai dùng Kafka.")
        answer = agent.reply("binh", "chung", "Dự án Sao Mai dùng Kafka đúng chứ, và mình tên gì?")["response"]
        assert "Thu Hà" not in answer
        assert "Theo ngữ cảnh" not in agent.reply("binh", "chung", "Dự án Sao Mai ra sao?")["response"]


def test_current_message_counted_once_and_free_text_kept(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.profile_store.write_text("ha", "# Ghi chú tay\nGiữ nguyên dòng này.\n")
    agent.reply("ha", "t", "Mình ở Huế.")
    profile = agent.profile_store.read_text("ha")
    assert "Giữ nguyên dòng này." in profile and "- Nơi ở hiện tại: Huế" in profile
    assert agent.prompt_token_usage("t") == estimate_tokens(profile) + estimate_tokens("Mình ở Huế.")
