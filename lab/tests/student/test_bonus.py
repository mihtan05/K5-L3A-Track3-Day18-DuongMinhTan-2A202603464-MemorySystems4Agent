"""Bonus: B1 confidence threshold, B2 memory decay, B3 live mode (model giả, không gọi mạng)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent_advanced
import agent_baseline
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import LIVE_SYSTEM, UserProfileStore, apply_message, confidence, estimate_tokens

DAY = 86400


def config_for(tmp_path: Path, **changes):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state", **changes)


# --- B1 -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unsure",
    ["Có lẽ mình sống ở Vinh.", "Hình như giờ mình chuyển sang làm designer.", "Mình sống ở Vinh, nhưng không chắc."],
)
def test_low_confidence_does_not_overwrite(unsure) -> None:
    known = {"location": "Huế", "profession": "kế toán"}
    assert apply_message(known, unsure, min_confidence=0.7) == known
    assert apply_message(known, unsure, min_confidence=0.0) != known  # trước khi có ngưỡng


def test_high_confidence_is_written() -> None:
    assert apply_message({"location": "Huế"}, "Mình chuyển vào Cần Thơ sống rồi.") == {"location": "Cần Thơ"}


def test_confidence_tiers_and_config_reach_the_profile(tmp_path) -> None:
    assert confidence("Có lẽ mình ở Vinh") < confidence("Mình ở Vinh") < confidence("Mình sống ở Vinh")
    for threshold, expected in ((0.0, "Vinh"), (0.7, "Huế")):
        agent = AdvancedAgent(config_for(tmp_path / str(threshold), confidence_threshold=threshold), force_offline=True)
        agent.reply("ha", "t", "Mình sống ở Huế. Có lẽ mình sống ở Vinh.")
        assert agent.profile_store.facts("ha")["location"] == expected


def test_uncertain_retraction_keeps_fact() -> None:
    assert apply_message({"location": "Huế"}, "Có lẽ mình không còn ở Huế nữa.") == {"location": "Huế"}


# --- B2 -----------------------------------------------------------------------------------


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def test_decay_depends_on_time_and_frequency(tmp_path) -> None:
    clock = Clock()
    store = UserProfileStore(tmp_path, clock=clock)
    store.remember("ha", "Mình tên là Thu Hà. Mình thích Rust và Kafka.")
    for _ in range(3):
        store.remember("ha", "Mình vẫn thích Kafka.")
    clock.now = 59 * DAY
    store.remember("ha", "Chào bạn.")
    assert store.facts("ha")["interests"] == "Rust, Kafka"
    clock.now = 61 * DAY  # 1 lần nhắc: 0.5^(61/30) < 0.25; 4 lần nhắc: vẫn > 0.25
    store.remember("ha", "Chào bạn.")
    assert store.facts("ha") == {"name": "Thu Hà", "interests": "Kafka"}
    clock.now = 121 * DAY
    store.remember("ha", "Chào bạn.")
    assert store.facts("ha") == {"name": "Thu Hà"}  # fact định danh không decay


def test_mention_refreshes_and_survives_restart(tmp_path) -> None:
    clock = Clock()
    UserProfileStore(tmp_path, clock=clock).remember("ha", "Mình thích Rust.")
    clock.now = 50 * DAY
    UserProfileStore(tmp_path, clock=clock).remember("ha", "Mình vẫn thích Rust.")
    clock.now = 100 * DAY
    store = UserProfileStore(tmp_path, clock=clock)
    store.remember("ha", "Chào bạn.")
    assert store.facts("ha") == {"interests": "Rust"}


def test_without_decay_nothing_is_forgotten(tmp_path) -> None:
    clock = Clock()
    store = UserProfileStore(tmp_path, half_life_days=None, clock=clock)
    store.remember("ha", "Mình thích Rust.")
    clock.now = 1000 * DAY
    store.remember("ha", "Chào bạn.")
    assert store.facts("ha") == {"interests": "Rust"}


# --- B3 -----------------------------------------------------------------------------------


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.fail = False

    def invoke(self, messages):
        if self.fail:
            raise ConnectionError("provider lỗi")
        self.calls.append([dict(m) for m in messages])
        return SimpleNamespace(content="Trả lời từ model.", usage_metadata={"input_tokens": 7})


@pytest.fixture
def live(tmp_path, monkeypatch):
    model = FakeModel()
    for module in (agent_baseline, agent_advanced):
        monkeypatch.setattr(module, "build_chat_model", lambda config: model)
    return config_for(tmp_path, live_mode=True), model


def test_live_advanced_sends_profile_but_baseline_forgets(live) -> None:
    config, model = live
    for cls, remembers in ((AdvancedAgent, True), (BaselineAgent, False)):
        agent = cls(config)
        assert agent.reply("ha", "t1", "Mình tên là Thu Hà.")["mode"] == "live"
        result = agent.reply("ha", "t2", "Mình tên gì?")
        sent = model.calls[-1]
        assert result["response"] == "Trả lời từ model."
        assert ("Thu Hà" in str(sent)) is remembers
        assert sent[-1] == {"role": "user", "content": "Mình tên gì?"}
        assert agent.provider_input_tokens == 14
        assert agent.prompt_token_usage("t2") >= estimate_tokens(LIVE_SYSTEM) + estimate_tokens("Mình tên gì?")


def test_force_offline_never_builds_the_model(live) -> None:
    config, model = live
    for cls in (BaselineAgent, AdvancedAgent):
        assert cls(config, force_offline=True).reply("ha", "t", "Mình tên gì?")["mode"] == "offline"
    assert model.calls == []


def test_failed_call_leaves_no_partial_turn(live) -> None:
    config, model = live
    for cls in (BaselineAgent, AdvancedAgent):
        agent = cls(config)
        model.fail = True
        with pytest.raises(ConnectionError):
            agent.reply("ha", "t", "Xin chào")
        assert agent.token_usage("t") == agent.prompt_token_usage("t") == 0
        model.fail = False
        agent.reply("ha", "t", "Xin chào")
        assert [m["content"] for m in model.calls[-1][1:]] == ["Xin chào"]
