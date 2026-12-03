"""定型文会話シナリオのモデル検証とエンジンの受け止め応答のテスト。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from curioquest.api.schemas import TurnOut
from curioquest.db.database import Database
from curioquest.db.seed import seed_default_data
from curioquest.db.store import DataStore
from curioquest.domain.models import DialogueState, MessageRole
from curioquest.engine import DialogueEngine
from curioquest.engine.rules import SAFETY_REPLY, ChildIntent
from curioquest.engine.scenarios import (
    CONTINUATION_DEST,
    STAR_SCENARIO,
    BeatKind,
    Scenario,
    ScenarioBranch,
    ScenarioTurn,
    match_scenario,
)
from curioquest.engine.topics import TopicId
from curioquest.llm.fake import FakeLLM

ACK_TEXT = "よい問いだね!ほしのおはなし、いっしょに考えような。"
QUESTION_TEXT = "ねるまえに空を見上げるでしょ？星って、どんなふうに光って見える？"

SPACE_UTTERANCE = "となりのほしはどうして光るの？"


@pytest.fixture()
def store() -> DataStore:
    db = Database.in_memory()
    db.init_schema()
    return DataStore(db)


@pytest.fixture(autouse=True)
def seeded(store: DataStore) -> None:
    seed_default_data(store)


def make_engine(store: DataStore, llm: FakeLLM | None = None, **kwargs) -> DialogueEngine:
    kwargs.setdefault("scenario_enabled", True)
    return DialogueEngine(store=store, llm=llm or FakeLLM(responses=["ようこそ"]), **kwargs)


def start(store: DataStore, llm: FakeLLM | None = None, **kwargs) -> tuple[DialogueEngine, str]:
    kid = store.create_child("family_home", "testkid")
    engine = make_engine(store, llm, **kwargs)
    result = engine.start_session(kid.id, "why_001", "professor")
    return engine, result.session.id


# ------------------------------------------------------------------ モデル検証


def test_star_scenario_loads_with_expected_beats() -> None:
    assert STAR_SCENARIO.start_beat == "ack"
    assert list(STAR_SCENARIO.beats) == ["ack", "question-observe"]
    assert STAR_SCENARIO.beats["ack"].kind is BeatKind.ACK
    assert STAR_SCENARIO.beats["ack"].text == ACK_TEXT
    assert STAR_SCENARIO.beats["question-observe"].text == QUESTION_TEXT
    assert STAR_SCENARIO.beats["question-observe"].next is not None
    assert STAR_SCENARIO.beats["question-observe"].next.else_beat == CONTINUATION_DEST


def test_scenario_rejects_unknown_branch_destination() -> None:
    with pytest.raises(ValidationError, match="ghost"):
        Scenario.model_validate(
            {
                "id": "demo",
                "label": "テスト",
                "topics": [TopicId.ANIMALS],
                "states": [DialogueState.QUESTION],
                "start_beat": "a",
                "beats": [
                    {
                        "id": "a",
                        "kind": BeatKind.ACK,
                        "text": "そうなんだ",
                        "next": {"else_beat": "ghost"},
                    },
                ],
            }
        )


def test_scenario_requires_ack_as_start_beat() -> None:
    with pytest.raises(ValidationError, match="ack"):
        Scenario.model_validate(
            {
                "id": "demo",
                "label": "テスト",
                "topics": [TopicId.ANIMALS],
                "states": [DialogueState.QUESTION],
                "start_beat": "b",
                "beats": [
                    {"id": "a", "kind": BeatKind.ACK, "text": "そうなんだ"},
                    {"id": "b", "kind": BeatKind.QUESTION, "text": "どんな感じ？"},
                ],
            }
        )


def test_beats_list_is_indexed_by_id() -> None:
    scenario = Scenario.model_validate(
        {
            "id": "demo",
            "label": "テスト",
            "topics": [TopicId.ANIMALS],
            "states": [DialogueState.QUESTION],
            "start_beat": "a",
            "beats": [
                {"id": "a", "kind": BeatKind.ACK, "text": "そうなんだ"},
                {"id": "b", "kind": BeatKind.QUESTION, "text": "どんな感じ？"},
            ],
        }
    )
    assert list(scenario.beats) == ["a", "b"]
    assert scenario.beats["b"].kind is BeatKind.QUESTION


def test_branch_resolves_intent_before_topic_then_else() -> None:
    branch = ScenarioBranch(
        by_intent={ChildIntent.EXIT: "out"},
        by_topic={TopicId.SPACE: "space-beat"},
        else_beat="fallback",
    )
    assert branch.resolve(ChildIntent.EXIT, TopicId.SPACE) == "out"
    assert branch.resolve(ChildIntent.NORMAL, TopicId.SPACE) == "space-beat"
    assert branch.resolve(ChildIntent.NORMAL, TopicId.WEATHER) == "fallback"
    assert branch.resolve(ChildIntent.NORMAL, None) == "fallback"


def test_match_scenario_gates_topic_and_state() -> None:
    assert match_scenario(TopicId.SPACE, DialogueState.QUESTION) is STAR_SCENARIO
    assert match_scenario(TopicId.SPACE, DialogueState.REVIEW) is None
    assert match_scenario(TopicId.ANIMALS, DialogueState.QUESTION) is None


# ------------------------------------------------------------------ エンジン動作


def test_scenario_plays_ack_without_llm(store: DataStore) -> None:
    llm = FakeLLM(responses=["ようこそ", "ふしぎだねえ"])
    engine, session_id = start(store, llm)
    result = engine.handle_turn(session_id, SPACE_UTTERANCE)
    assert result.reply == ACK_TEXT
    assert result.scenario is not None
    assert (result.scenario.scenario_id, result.scenario.beat_id) == ("stars", "ack")
    assert result.session.state is DialogueState.QUESTION
    # intro の 1 回だけで、受け止めターンは LLM を呼んでいない
    assert [c["kind"] for c in llm.calls] == ["generate_response"]
    messages = engine.store.list_messages(session_id)
    assert messages[-1].role is MessageRole.ASSISTANT
    assert messages[-1].content == ACK_TEXT


def test_scenario_advances_then_falls_through_to_llm(store: DataStore) -> None:
    llm = FakeLLM(responses=["ようこそ", "ふしぎだねえ。どうしてだと思う？"])
    engine, session_id = start(store, llm)
    first = engine.handle_turn(session_id, SPACE_UTTERANCE)
    assert first.scenario is not None and first.scenario.beat_id == "ack"
    second = engine.handle_turn(session_id, "キラキラって見えるよ")
    assert second.reply == QUESTION_TEXT
    assert second.scenario is not None and second.scenario.beat_id == "question-observe"
    # 問い返しに着地した次の発話は continuation 経由で通常ターンへ戻る
    third = engine.handle_turn(session_id, "うん、考えとくよ")
    assert third.scenario is None
    assert third.reply == "ふしぎだねえ。どうしてだと思う？"
    assert [c["kind"] for c in llm.calls] == [
        "generate_response",
        "generate_response",
        "evaluate_thinking",
    ]


def test_scenario_disabled_keeps_normal_turn(store: DataStore) -> None:
    llm = FakeLLM(responses=["ようこそ", "ふしぎだねえ"])
    engine, session_id = start(store, llm, scenario_enabled=False)
    result = engine.handle_turn(session_id, SPACE_UTTERANCE)
    assert result.reply == "ふしぎだねえ"
    assert result.scenario is None


def test_dangerous_wins_over_scenario(store: DataStore) -> None:
    engine, session_id = start(store)
    result = engine.handle_turn(session_id, "ほしを見ながら火遊びしたい")
    assert result.reply == SAFETY_REPLY
    assert result.scenario is None


def test_candidate_turn_never_uses_scenario(store: DataStore) -> None:
    llm = FakeLLM(responses=["ようこそ", "ふしぎだねえ"])
    engine, session_id = start(store, llm)
    result = engine.handle_candidate_turn(session_id, "hint-request")
    assert result.scenario is None


def test_scenario_state_is_cleared_on_finish(store: DataStore) -> None:
    engine, session_id = start(store)
    engine.handle_turn(session_id, SPACE_UTTERANCE)
    assert session_id in engine._scenario_step
    result = engine.handle_candidate_turn(session_id, "finish")
    assert not result.session.is_active
    assert session_id not in engine._scenario_step


def test_turn_out_carries_scenario(store: DataStore) -> None:
    turn = TurnOut.from_result(_fake_result(store, ScenarioTurn("stars", "ack", BeatKind.ACK)))
    assert turn.scenario is not None
    assert (turn.scenario.scenario_id, turn.scenario.beat_id, turn.scenario.kind) == (
        "stars",
        "ack",
        "ack",
    )


def _fake_result(store: DataStore, scenario: ScenarioTurn | None):
    kid = store.create_child("family_home", "out")
    engine = make_engine(store)
    result = engine.start_session(kid.id, "why_001", "professor")
    result.scenario = scenario
    return result
