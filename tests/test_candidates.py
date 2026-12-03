"""定型文対話モード (Issue #7) のテスト。

候補集合の照合規則と、候補 ID から意図を決める Engine の挙動を検証する。
とくに「もういちど」と「しゃべりかけたい」が LLM を呼ばずに応答すること
（= TTS キャッシュ-hit の前提）を確認するのがこのファイルの目的。
"""

from __future__ import annotations

import pytest

from curioquest.db.database import Database
from curioquest.db.seed import seed_default_data
from curioquest.db.store import DataStore
from curioquest.domain.models import DialogueState, MessageRole, MissionEndReason
from curioquest.engine import DialogueEngine, SessionClosed, UnknownCandidate
from curioquest.engine.candidates import (
    DEFAULT_DIALOGUE_CANDIDATES,
    FINISH_CANDIDATE,
    HELP_CANDIDATE,
    REPEAT_CANDIDATE,
    CandidateKind,
    candidates_for_state,
    match_candidate,
    normalize,
    resolve_intent,
)
from curioquest.engine.rules import ChildIntent
from curioquest.llm.fake import FakeLLM


@pytest.fixture()
def store() -> DataStore:
    db = Database.in_memory()
    db.init_schema()
    seeded = DataStore(db)
    seed_default_data(seeded)
    return seeded


def start(store: DataStore, llm: FakeLLM | None = None):
    kid = store.create_child("family_home", "candidatekid")
    engine = DialogueEngine(store=store, llm=llm or FakeLLM(responses=["ふしぎの謎を解こう"]))
    return kid, engine, engine.start_session(kid.id, "why_001", "professor")


def first_child_message(store: DataStore, session_id: str):
    return next(m for m in store.list_messages(session_id) if m.role is MessageRole.CHILD)


# --- 候補集合そのもの -------------------------------------------------------


def test_candidates_for_state_offers_all_until_review() -> None:
    offered = candidates_for_state(DialogueState.QUESTION)
    assert [c.id for c in offered] == [c.id for c in DEFAULT_DIALOGUE_CANDIDATES]
    # 振り返り・終了画面は子どもの発話を待たないため候補を出さない
    assert candidates_for_state(DialogueState.REVIEW) == ()
    assert candidates_for_state(DialogueState.COMPLETE) == ()


def test_hint_request_hidden_outside_core_states() -> None:
    # INTRO / EXPLANATION では「つぎがききたい」を出さない (08-voice-cache 13-2)
    offered = {c.id for c in candidates_for_state(DialogueState.INTRO)}
    assert "hint-request" not in offered
    assert {"repeat", "help", "finish", "speak-freely"} <= offered


def test_normalize_absorbs_spacing_and_punctuation() -> None:
    assert normalize(" おわり！ ") == normalize("おわり")
    assert normalize("もう いちど。") == normalize("もういちど")


def test_match_candidate_is_exact_only() -> None:
    assert match_candidate("おわり").id == FINISH_CANDIDATE.id
    assert match_candidate("もういちど").id == REPEAT_CANDIDATE.id
    assert match_candidate("おしえて？").id == HELP_CANDIDATE.id
    assert match_candidate("もう一回").kind is CandidateKind.REPEAT
    # 部分一致しない: 「おわりたくない」を「おわり」へ誤爆させない
    assert match_candidate("おわりたくない") is None
    assert match_candidate("") is None
    assert match_candidate("   ") is None
    assert match_candidate("ぞうさんがすき") is None


def test_resolve_intent_from_id_never_reads_text() -> None:
    assert resolve_intent("help") is ChildIntent.DONT_KNOW
    assert resolve_intent("hint-request") is ChildIntent.ASK_ANSWER
    assert resolve_intent("finish") is ChildIntent.EXIT
    assert resolve_intent("repeat") is None
    assert resolve_intent("speak-freely") is None
    assert resolve_intent("unknown") is None


# --- Engine: 候補 ID からのターン ------------------------------------------


def test_repeat_replays_last_reply_without_llm(store: DataStore) -> None:
    llm = FakeLLM(responses=["となりの かべは なぜ あるのかな"], default_response="使わない")
    _, engine, result = start(store, llm)
    calls_after_start = len(llm.calls)
    messages_before = len(store.list_messages(result.session.id))

    turn = engine.handle_candidate_turn(result.session.id, "repeat")

    assert turn.reply == result.reply
    assert len(llm.calls) == calls_after_start  # LLM を呼ばない
    assert len(store.list_messages(result.session.id)) == messages_before  # 保存もしない


def test_speak_freely_is_a_fixed_short_turn_without_llm(store: DataStore) -> None:
    llm = FakeLLM()
    _, engine, result = start(store, llm)
    calls = len(llm.calls)
    messages_before = len(store.list_messages(result.session.id))

    turn = engine.handle_candidate_turn(result.session.id, "speak-freely")

    assert turn.reply
    assert turn.session.state is result.session.state  # 状態を進めない
    assert len(llm.calls) == calls
    assert len(store.list_messages(result.session.id)) == messages_before


def test_finish_candidate_ends_session_without_llm(store: DataStore) -> None:
    llm = FakeLLM()
    _, engine, result = start(store, llm)
    calls = len(llm.calls)

    turn = engine.handle_candidate_turn(result.session.id, "finish")

    assert not turn.session.is_active
    assert turn.session.end_reason is MissionEndReason.CHILD_EXIT
    assert len(llm.calls) == calls


def test_help_candidate_saves_label_and_asks_for_hint(store: DataStore) -> None:
    llm = FakeLLM(responses=["ふしぎの謎を解こう", "ちがう道はないかな？"])
    _, engine, result = start(store, llm)
    session_id = result.session.id

    turn = engine.handle_candidate_turn(session_id, "help")

    assert turn.session.state is DialogueState.HINT
    assert first_child_message(store, session_id).content == HELP_CANDIDATE.label


def test_hint_request_candidate_saves_label(store: DataStore) -> None:
    llm = FakeLLM(responses=["ふしぎの謎を解こう", "つぎの手がかりをいっしょに探そう"])
    _, engine, result = start(store, llm)
    session_id = result.session.id

    turn = engine.handle_candidate_turn(session_id, "hint-request")

    assert turn.session.is_active
    assert first_child_message(store, session_id).content == "つぎがききたい"


def test_candidate_turn_emits_whole_reply_as_delta(store: DataStore) -> None:
    _, engine, result = start(store)
    pieces: list[str] = []
    turn = engine.handle_candidate_turn(result.session.id, "repeat", on_delta=pieces.append)
    assert "".join(pieces) == turn.reply


def test_unknown_candidate_id_is_rejected(store: DataStore) -> None:
    _, engine, result = start(store)
    with pytest.raises(UnknownCandidate):
        engine.handle_candidate_turn(result.session.id, "no-such-candidate")


def test_candidate_turn_on_closed_session_raises(store: DataStore) -> None:
    _, engine, result = start(store)
    engine.handle_turn(result.session.id, "おわり")
    with pytest.raises(SessionClosed):
        engine.handle_candidate_turn(result.session.id, "repeat")
