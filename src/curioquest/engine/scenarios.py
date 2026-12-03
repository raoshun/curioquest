"""定型文会話シナリオ（09-conversation-scenario 21-4）。

シナリオは「受け止め → 問い返し」までの骨格を、レビュー済みの定型文だけで
組み立てる。分岐先は意図と話題の閉集合で示し、既定の else_beat を必須に
して未知の入力を必ず吸収する。安全・終了の確定判定（rules.py）は常に
シナリオより先に見る。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from curioquest.domain.models import DialogueState
from curioquest.engine.candidates import CORE_STATES
from curioquest.engine.rules import ChildIntent
from curioquest.engine.topics import TopicId

__all__ = [
    "CONTINUATION_DEST",
    "CONTINUATION_FALLBACK",
    "SCENARIOS",
    "SCENARIOS_BY_ID",
    "STAR_SCENARIO",
    "BeatKind",
    "ContinuationBeat",
    "ContinuationPlan",
    "Scenario",
    "ScenarioBeat",
    "ScenarioBranch",
    "ScenarioTurn",
    "match_scenario",
]

# ビート表には持たない予約分岐先。ここへ着地したらシナリオは終了とし、
# 続きは生成が埋める（21-5）。
CONTINUATION_DEST = "continuation"

# 続き生成の危険語検査で打ち切ったときの汎用の問い返し（21-5）
CONTINUATION_FALLBACK = "うーん、ちょっと言葉を変えよう。いま一番気になっていることは何？"


class ContinuationBeat(BaseModel):
    """続き生成の 1 ビート。未レビュー文言なので再生前に危険語検査を通す（21-5）。"""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)


class ContinuationPlan(BaseModel):
    """シナリオの続き。ビートのあと必ず子どもへ問い返す（21-5）。"""

    model_config = ConfigDict(frozen=True)

    beats: list[ContinuationBeat] = Field(min_length=1, max_length=4)
    follow_up: str = Field(min_length=1)


class BeatKind(StrEnum):
    """ビートの役割。受け止め（ACK）が必ず最初に再生される。"""

    ACK = "ack"
    QUESTION = "question"
    BRIDGE = "bridge"  # 続き生成までのつなぎ（「ちょっとまっててね」など）


class ScenarioBranch(BaseModel):
    """こどもの発話を受けての分岐。意図 → 話題 → 既定の順で行き先を選ぶ。"""

    model_config = ConfigDict(frozen=True)

    by_intent: dict[ChildIntent, str] = Field(default_factory=dict)
    by_topic: dict[TopicId, str] = Field(default_factory=dict)
    else_beat: str

    def resolve(self, intent: ChildIntent, topic: TopicId | None) -> str:
        dest = self.by_intent.get(intent)
        if dest is None and topic is not None:
            dest = self.by_topic.get(topic)
        return dest if dest is not None else self.else_beat


class ScenarioBeat(BaseModel):
    """シナリオの一段。text は全文レビュー済みの定型文のみ。"""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: BeatKind
    text: str
    slots: tuple[str, ...] = ()  # text 内の {{slot}} 名。固定部だけ音声キャッシュする
    next: ScenarioBranch | None = None  # このビート後の入力をさばく分岐表


class Scenario(BaseModel):
    """1 話題ぶん分の定型文会話の骨格。"""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str  # 保護者画面・ログ用の短い説明
    topics: frozenset[TopicId]
    states: frozenset[DialogueState]  # 出す対話状態（REVIEW/COMPLETE は対象外）
    start_beat: str
    beats: dict[str, ScenarioBeat]

    @field_validator("beats", mode="before")
    @classmethod
    def _index_beats(cls, value: object) -> object:
        """定義は順付きリストで書き、ロード時に id をキー化した辞書へ変換する。"""
        if isinstance(value, list):
            return {(beat["id"] if isinstance(beat, dict) else beat.id): beat for beat in value}
        return value

    @model_validator(mode="after")
    def _graph_is_closed(self) -> Scenario:
        """始点と全分岐先が実在ビート（または予約の continuation）であることを保証する。"""
        if self.start_beat not in self.beats:
            raise ValueError(f"{self.id}: start_beat {self.start_beat} がありません")
        if self.beats[self.start_beat].kind is not BeatKind.ACK:
            raise ValueError(f"{self.id}: 最初のビートは受け止め (ack) である必要があります")
        for beat in self.beats.values():
            if beat.id not in self.beats:
                raise ValueError(f"{self.id}: ビート {beat.id} がキーと一致しません")
            branch = beat.next
            if branch is None:
                continue
            dests = (*branch.by_intent.values(), *branch.by_topic.values(), branch.else_beat)
            for dest in dests:
                if dest != CONTINUATION_DEST and dest not in self.beats:
                    raise ValueError(f"{self.id}: {beat.id} の分岐先 {dest} が実在しません")
        return self


@dataclass(frozen=True)
class ScenarioTurn:
    """1 ターンで再生したビートの記録。API 層経由で画面に渡す。"""

    scenario_id: str
    beat_id: str
    kind: BeatKind


STAR_SCENARIO = Scenario.model_validate(
    {
        "id": "stars",
        "label": "星の話題",
        "topics": [TopicId.SPACE],
        "states": list(CORE_STATES),
        "start_beat": "ack",
        "beats": [
            {
                "id": "ack",
                "kind": BeatKind.ACK,
                "text": "よい問いだね!ほしのおはなし、いっしょに考えような。",
                "next": {"else_beat": "question-observe"},
            },
            {
                "id": "question-observe",
                "kind": BeatKind.QUESTION,
                "text": "ねるまえに空を見上げるでしょ？星って、どんなふうに光って見える？",
                "next": {"else_beat": CONTINUATION_DEST},
            },
        ],
    }
)

SCENARIOS: tuple[Scenario, ...] = (STAR_SCENARIO,)
SCENARIOS_BY_ID: dict[str, Scenario] = {scenario.id: scenario for scenario in SCENARIOS}


def match_scenario(topic: TopicId, state: DialogueState) -> Scenario | None:
    """話題と対話状態から受け持つシナリオを選ぶ。無ければ None（通常ターン）。"""
    for scenario in SCENARIOS:
        if topic in scenario.topics and state in scenario.states:
            return scenario
    return None
