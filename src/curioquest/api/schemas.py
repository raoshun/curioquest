"""REST API のリクエスト・レスポンスモデル(03-architecture 12)。

ドメインモデルをそのまま晒さず、API として安定した形(enum は文字列、
内部専用料理除外)へ変換する境界にする。
"""

from __future__ import annotations

import base64

from pydantic import BaseModel, Field

from curioquest.domain.models import (
    Character,
    Child,
    ConversationSummary,
    DialogueState,
    Memory,
    Mission,
    MissionResult,
    Stamp,
    ThinkingRecord,
)
from curioquest.domain.modes import LearningModeInfo
from curioquest.engine import DialogueCandidate, ScenarioTurn, TurnResult, candidates_for_state


class ScenarioOut(BaseModel):
    """このターンで再生した定型文シナリオのビート。通常ターンなら None。"""

    scenario_id: str
    beat_id: str
    kind: str

    @classmethod
    def from_turn(cls, turn: ScenarioTurn) -> ScenarioOut:
        return cls(scenario_id=turn.scenario_id, beat_id=turn.beat_id, kind=str(turn.kind))


class ChildCreate(BaseModel):
    """子どもの登録(保護者画面から)。「声でスタート」は 1 画面 1 タップで済むことを優先し、
    ニックネーム以外すべて省略可能とする。"""

    nickname: str = Field(min_length=1, max_length=40)
    birthday: str | None = None
    favorite_topics: list[str] = Field(default_factory=list)
    favorite_character: str | None = None
    daily_limit_minutes: int = Field(default=20, ge=1, le=240)


class ChildPatch(BaseModel):
    """子どもの更新。変更する項目だけを渡す(PATCH 意味論)。"""

    nickname: str | None = Field(default=None, min_length=1, max_length=40)
    birthday: str | None = None
    favorite_topics: list[str] | None = None
    favorite_character: str | None = None
    daily_limit_minutes: int | None = Field(default=None, ge=1, le=240)


class ChildOut(BaseModel):
    id: str
    family_id: str
    nickname: str
    birthday: str | None = None
    favorite_topics: list[str] = Field(default_factory=list)
    favorite_character: str | None = None
    daily_limit_minutes: int

    @classmethod
    def from_domain(cls, child: Child) -> ChildOut:
        return cls(
            id=child.id,
            family_id=child.family_id,
            nickname=child.nickname,
            birthday=child.birthday,
            favorite_topics=list(child.favorite_topics),
            favorite_character=child.favorite_character,
            daily_limit_minutes=child.daily_limit_minutes,
        )


class LearningModeOut(BaseModel):
    """学びモード1件(02-features 3-4)。どのアカウントにも同じ内容を返す。"""

    id: str
    display_name: str
    short_label: str
    description: str
    path: str
    icon: str

    @classmethod
    def from_domain(cls, info: LearningModeInfo) -> LearningModeOut:
        return cls(
            id=str(info.id),
            display_name=info.display_name,
            short_label=info.short_label,
            description=info.description,
            path=info.path,
            icon=info.icon,
        )


class MissionOut(BaseModel):
    id: str
    category: str
    title: str
    difficulty: int
    target_skills: list[str] = Field(default_factory=list)
    character_id: str
    estimated_minutes: int
    initial_question: str

    @classmethod
    def from_domain(cls, mission: Mission) -> MissionOut:
        return cls(
            id=mission.id,
            category=str(mission.category),
            title=mission.title,
            difficulty=mission.difficulty,
            target_skills=list(mission.target_skills),
            character_id=mission.character_id,
            estimated_minutes=mission.estimated_minutes,
            initial_question=mission.initial_question,
        )


class CharacterOut(BaseModel):
    """キャラクター定義。system_prompt はプロンプトインジェッションの足下に
    なりうるので API では公開しない。"""

    id: str
    name: str
    description: str
    personality: list[str] = Field(default_factory=list)
    thinking_style: list[str] = Field(default_factory=list)
    voice_engine: str
    voice_speed_scale: float


class TodayOut(BaseModel):
    day: str
    mission: MissionOut


class SessionStart(BaseModel):
    """セッション開始。ミッション・キャラクター未指定なら今日の割当から補完する。"""

    child_id: str
    mission_id: str | None = None
    character_id: str | None = None
    day: str | None = None  # YYYY-MM-DD。Tests で日を固定するため指定可能にする


class MessageIn(BaseModel):
    """子どもの発話 1 件。text が空ならエンジンは聞き直しだけを返す。"""

    text: str = ""
    seconds_spent: int = Field(default=0, ge=0, le=3600)
    day: str | None = None
    # 定型文対話モード (08-voice-cache 13-2)。指定すると text を見ず候補 ID から意図を決める
    candidate_id: str | None = None


class CandidateOut(BaseModel):
    """画面に出す 1 つの選択肢。UI は id だけをサーバーへ返す。"""

    id: str
    kind: str
    label: str
    phrases: list[str] = Field(default_factory=list)
    intent: str | None = None

    @classmethod
    def from_candidate(cls, candidate: DialogueCandidate) -> CandidateOut:
        return cls(
            id=candidate.id,
            kind=str(candidate.kind),
            label=candidate.label,
            phrases=list(candidate.phrases),
            intent=str(candidate.intent) if candidate.intent is not None else None,
        )


def candidates_of(state: DialogueState) -> list[CandidateOut]:
    """応答時点の対話状態に対する候補を応答とともに返す (Issue #7)。"""
    return [CandidateOut.from_candidate(c) for c in candidates_for_state(state)]


def turn_out(result: TurnResult, *, candidates_enabled: bool = True) -> TurnOut:
    """TurnResult を応答時点の候補付き TurnOut へ変換する (Issue #7、08-voice-cache 13-2)。"""
    candidates = candidates_of(result.session.state) if candidates_enabled else None
    return TurnOut.from_result(result, candidates)


class TurnOut(BaseModel):
    """1 ターンの処理結果。UI は reply を表示し、finished で画面を切り替える。"""

    session_id: str
    child_id: str
    mission_id: str
    character_id: str
    state: str
    reply: str
    intent: str | None = None
    thinking_summary: str | None = None
    end_reason: str | None = None
    finished: bool
    stamps_awarded: list[str] = Field(default_factory=list)
    reset_needed: bool = False
    # 定型文対話モードの候補。空なら自由入力のまま
    candidates: list[CandidateOut] = Field(default_factory=list)
    # 定型文シナリオの再生情報 (09-conversation-scenario 21-6)。なければ None
    scenario: ScenarioOut | None = None

    @classmethod
    def from_result(
        cls, result: TurnResult, candidates: list[CandidateOut] | None = None
    ) -> TurnOut:
        session = result.session
        return cls(
            session_id=session.id,
            child_id=session.child_id,
            mission_id=session.mission_id,
            character_id=session.character_id,
            state=str(session.state),
            reply=result.reply,
            intent=str(result.intent) if result.intent is not None else None,
            thinking_summary=result.evaluation.summary if result.evaluation else None,
            end_reason=str(session.end_reason) if session.end_reason else None,
            finished=not session.is_active,
            stamps_awarded=list(result.stamps_awarded),
            reset_needed=result.reset_needed,
            candidates=candidates or [],
            scenario=ScenarioOut.from_turn(result.scenario) if result.scenario else None,
        )


class VoiceOut(TurnOut):
    """音声ターンの結果。合成できたときだけ audio_wav_b64 に WAV を載せる。"""

    audio_wav_b64: str | None = None
    voice_available: bool = False
    audio_error: str | None = None

    @classmethod
    def from_turn(
        cls, turn: TurnOut, wav: bytes | None, audio_error: str | None = None
    ) -> VoiceOut:
        """テキストターン結果に合成音(WAV バイト列)を添えて組み立てる。

        wav が None のときは audio_error があってもテキストの応答は有効なので、
        finished や reply などの対話結果はそのまま返す。
        """
        return cls(
            **turn.model_dump(),
            audio_wav_b64=base64.b64encode(wav).decode("ascii") if wav is not None else None,
            voice_available=wav is not None,
            audio_error=audio_error,
        )


class StampOut(BaseModel):
    id: str
    name: str
    description: str

    @classmethod
    def from_domain(cls, stamp: Stamp) -> StampOut:
        return cls(id=stamp.id, name=stamp.name, description=stamp.description)


class StampsOut(BaseModel):
    available: int
    earned: int
    stamps: list[StampOut] = Field(default_factory=list)


class MemoryOut(BaseModel):
    id: str
    type: str
    content: str
    topic: str | None = None
    source: str | None = None
    created_at: str | None = None

    @classmethod
    def from_domain(cls, memory: Memory) -> MemoryOut:
        return cls(
            id=memory.id,
            type=str(memory.type),
            content=memory.content,
            topic=memory.topic,
            source=memory.source,
            created_at=memory.created_at,
        )


class ConversationOut(BaseModel):
    """会話一覧の行。いつ・どのミッションを・何ターンで終えたか (02-features.md 9-2)。"""

    id: str
    mission_id: str
    mission_title: str
    character_id: str
    started_at: str | None = None
    ended_at: str | None = None
    end_reason: str | None = None
    turn_count: int = 0

    @classmethod
    def from_summary(cls, summary: ConversationSummary) -> ConversationOut:
        return cls(
            id=summary.id,
            mission_id=summary.mission_id,
            mission_title=summary.mission_title,
            character_id=summary.character_id,
            started_at=summary.started_at,
            ended_at=summary.ended_at,
            end_reason=str(summary.end_reason) if summary.end_reason else None,
            turn_count=summary.turn_count,
        )


class InterestOut(BaseModel):
    topic: str
    count: int


class ThinkingOut(BaseModel):
    id: str
    signals: list[str] = Field(default_factory=list)
    summary: str | None = None
    created_at: str | None = None

    @classmethod
    def from_record(cls, record: ThinkingRecord) -> ThinkingOut:
        return cls(
            id=record.id,
            signals=[str(signal) for signal in record.signals],
            summary=record.summary,
            created_at=record.created_at,
        )


class MissionHistoryOut(BaseModel):
    mission_id: str
    mission_title: str
    outcome: str
    finished_at: str | None = None
    day: str | None = None

    @classmethod
    def from_result(
        cls, result: MissionResult, mission_title: str, day: str | None
    ) -> MissionHistoryOut:
        return cls(
            mission_id=result.mission_id,
            mission_title=mission_title,
            outcome=str(result.outcome),
            finished_at=result.finished_at,
            day=day,
        )


class ChildProgressOut(BaseModel):
    """子画面ホーム用の進行状況。今日・残り時間・今日の達成数 (AC-04 の「やめる」判断材料)。"""

    day: str
    today_mission: MissionOut | None = None
    used_seconds_today: int = 0
    daily_limit_minutes: int = 0
    remaining_seconds: int | None = None
    missions_finished_today: int = 0
    missions_finished_total: int = 0
    stamps_earned: int = 0


class DashboardChildOut(BaseModel):
    child_id: str
    nickname: str
    today_mission_title: str | None = None
    used_seconds_today: int = 0
    daily_limit_minutes: int = 0
    missions_finished_today: int = 0
    stamps_earned: int = 0
    interests: list[InterestOut] = Field(default_factory=list)
    recent_thinking: list[ThinkingOut] = Field(default_factory=list)
    recent_missions: list[MissionHistoryOut] = Field(default_factory=list)
    recent_conversations: list[ConversationOut] = Field(default_factory=list)


class DashboardOut(BaseModel):
    day: str
    children: list[DashboardChildOut] = Field(default_factory=list)


class PinStatusOut(BaseModel):
    """PIN の設定状況。保護者画面はこれを見て PIN 入力を出すか決める (02-features 3-3)。"""

    is_set: bool
    authenticated: bool = False


class PinIn(BaseModel):
    pin: str


class PinChangeIn(BaseModel):
    old_pin: str
    new_pin: str


class VoiceCacheOut(BaseModel):
    """TTS 音声キャッシュの削除結果。消したのは合成済みの音だけで会話記録は不変。"""

    deleted: int


def character_out(character: Character) -> CharacterOut:
    """CharacterOut はフィールドが多いためマッパーを関数で切り出す。"""
    return CharacterOut(
        id=character.id,
        name=character.name,
        description=character.description,
        personality=list(character.personality),
        thinking_style=list(character.thinking_style),
        voice_engine=character.voice_engine,
        voice_speed_scale=character.voice_speed_scale,
    )
