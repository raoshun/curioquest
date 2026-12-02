"""定型文対話モードの候補セット（08-voice-cache.md 13-2 / 13-3 段階D、Issue #7）。

子どもの入力を既知の候補集合に限定し、**候補 ID から直接意図を決める**。音声認識の
誤りを意図として扱わない方針 (05-safety-quality) に従い、認識できない音声は
「もういちど」へ送るのがこのモードの狙い。STT 文字列と候補の照合は画面 (UI) 側の
仕事で、エンジンは文字列から意図を推定しない。自由入力の判定は ``rules.detect_intent``
に残し、候補に当てはまるときのフォールバックとして使う。

候補選びの応答はすべて定型文なので、LLM を呼ばず、TTS もキャッシュ-hit する。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from curioquest.domain.models import DialogueState
from curioquest.engine.rules import ChildIntent

# 聞き返し (もういちど) に許す言い回し。こどもの短い発話を拾えるよう広めに持つ
REPEAT_PHRASES: tuple[str, ...] = (
    "もういちど",
    "もう一回",
    "もういっかい",
    "もう1回",
    "なんかい",
    "わからない",
    "分からない",
    "分からん",
    "わからん",
)
# 「助けて」系統。ヒント欲しさと丸投げの両方に使う
HELP_PHRASES: tuple[str, ...] = (
    "おしえて",
    "教えて",
    "おしえてちょうだい",
    "むずかしい",
    "むずい",
    "できない",
    "わからないや",
    "さっぱり",
    "お手上げ",
)
# 終わりの合図
FINISH_PHRASES: tuple[str, ...] = (
    "おわり",
    "終わる",
    "おしまいにしよう",
    "バイバイ",
    "さようなら",
    "もういいよ",
    "ここまで",
)
# 「次が聞きたい」＝ヒントが欲しいという意思表示
NEXT_PHRASES: tuple[str, ...] = (
    "つぎ",
    "つぎは",
    "つぎのおはなし",
    "つぎのお話し",
    "どうぞ",
    "ききたい",
    "聞きたい",
)


class CandidateKind(StrEnum):
    """候補を押したときに Engine へ伝える種別。UI は ID しか送らない。"""

    REPEAT = "repeat"
    HELP = "help"
    HINT_REQUEST = "hint_request"
    FINISH = "finish"
    SPEAK_FREELY = "speak_freely"


@dataclass(frozen=True)
class DialogueCandidate:
    """画面に出す 1 つの候補。

    id: 押されたときに API へ送る一意な識別子。
    label: 画面上の短い表示。
    phrases: 候補限定音声モードで「これで言いなさい」と示す定型文。
    intent: 候補 ID から解決する意図。None は自由入力の再開始専用のため意図なし。
    states: この候補を出す対話状態。
    """

    id: str
    kind: CandidateKind
    label: str
    phrases: tuple[str, ...]
    intent: ChildIntent | None
    states: frozenset[DialogueState]


CORE_STATES = frozenset(
    {DialogueState.QUESTION, DialogueState.THINKING, DialogueState.EXPLORATION, DialogueState.HINT}
)
EXPLAIN_STATES = CORE_STATES | {DialogueState.INTRO, DialogueState.EXPLANATION}
ALL_STATES = frozenset(DialogueState)
"""候補出し分けの基準。REVIEW/COMPLETE は子どもの発話を待たないため候補を出さない。"""

REPEAT_CANDIDATE = DialogueCandidate(
    id="repeat",
    kind=CandidateKind.REPEAT,
    label="もういちど",
    phrases=REPEAT_PHRASES,
    intent=None,
    states=EXPLAIN_STATES,
)
HELP_CANDIDATE = DialogueCandidate(
    id="help",
    kind=CandidateKind.HELP,
    label="おしえて",
    phrases=HELP_PHRASES,
    intent=ChildIntent.DONT_KNOW,
    states=ALL_STATES,
)
HINT_REQUEST_CANDIDATE = DialogueCandidate(
    id="hint-request",
    kind=CandidateKind.HINT_REQUEST,
    label="つぎがききたい",
    phrases=NEXT_PHRASES,
    intent=ChildIntent.ASK_ANSWER,
    states=CORE_STATES,
)
FINISH_CANDIDATE = DialogueCandidate(
    id="finish",
    kind=CandidateKind.FINISH,
    label="おわり",
    phrases=FINISH_PHRASES,
    intent=ChildIntent.EXIT,
    states=EXPLAIN_STATES,
)
SPEAK_FREELY_CANDIDATE = DialogueCandidate(
    id="speak-freely",
    kind=CandidateKind.SPEAK_FREELY,
    label="しゃべりかけたい",
    phrases=(),
    intent=None,
    states=ALL_STATES,
)

DEFAULT_DIALOGUE_CANDIDATES: tuple[DialogueCandidate, ...] = (
    REPEAT_CANDIDATE,
    HELP_CANDIDATE,
    HINT_REQUEST_CANDIDATE,
    FINISH_CANDIDATE,
    SPEAK_FREELY_CANDIDATE,
)
"""既定の候補セット。画面の選択肢も起動時ウォームアップもここを使う。"""


def candidates_for_state(
    state: DialogueState,
    candidates: Iterable[DialogueCandidate] = DEFAULT_DIALOGUE_CANDIDATES,
) -> tuple[DialogueCandidate, ...]:
    """対話状態に表示すべき候補だけを画面順に返す。"""

    if state in (DialogueState.REVIEW, DialogueState.COMPLETE):
        return ()
    return tuple(candidate for candidate in candidates if state in candidate.states)


_NORMALIZE_REMOVE = re.compile(r"[\s、。．！？!?〜ー・,,]+")


def normalize(text: str) -> str:
    """候補照合の正規化。空白・文末記号だけの違いをなかったことにする。

    STT の細かな揺れは吸収するが部分一致はしない（「おわりたくない」を「おわり」に
    誤爆させないため）。曖昧な音声は候補なし＝聞き直しへ送るのがこのモードの安全側。
    """
    return _NORMALIZE_REMOVE.sub("", text).casefold()


def match_candidate(
    transcript: str,
    candidates: Iterable[DialogueCandidate] = DEFAULT_DIALOGUE_CANDIDATES,
) -> DialogueCandidate | None:
    """候補限定音声モードで STT 文字列を候補へ写す。

    正規化した発話が候補の定型文（または表示ラベル）とぴったり同じときだけ候補を返す。
    それ以外は None。呼び出し側は None を**意図が不明な音声**として「もういちど」へ
    送る (08-voice-cache 13-2 / 05-safety-quality の音声認識の誤りを意図にしない)。
    """
    key = normalize(transcript)
    if not key:
        return None
    for candidate in candidates:
        if key == normalize(candidate.label):
            return candidate
        if any(key == normalize(phrase) for phrase in candidate.phrases):
            return candidate
    return None


def resolve_intent(
    candidate_id: str,
    candidates: Iterable[DialogueCandidate] = DEFAULT_DIALOGUE_CANDIDATES,
) -> ChildIntent | None:
    """候補 ID から直接意図を決める（キーワード照合はしない）。

    未知の ID や意図を持たない候補は None。呼び出し側は CandidateKind も見て判断する。
    """

    for candidate in candidates:
        if candidate.id == candidate_id:
            return candidate.intent
    return None


__all__ = [
    "ALL_STATES",
    "CORE_STATES",
    "DEFAULT_DIALOGUE_CANDIDATES",
    "EXPLAIN_STATES",
    "FINISH_CANDIDATE",
    "HELP_CANDIDATE",
    "HINT_REQUEST_CANDIDATE",
    "REPEAT_CANDIDATE",
    "SPEAK_FREELY_CANDIDATE",
    "CandidateKind",
    "DialogueCandidate",
    "candidates_for_state",
    "match_candidate",
    "normalize",
    "resolve_intent",
]
