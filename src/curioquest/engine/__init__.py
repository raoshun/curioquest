"""対話制御エンジン（02-features.md 4-2 / 4-3）。

状態遷移・終了判定・報酬付与はエンジンが決める。LLM は応答生成と
思考の痕跡の評価のみ担い、状態の所有権は持たない。
"""

from curioquest.engine.candidates import (
    DEFAULT_DIALOGUE_CANDIDATES,
    CandidateKind,
    DialogueCandidate,
    candidates_for_state,
    match_candidate,
    normalize,
    resolve_intent,
)
from curioquest.engine.engine import (
    CANNED_REPLIES,
    DailyLimitExceeded,
    DialogueEngine,
    SessionClosed,
    TurnResult,
    UnknownCandidate,
)
from curioquest.engine.missions import (
    GENERATED_ID_PREFIX,
    ClassicMissionPlanner,
    DailyMissionPlanner,
    MissionPlanner,
    classic_missions,
    digest_index,
)
from curioquest.engine.rules import ChildIntent, detect_intent, is_asking_for_help
from curioquest.engine.topics import (
    TOPIC_KEYWORDS,
    TopicDetection,
    TopicId,
    TopicMatch,
    detect_topics,
)

__all__ = [
    "CANNED_REPLIES",
    "DEFAULT_DIALOGUE_CANDIDATES",
    "GENERATED_ID_PREFIX",
    "TOPIC_KEYWORDS",
    "CandidateKind",
    "ChildIntent",
    "DialogueCandidate",
    "ClassicMissionPlanner",
    "DailyLimitExceeded",
    "DailyMissionPlanner",
    "DialogueEngine",
    "MissionPlanner",
    "SessionClosed",
    "TopicDetection",
    "TopicId",
    "TopicMatch",
    "TurnResult",
    "UnknownCandidate",
    "candidates_for_state",
    "classic_missions",
    "detect_intent",
    "detect_topics",
    "digest_index",
    "is_asking_for_help",
    "match_candidate",
    "normalize",
    "resolve_intent",
]
