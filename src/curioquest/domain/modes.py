"""学びモードの定義（設計仕様 01-overview.md 1-2）。

CurioQuest の構成単位は対話形式の学びモードとプログラミング学習モードの2つ。
大人・子どもという区別はなく、どのアカウントも両方のモードを選べる。年齢は
会話レベルの参考材料にのみ使い、ここでモードを振り分けない。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class LearningMode(StrEnum):
    """学びモードの識別子。DB には保存せず、画面とAPIの受け渡しに使う。"""

    DIALOGUE = "dialogue"
    PROGRAMMING = "programming"


@dataclass(frozen=True)
class LearningModeInfo:
    """モード選択画面に出す1件のモード。説明文とアイコンはここで一元管理する。"""

    id: LearningMode
    display_name: str
    short_label: str
    description: str
    path: str
    icon: str


# 並び順はモード選択画面の表示順を兼ねる。対話形式が CurioQuest の入口。
LEARNING_MODES: tuple[LearningModeInfo, ...] = (
    LearningModeInfo(
        id=LearningMode.DIALOGUE,
        display_name="対話形式の学びモード",
        short_label="はなして まなぶ",
        description="声で話しかけて、なぜ？をいっしょに考える",
        path="/",
        icon="🎙️",
    ),
    LearningModeInfo(
        id=LearningMode.PROGRAMMING,
        display_name="プログラミング学習モード",
        short_label="プログラミング",
        description="Python を教材といっしょに、手を動かしながら学ぶ",
        path="/learn",
        icon="🐍",
    ),
)


def learning_mode(mode_id: str) -> LearningModeInfo:
    """識別子に対応するモードを返す。未知の識別子は ValueError（API では 400 相当）。"""
    for info in LEARNING_MODES:
        if info.id is LearningMode(mode_id):
            return info
    raise ValueError(f"未知の学びモードです: {mode_id}")
