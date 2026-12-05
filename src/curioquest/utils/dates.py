"""日付まわりの小さな補助。

SQLite の既定時刻は `datetime('now')`（UTC・秒精度）だが、missions_today や
usage_daily などの台帳はサーバーローカル日付で持っている。子どもにとっての
「今日」を一致させるため、保存時刻は必ずローカル日付へ直してから扱う。
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

ConversationLevel = Literal["preschool", "child", "teen", "adult", "unknown"]

# 会話レベルの区分は開始年齢の数字だけを変えれば調整できる (10-adult-expansion 22-4)
_LEVEL_START_AGES: list[tuple[int, ConversationLevel]] = [
    (18, "adult"),
    (12, "teen"),
    (6, "child"),
]

# レベル別の参考指示。unknown は行そのものを出さない (現行の人設プロンプトのまま)
CONVERSATION_LEVEL_INSTRUCTIONS: dict[str, str] = {
    "preschool": "対象：未就学児。ひらがな中心の短い文と、五感でわかる例え話",
    "child": "対象：小学生。やさしい語彙と身近な例え話で、難しい漢字には読みがなを添える",
    "teen": "対象：十代。専門語は初出でかんたんに説明しつつ、大人寄りの会話レベルを心がける",
    "adult": "対象：大人。仕事や実生活の実例を挙げる。子ども向けの言い回しは避ける",
}

# 年齢よりユーザー・保護者の要求を優先する順序をプロンプトに明記する (4-4 の約束)
_LEVEL_PRIORITY_NOTE = (
    "上の対象は語彙と例え方の参考だけ。"
    "話し方や説明レベルへの本人・保護者の要求があれば、こちらを優先する。"
)


def to_utc_day(value: str | None) -> str | None:
    """DB の UTC 時刻文字列をサーバーローカル日付 ('YYYY-MM-DD') へ変換する。

    読み替えに失敗した場合（NULL・独自の書式など）は None を返す。
    """
    if not value:
        return None
    try:
        ts = datetime.strptime(value[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        return None
    return ts.astimezone().date().isoformat()


def parse_birthday(value: str) -> date:
    """生年月日 ('YYYY-MM-DD') を厳格に解釈する (10-adult-expansion 22-3)。

    実在しない日付 (2 月 30 日など) と未来日付は ValueError。登録 (POST) と
    更新 (PATCH) で共有する検証規則はこの 1 箇所だけである。
    """
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("生年月日は YYYY-MM-DD の実在する日付で指定してください") from exc
    if value != parsed.isoformat():  # strptime は "2016-4-1" を通すが、ゼロ埋め必須とする
        raise ValueError("生年月日は YYYY-MM-DD の実在する日付で指定してください")
    if parsed > date.today():
        raise ValueError("生年月日に未来の日は指定できません")
    return parsed


def conversation_level_from_birthday(birthday: str | None, today: date) -> ConversationLevel:
    """生年月日 ('YYYY-MM-DD') から会話レベルを求める (10-adult-expansion 22-4)。

    未登録・読めない値は unknown。年齢そのものは対話へ渡さず、この区分だけを使う。
    """
    if not birthday:
        return "unknown"
    try:
        born = parse_birthday(birthday)
    except ValueError:
        return "unknown"
    age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    for start_age, level in _LEVEL_START_AGES:
        if age >= start_age:
            return level
    return "preschool"


def conversation_level_reference(level: ConversationLevel) -> str | None:
    """会話レベルからシステムプロンプトへ足す行を作る。unknown は None。"""
    instruction = CONVERSATION_LEVEL_INSTRUCTIONS.get(level)
    if instruction is None:
        return None
    return f"{instruction}\n{_LEVEL_PRIORITY_NOTE}"
