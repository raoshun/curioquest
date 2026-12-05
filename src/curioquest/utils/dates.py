"""日付まわりの小さな補助。

SQLite の既定時刻は `datetime('now')`（UTC・秒精度）だが、missions_today や
usage_daily などの台帳はサーバーローカル日付で持っている。子どもにとっての
「今日」を一致させるため、保存時刻は必ずローカル日付へ直してから扱う。
"""

from __future__ import annotations

from datetime import UTC, date, datetime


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
