"""日付まわりの小さな補助。

SQLite の既定時刻は `datetime('now')`（UTC・秒精度）だが、missions_today や
usage_daily などの台帳はサーバーローカル日付で持っている。利用者にとっての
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


def age_from_birthday(value: str | None) -> int | None:
    """生年月日 ('YYYY-MM-DD') から満年齢を数える。

    対話で言葉づかいの参考に使うだけの値です。NULL・形式不正・未来日付は None。
    """
    if not value:
        return None
    try:
        born = date.fromisoformat(value[:10])
    except ValueError:
        return None
    today = date.today()
    years = today.year - born.year
    if (today.month, today.day) < (born.month, born.day):
        years -= 1
    return years if years >= 0 else None
