from datetime import date, timedelta

import pytest

from curioquest.utils.dates import (
    conversation_level_from_birthday,
    conversation_level_reference,
    parse_birthday,
)


def test_parse_birthday_accepts_real_past_date() -> None:
    assert parse_birthday("2016-04-01") == date(2016, 4, 1)
    assert parse_birthday("1985-06-01") == date(1985, 6, 1)
    assert parse_birthday(date.today().isoformat()) == date.today()


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "2016-4-1",  # ゼロ埋め必須
        "not-a-date",
        "2016-02-30",  # 実在しない日
        "2016-13-01",
        "20160401",
    ],
)
def test_parse_birthday_rejects_non_date(value: str) -> None:
    with pytest.raises(ValueError, match="実在する日付"):
        parse_birthday(value)


def test_parse_birthday_rejects_future() -> None:
    future = (date.today() + timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="未来"):
        parse_birthday(future)


# 境界年齢 (5/6・11/12・17/18) は今日を固定して決定論で検証する (10-adult-expansion 22-6)
TODAY = date(2026, 8, 2)


@pytest.mark.parametrize(
    ("birthday", "expected"),
    [
        ("2026-08-02", "preschool"),  # 生まれた当日は 0 歳
        ("2020-08-02", "child"),  # 6 歳の誕生日当日
        ("2020-08-03", "preschool"),  # 6 歳前
        ("2014-08-02", "teen"),  # 12 歳の誕生日当日
        ("2014-08-03", "child"),  # 12 歳前
        ("2008-08-02", "adult"),  # 18 歳の誕生日当日
        ("2008-08-03", "teen"),  # 18 歳前
        ("1985-06-01", "adult"),
    ],
)
def test_conversation_level_boundaries(birthday: str, expected: str) -> None:
    assert conversation_level_from_birthday(birthday, TODAY) == expected


@pytest.mark.parametrize("birthday", [None, "", "not-a-date", "2016-4-1"])
def test_conversation_level_unknown_for_missing_or_broken(birthday: str | None) -> None:
    assert conversation_level_from_birthday(birthday, TODAY) == "unknown"


def test_conversation_level_reference_instruction_and_priority_note() -> None:
    ref = conversation_level_reference("adult")
    assert ref is not None
    assert "対象：大人" in ref
    assert "優先" in ref  # 本人・保護者の要求を年齢より優先する順序も明記


def test_conversation_level_reference_unknown_is_none() -> None:
    assert conversation_level_reference("unknown") is None
