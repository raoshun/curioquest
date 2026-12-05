from datetime import date, timedelta

import pytest

from curioquest.utils.dates import parse_birthday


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
