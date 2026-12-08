"""生年月日から年齢の目安を求める補助のテスト。"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from curioquest.utils.dates import age_from_birthday


def test_誕生日当日は満年齢どおり() -> None:
    turned_13 = date.today().replace(year=date.today().year - 13)
    assert age_from_birthday(turned_13.isoformat()) == 13


def test_誕生日を迎える前は1歳下として数える() -> None:
    turned_13 = date.today().replace(year=date.today().year - 13)
    still_12 = turned_13 + timedelta(days=1)
    assert age_from_birthday(still_12.isoformat()) == 12


@pytest.mark.parametrize("value", [None, "", "2010-13-40", "2099-01-01"])
def test_使えない生年月日は年齢なし(value: str | None) -> None:
    assert age_from_birthday(value) is None
