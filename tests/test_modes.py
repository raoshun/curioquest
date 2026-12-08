"""学びモード定義（01-overview.md 1-2）のテスト。"""

from __future__ import annotations

import pytest

from curioquest.domain.modes import LEARNING_MODES, LearningMode, learning_mode


def test_2つの学びモードが決まった順序で並ぶ():
    assert [mode.id for mode in LEARNING_MODES] == [
        LearningMode.DIALOGUE,
        LearningMode.PROGRAMMING,
    ]


def test_各モードが表示名と説明と画面パスを持つ():
    for mode in LEARNING_MODES:
        assert mode.display_name
        assert mode.description
        assert mode.path.startswith("/")
        assert mode.icon


def test_どちらのモードも年齢による制限情報を持たない():
    # モード定義に大人・子どもの区別や利用可否のフラグを置いていないこと。
    field_names = set(LEARNING_MODES[0].__dataclass_fields__)
    assert field_names == {"id", "display_name", "short_label", "description", "path", "icon"}


def test_識別子からモードを引ける():
    assert learning_mode("programming").display_name == "プログラミング学習モード"
    assert learning_mode(LearningMode.DIALOGUE).path == "/"


def test_未知の識別子はValueError():
    with pytest.raises(ValueError):
        learning_mode("grownup")
