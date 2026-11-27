"""scikit-learn カリキュラム（learn/curriculum.py）のテスト。

構造の妥当性に加えて、「全コードセルを上から順に実行したら成功する」ことと、
「各レッスンだけを実行しても成功する（= レッスンへ直接飛べる）」ことを
本物のカーネルで検証する。
"""

from __future__ import annotations

import importlib.util

import pytest

from curioquest.learn import SKLEARN_COURSE
from curioquest.learn.kernel import PythonKernel

needs_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None,
    reason="scikit-learn がない（uv sync --extra learn してね）",
)


def test_course_shape() -> None:
    data = SKLEARN_COURSE.to_dict()
    assert data["title"] and data["description"]
    assert len(data["lessons"]) >= 5
    lesson_ids = [lesson["id"] for lesson in data["lessons"]]
    assert len(lesson_ids) == len(set(lesson_ids))
    for lesson in data["lessons"]:
        assert lesson["id"] and lesson["title"] and lesson["objective"]
        assert lesson["cells"], "レッスンには必ずセルを入れる"
        kinds = {cell["kind"] for cell in lesson["cells"]}
        assert kinds <= {"markdown", "code"}
        assert "code" in kinds, "コードセルが 1 つもないレッスンはおかしい"


def test_markdown_cells_use_allowed_syntax() -> None:
    """UI の簡易レンダリングは軽い記法しか知らないので、逸脱を防ぐ。"""
    for lesson in SKLEARN_COURSE.lessons:
        for cell in lesson.cells:
            if cell.kind != "markdown":
                continue
            for line in cell.source.splitlines():
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    assert stripped.startswith(("## ", "### ")), f"見出しは ## / ### のみ: {line}"


def _code_cells():
    for lesson in SKLEARN_COURSE.lessons:
        for cell in lesson.cells:
            if cell.kind == "code":
                yield lesson.id, cell


@needs_sklearn
def test_all_code_cells_run_in_order() -> None:
    """全コードセルを 1 セッションで順実行すると全部 ok になること。

    シナリオ本編（IRIS を触りながら KNN -> 評価 -> 過学習 -> パイプライン）の
    リグレッションテスト。レッスン間の変数依存もこれで保証される。
    """
    kernel = PythonKernel(timeout_seconds=120.0)
    kernel.start()
    try:
        for lesson_id, cell in _code_cells():
            result = kernel.execute(cell.source)
            assert result.ok, f"{lesson_id} のセルが失敗: {result.error[:500]}"
    finally:
        kernel.close()


@needs_sklearn
@pytest.mark.parametrize("lesson", SKLEARN_COURSE.lessons, ids=lambda x: x.id)
def test_lesson_runs_standalone(lesson) -> None:
    """各レッスンだけをまっさらなカーネルで順実行しても成功すること。

    UI ではレッスンタブから任意のレッスンへ直接飛べるので、
    前のレッスンの変数に依存してはいけない（各レッスンが自己完結）。
    """
    kernel = PythonKernel(timeout_seconds=120.0)
    kernel.start()
    try:
        for cell in lesson.cells:
            if cell.kind != "code":
                continue
            result = kernel.execute(cell.source)
            assert result.ok, f"{lesson.id} のセルが失敗: {result.error[:500]}"
    finally:
        kernel.close()
