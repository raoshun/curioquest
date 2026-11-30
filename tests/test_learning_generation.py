"""動的な学習相談とコース生成のテスト。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from curioquest.api import create_app
from curioquest.api.deps import AppComponents
from curioquest.db.database import Database
from curioquest.db.seed import seed_default_data
from curioquest.db.store import DataStore
from curioquest.engine import DialogueEngine
from curioquest.learn.advisor import AdvisorReply, LearningAdvisor
from curioquest.learn.coursegen import CourseGenerator, LessonCellsOutput, SyllabusOutput
from curioquest.learn.materials import course_from_dict
from curioquest.llm.base import LLMError
from curioquest.llm.fake import FakeLLM
from curioquest.llm.structured import FakeStructuredLLM

BRIEF = {"library": "pandas", "goal": "CSVの集計をしたい", "level": "初めて"}
HISTORY = [
    {"role": "user", "content": "pandasでCSVを集計したい"},
    {"role": "assistant", "content": "Pythonの経験はどれくらい？"},
    {"role": "user", "content": "初めて"},
]


def _syllabus() -> dict:
    return {
        "title": "pandasでデータを集計しよう",
        "description": "表データの読み込みから集計までを試します。",
        "lessons": [
            {"id": "start", "title": "表を作る", "objective": "DataFrameを作る"},
            {"id": "select", "title": "データを選ぶ", "objective": "列を選択する"},
            {"id": "summary", "title": "集計する", "objective": "値を集計する"},
        ],
    }


def _lesson_cells() -> dict:
    return {
        "cells": [
            {"kind": "markdown", "source": "## 表を試そう"},
            {"kind": "code", "source": "print('pandas')"},
            {"kind": "markdown", "source": "もう一つ確認しよう"},
            {"kind": "code", "source": "print('集計')"},
            {"kind": "markdown", "source": "まとめとチャレンジ"},
        ]
    }


def _database_components(
    structured: FakeStructuredLLM, db: Database | None = None
) -> AppComponents:
    db = db or Database.in_memory()
    db.init_schema()
    store = DataStore(db)
    family_id = seed_default_data(store)
    engine = DialogueEngine(store=store, llm=FakeLLM())
    return AppComponents(
        store=store,
        engine=engine,
        family_id=family_id,
        structured=structured,
        db=db,
    )


def test_advisor_returns_structured_brief() -> None:
    structured = FakeStructuredLLM(
        [
            {
                "reply": "いいね。pandasで集計するコースを作ろうか？",
                "ready": True,
                "brief": BRIEF,
            }
        ]
    )
    turn = LearningAdvisor(structured).converse(HISTORY)
    assert turn.ready is True
    assert turn.brief == BRIEF
    assert "pandas" in turn.reply
    assert structured.calls[0]["output_model"] is AdvisorReply
    assert "初めて" in str(structured.calls[0]["prompt"])


def test_course_generator_creates_independent_lessons_and_progress() -> None:
    structured = FakeStructuredLLM([_syllabus(), _lesson_cells(), _lesson_cells(), _lesson_cells()])
    progress: list[tuple[int, int, str]] = []
    course = CourseGenerator(structured).generate(
        BRIEF, HISTORY, lambda *args: progress.append(args)
    )
    assert course.title == "pandasでデータを集計しよう"
    assert len(course.lessons) == 3
    assert all(any(cell.kind == "code" for cell in lesson.cells) for lesson in course.lessons)
    assert progress[0][:2] == (0, 3)
    assert progress[-1][:2] == (3, 3)
    assert structured.calls[0]["output_model"] is SyllabusOutput
    assert all(call["output_model"] is LessonCellsOutput for call in structured.calls[1:])


def test_lesson_output_model_rejects_invalid_cell_order() -> None:
    with pytest.raises(ValidationError):
        LessonCellsOutput.model_validate(
            {
                "cells": [
                    {"kind": "markdown", "source": "はじめに"},
                    {"kind": "markdown", "source": "続き"},
                    {"kind": "code", "source": "print(1)"},
                    {"kind": "markdown", "source": "まとめ"},
                ]
            }
        )


def test_learning_api_advises_generates_and_returns_course() -> None:
    structured = FakeStructuredLLM(
        [
            {"reply": "pandasを学ぶコースを作ろうか？", "ready": True, "brief": BRIEF},
            _syllabus(),
            _lesson_cells(),
            _lesson_cells(),
            _lesson_cells(),
        ]
    )
    client = TestClient(create_app(_database_components(structured)))

    advice = client.post("/api/learning/advisor", json={"messages": HISTORY})
    assert advice.status_code == 200
    assert advice.json()["ready"] is True

    created = client.post(
        "/api/learning/courses",
        json={"brief": BRIEF, "messages": HISTORY},
    )
    assert created.status_code == 202
    job_id = created.json()["jobId"]
    job = client.get(f"/api/learning/courses/jobs/{job_id}")
    assert job.status_code == 200
    assert job.json()["status"] == "done"
    assert job.json()["progress"]["done"] == 3

    course = client.get(f"/api/learning/courses/{job.json()['courseId']}")
    assert course.status_code == 200
    assert len(course.json()["lessons"]) == 3


def test_learning_api_rejects_unknown_course() -> None:
    client = TestClient(create_app(_database_components(FakeStructuredLLM())))
    assert client.get("/api/learning/courses/missing").status_code == 404


def test_course_generator_retries_failed_lesson() -> None:
    class _FlakyStructured(FakeStructuredLLM):
        """1 回目のレッスン生成だけ失敗する LLM。"""

        def __init__(self, responses: list) -> None:
            super().__init__(responses)
            self._failed_once = False

        def complete(self, output_model, **kwargs):
            if output_model is LessonCellsOutput and not self._failed_once:
                self._failed_once = True
                raise LLMError("構造化 LLM の応答を取得できません: Request timed out.")
            return super().complete(output_model, **kwargs)

    structured = _FlakyStructured([_syllabus(), _lesson_cells(), _lesson_cells(), _lesson_cells()])
    course = CourseGenerator(structured).generate(BRIEF, HISTORY)
    assert len(course.lessons) == 3


def test_materials_list_leads_with_builtin_course() -> None:
    client = TestClient(create_app(_database_components(FakeStructuredLLM())))
    response = client.get("/api/learning/materials")
    assert response.status_code == 200
    materials = response.json()["materials"]
    assert materials[0]["id"] == "static"
    assert materials[0]["static"] is True


def test_generated_material_persists_across_restarts(tmp_path) -> None:
    db_file = str(tmp_path / "materials.db")
    structured = FakeStructuredLLM([_syllabus(), _lesson_cells(), _lesson_cells(), _lesson_cells()])
    client = TestClient(create_app(_database_components(structured, Database(db_file))))
    created = client.post("/api/learning/courses", json={"brief": BRIEF, "messages": HISTORY})
    job = client.get(f"/api/learning/courses/jobs/{created.json()['jobId']}").json()
    assert job["status"] == "done"
    course_id = job["courseId"]

    # 「再起動後」を模して同じ DB ファイルから新しいアプリを組み立てる
    restarted = TestClient(create_app(_database_components(FakeStructuredLLM(), Database(db_file))))
    materials = restarted.get("/api/learning/materials").json()["materials"]
    saved = [item for item in materials if item["id"] == course_id]
    assert saved == [
        {
            "id": course_id,
            "title": "pandasでデータを集計しよう",
            "description": "表データの読み込みから集計までを試します。",
            "library": "pandas",
            "lessonCount": 3,
            "createdAt": saved[0]["createdAt"],
            "static": False,
        }
    ]
    course = restarted.get(f"/api/learning/courses/{course_id}")
    assert course.status_code == 200
    assert len(course.json()["lessons"]) == 3
    assert restarted.get("/api/learning/courses/missing").status_code == 404


def test_course_from_dict_round_trip() -> None:
    structured = FakeStructuredLLM([_syllabus(), _lesson_cells(), _lesson_cells(), _lesson_cells()])
    original = CourseGenerator(structured).generate(BRIEF, HISTORY)
    restored = course_from_dict(original.to_dict())
    assert restored.to_dict() == original.to_dict()
