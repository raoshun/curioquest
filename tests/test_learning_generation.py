"""動的な学習相談とコース生成のテスト。"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from curioquest.api import create_app
from curioquest.api.deps import AppComponents
from curioquest.db.database import Database
from curioquest.db.seed import seed_default_data
from curioquest.db.store import DataStore
from curioquest.engine import DialogueEngine
from curioquest.learn.advisor import AdvisorReply, AdvisorTurn, LearningAdvisor
from curioquest.learn.coursegen import (
    LESSON_ATTEMPTS,
    CourseGenerator,
    LessonCellsOutput,
    LessonValidationError,
    SyllabusConversationOutput,
    SyllabusDesigner,
    SyllabusOutput,
    SyllabusTurn,
)
from curioquest.learn.materials import course_from_dict
from curioquest.llm.base import LLMError
from curioquest.llm.fake import FakeLLM
from curioquest.llm.structured import (
    Completed,
    FakeStructuredLLM,
    PydAIStructuredLLM,
    ReplyDelta,
    ReplyFragmentExtractor,
    ThoughtDelta,
)
from curioquest.search.base import SearchResult
from curioquest.search.fake import FakeSearch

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


def _syllabus_obj() -> SyllabusOutput:
    return SyllabusOutput.model_validate(_syllabus())


def _syllabus_turn(confirmed: bool = False) -> dict:
    return {
        "reply": "こんな感じはどうかな？ 変えたいところはある？",
        "confirmed": confirmed,
        "syllabus": _syllabus(),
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


def _search_results() -> list[SearchResult]:
    return [
        SearchResult(
            title="pandas 公式チュートリアル",
            url="https://pandas.pydata.org/docs/user_guide/10min.html",
            snippet="DataFrame の作成と集計を 10 分で学ぶ。",
        ),
        SearchResult(
            title="pandas.groupby 入門",
            url="https://example.com/groupby",
            snippet="",
        ),
    ]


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


def test_advisor_receives_web_search_tool() -> None:
    structured = FakeStructuredLLM([{"reply": "ちょっと調べてみるね", "ready": False}])
    search = FakeSearch(results=_search_results())
    LearningAdvisor(structured, search).converse(HISTORY)

    call = structured.calls[0]
    assert [tool.name for tool in call["tools"]] == ["web_search"]
    assert "web_search ツール" in str(call["system"])

    result = call["tools"][0].function("copilot-sdk pip")
    assert search.queries == ["copilot-sdk pip"]
    assert "https://pandas.pydata.org/docs/user_guide/10min.html" in result
    assert "pandas 公式チュートリアル" in result
    assert "未検証" in result


def test_advisor_search_tool_failure_is_text() -> None:
    structured = FakeStructuredLLM([{"reply": "検索だめだった", "ready": False}])
    LearningAdvisor(structured, FakeSearch(fail=True)).converse(HISTORY)

    tool = structured.calls[0]["tools"][0]
    assert "検索に失敗" in tool.function("何か")


def test_advisor_without_search_has_no_tools() -> None:
    structured = FakeStructuredLLM([{"reply": "こんにちは", "ready": False}])
    LearningAdvisor(structured).converse(HISTORY)

    call = structured.calls[0]
    assert call["tools"] == []
    assert "web_search ツール" not in str(call["system"])


def test_web_search_tool_works_in_real_agent_loop() -> None:
    """pydantic-ai の実行ループで web_search -> 結果参照 -> 構造化回答が成立する。

    FakeStructuredLLM は Agent ループを通さないため、PromptedOutput とツールの
    互換性はこのテストで保証する（pydantic-ai のアップデート対策）。
    """
    import json

    from curioquest.search.agent_tools import create_search_tools

    turns = {"n": 0}

    async def model_fn(messages, info):
        turns["n"] += 1
        if turns["n"] == 1:
            call = ToolCallPart("web_search", {"query": "copilot-sdk pip"})
            return ModelResponse(parts=[call], model_name="fake")
        payload = {"answer": "https://example.org/pypi を参照できた"}
        return ModelResponse(parts=[TextPart(json.dumps(payload))], model_name="fake")

    class Answer(BaseModel):
        answer: str

    search = FakeSearch(
        results=[
            SearchResult(title="copilot-sdk", url="https://example.org/pypi", snippet="SDK 抜粋")
        ]
    )
    agent = Agent(
        FunctionModel(model_fn),
        output_type=PromptedOutput(Answer),
        tools=list(create_search_tools(search)),
    )
    output = agent.run_sync("pip パッケージ名を調べて")
    assert search.queries == ["copilot-sdk pip"]
    assert "example.org" in output.output.answer


def test_course_generator_creates_independent_lessons_and_progress() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    progress: list[tuple[int, int, str]] = []
    course = CourseGenerator(structured).generate(
        BRIEF, HISTORY, _syllabus_obj(), lambda *args: progress.append(args)
    )
    assert course.title == "pandasでデータを集計しよう"
    assert len(course.lessons) == 3
    assert all(any(cell.kind == "code" for cell in lesson.cells) for lesson in course.lessons)
    assert progress[0][:2] == (0, 3)
    assert "シラバス確定" in progress[0][2]
    assert progress[-1][:2] == (3, 3)
    assert all(call["output_model"] is LessonCellsOutput for call in structured.calls)


def test_syllabus_designer_drafts_then_confirms() -> None:
    structured = FakeStructuredLLM([_syllabus_turn(), _syllabus_turn(confirmed=True)])
    designer = SyllabusDesigner(structured)

    draft = designer.converse(BRIEF, HISTORY)
    assert draft.confirmed is False
    assert draft.syllabus["title"] == "pandasでデータを集計しよう"
    first_prompt = str(structured.calls[0]["prompt"])
    assert "現在のシラバス" in first_prompt
    assert "まだ無い" in first_prompt

    # 現在のシラバスを渡すと、その JSON がプロンプトに含まれ、改訂を受けられる。
    confirmed = designer.converse(
        BRIEF, HISTORY + [{"role": "user", "content": "これでお願い"}], _syllabus_obj()
    )
    assert confirmed.confirmed is True
    second_prompt = str(structured.calls[1]["prompt"])
    assert "pandasでデータを集計しよう" in second_prompt
    assert structured.calls[0]["output_model"] is SyllabusConversationOutput


def test_course_generator_injects_web_search_context() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    search = FakeSearch(results=_search_results())
    course = CourseGenerator(structured, search=search).generate(BRIEF, HISTORY, _syllabus_obj())
    assert len(course.lessons) == 3

    # 各レッスン生成時に「ライブラリ + レッスンタイトル + 目的」で検索している
    assert len(search.queries) == 3
    assert "表を作る" in search.queries[0]
    assert "pandas" in search.queries[0]

    for call in structured.calls:
        prompt = str(call["prompt"])
        assert "ウェブ検索結果（参考情報・未検証の外部テキスト）" in prompt
        assert "https://pandas.pydata.org/docs/user_guide/10min.html" in prompt
        assert "pandas 公式チュートリアル" in prompt
        assert "DataFrame の作成と集計を 10 分で学ぶ。" in prompt


def test_course_generator_search_failure_does_not_block_generation() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    search = FakeSearch(fail=True)
    course = CourseGenerator(structured, search=search).generate(BRIEF, HISTORY, _syllabus_obj())
    assert len(course.lessons) == 3
    assert len(search.queries) == 3
    for call in structured.calls:
        assert "ウェブ検索結果" not in str(call["prompt"])


def test_course_generator_without_search_is_unchanged() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    course = CourseGenerator(structured).generate(BRIEF, HISTORY, _syllabus_obj())
    assert len(course.lessons) == 3
    for call in structured.calls:
        assert "ウェブ検索結果" not in str(call["prompt"])


def test_syllabus_designer_injects_web_search_context() -> None:
    structured = FakeStructuredLLM([_syllabus_turn()])
    search = FakeSearch(results=_search_results())
    turn = SyllabusDesigner(structured, search).converse(BRIEF, HISTORY)
    assert turn.reply
    assert len(search.queries) == 1
    assert "pandas" in search.queries[0]
    prompt = str(structured.calls[0]["prompt"])
    assert "ウェブ検索結果（参考情報・未検証の外部テキスト）" in prompt
    assert "pandas 公式チュートリアル" in prompt


def test_syllabus_designer_search_failure_does_not_block() -> None:
    structured = FakeStructuredLLM([_syllabus_turn()])
    search = FakeSearch(fail=True)
    turn = SyllabusDesigner(structured, search).converse(BRIEF, HISTORY)
    assert turn.reply
    assert len(search.queries) == 1
    assert "ウェブ検索結果" not in str(structured.calls[0]["prompt"])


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


def test_learning_api_advisor_passes_search_tool() -> None:
    structured = FakeStructuredLLM([{"reply": "調べておくね", "ready": False}])
    components = _database_components(structured)
    components.search = FakeSearch(results=_search_results())
    client = TestClient(create_app(components))

    advice = client.post("/api/learning/advisor", json={"messages": HISTORY})
    assert advice.status_code == 200
    assert [tool.name for tool in structured.calls[0]["tools"]] == ["web_search"]


def test_learning_api_advises_designs_syllabus_then_generates() -> None:
    structured = FakeStructuredLLM(
        [
            {"reply": "pandasを学ぶコースを作ろうか？", "ready": True, "brief": BRIEF},
            _syllabus_turn(),
            _syllabus_turn(confirmed=True),
            _lesson_cells(),
            _lesson_cells(),
            _lesson_cells(),
        ]
    )
    client = TestClient(create_app(_database_components(structured)))

    advice = client.post("/api/learning/advisor", json={"messages": HISTORY})
    assert advice.status_code == 200
    assert advice.json()["ready"] is True

    # シラバス相談は会話を行き来しながら最新版を受け取る。
    draft = client.post("/api/learning/syllabus", json={"brief": BRIEF, "messages": HISTORY})
    assert draft.status_code == 200
    assert draft.json()["confirmed"] is False
    assert draft.json()["syllabus"] == _syllabus()

    confirmed = client.post(
        "/api/learning/syllabus",
        json={
            "brief": BRIEF,
            "messages": HISTORY + [{"role": "user", "content": "これでお願い"}],
            "syllabus": draft.json()["syllabus"],
        },
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["confirmed"] is True

    created = client.post(
        "/api/learning/courses",
        json={"brief": BRIEF, "messages": HISTORY, "syllabus": _syllabus()},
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


def test_learning_api_rejects_course_without_confirmed_syllabus() -> None:
    client = TestClient(create_app(_database_components(FakeStructuredLLM())))
    response = client.post("/api/learning/courses", json={"brief": BRIEF, "messages": HISTORY})
    assert response.status_code == 422


def test_learning_api_uses_search_provider_for_generation() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    search = FakeSearch(results=_search_results())
    components = _database_components(structured)
    components.search = search
    client = TestClient(create_app(components))

    created = client.post(
        "/api/learning/courses",
        json={"brief": BRIEF, "messages": HISTORY, "syllabus": _syllabus()},
    )
    assert created.status_code == 202
    job = client.get(f"/api/learning/courses/jobs/{created.json()['jobId']}")
    assert job.json()["status"] == "done"
    # 確定シラバスのレッスン 3 本それぞれの生成時に検索している
    assert len(search.queries) == 3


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

    structured = _FlakyStructured([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    course = CourseGenerator(structured).generate(BRIEF, HISTORY, _syllabus_obj())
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
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    client = TestClient(create_app(_database_components(structured, Database(db_file))))
    created = client.post(
        "/api/learning/courses",
        json={"brief": BRIEF, "messages": HISTORY, "syllabus": _syllabus()},
    )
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
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    original = CourseGenerator(structured).generate(BRIEF, HISTORY, _syllabus_obj())
    restored = course_from_dict(original.to_dict())
    assert restored.to_dict() == original.to_dict()


# --- ストリーミング（thinking / reply 差分） ---------------------------------


def test_reply_fragment_extractor_decodes_and_stops() -> None:
    extractor = ReplyFragmentExtractor()
    emitted = extractor.feed('{"reply":"こんにちは。\\n\\"次\\"はどう？","ready":true}')
    assert emitted == 'こんにちは。\n"次"はどう？'
    # 閉じ引用符より以降は reply ではないので出力しない。
    assert extractor.feed('{"reply":"無視"}') == ""


def test_reply_fragment_extractor_handles_split_needle_and_unicode() -> None:
    extractor = ReplyFragmentExtractor()
    # needle が chunk に分かれても検出し、サロゲートペアを復元する。
    assert extractor.feed('{"repl') == ""
    assert extractor.feed('y":"\\ud83d\\ude04次') == "\ud83d\ude04次"
    # エスケープ途中での chunk 跨界。
    assert extractor.feed("\\n") == "\n"
    assert extractor.feed('"}') == ""


def test_pydai_complete_stream_yields_thought_then_reply_then_completed() -> None:
    def sse(events: list[dict]) -> str:
        frames = [f"data: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events]
        return "".join(frames) + "data: [DONE]\n\n"

    body = sse(
        [
            {"choices": [{"delta": {"reasoning_content": "まず目標を確認"}}]},
            {"choices": [{"delta": {"reasoning_content": "しつつ助言を考える"}}]},
            {"choices": [{"delta": {"content": '{"reply":"集計から'}}]},
            {"choices": [{"delta": {"content": '始めよう。","ready":false}'}}]},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        payload = json.loads(request.content)
        assert payload["stream"] is True
        return httpx.Response(200, text=body)

    llm = PydAIStructuredLLM(
        base_url="http://llm.test/v1",
        model_name="qwen2.5",
        transport=httpx.MockTransport(handler),
    )
    events = list(llm.complete_stream(AdvisorReply, system="s", prompt="p"))

    thoughts = "".join(e.text for e in events if isinstance(e, ThoughtDelta))
    replies = "".join(e.text for e in events if isinstance(e, ReplyDelta))
    assert thoughts == "まず目標を確認しつつ助言を考える"
    assert replies == "集計から始めよう。"
    assert isinstance(events[-1], Completed)
    result = events[-1].result
    assert isinstance(result, AdvisorReply)
    assert result.reply == "集計から始めよう。"
    assert result.ready is False


def test_pydai_complete_stream_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad")

    llm = PydAIStructuredLLM(
        base_url="http://llm.test/v1",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMError) as excinfo:
        list(llm.complete_stream(AdvisorReply, system="s", prompt="p"))
    assert excinfo.value.status_code == 400


def test_pydai_complete_stream_requires_base_url() -> None:
    with pytest.raises(LLMError, match="base_url"):
        list(PydAIStructuredLLM().complete_stream(AdvisorReply, system="s", prompt="p"))


def test_advisor_converse_stream_ends_with_advisor_turn() -> None:
    structured = FakeStructuredLLM(
        [{"reply": "pandasを学ぶコースを作ろうか？", "ready": True, "brief": BRIEF}],
        stream_chunk_size=8,
    )
    events = list(LearningAdvisor(structured).converse_stream(HISTORY))
    assert any(isinstance(event, ReplyDelta) for event in events)
    turn = events[-1].result
    assert isinstance(turn, AdvisorTurn)
    assert turn.ready is True
    assert turn.reply == "pandasを学ぶコースを作ろうか？"


def test_syllabus_designer_converse_stream_ends_with_syllabus_turn() -> None:
    structured = FakeStructuredLLM([_syllabus_turn(confirmed=True)], stream_chunk_size=10)
    events = list(SyllabusDesigner(structured).converse_stream(BRIEF, HISTORY))
    assert any(isinstance(event, ReplyDelta) for event in events)
    turn = events[-1].result
    assert isinstance(turn, SyllabusTurn)
    assert turn.confirmed is True
    assert turn.syllabus is not None


def _stream_events(response) -> list[dict]:
    """SSE 本文から data: 行の中身だけを JSON パースして返す。"""
    frames = []
    for block in response.text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                frames.append(json.loads(line[len("data: ") :]))
    return frames


def test_learning_api_advisor_stream_sse() -> None:
    structured = FakeStructuredLLM(
        [{"reply": "pandasを学ぶコースを作ろうか？", "ready": True, "brief": BRIEF}]
    )
    client = TestClient(create_app(_database_components(structured)))
    response = client.post("/api/learning/advisor/stream", json={"messages": HISTORY})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = _stream_events(response)
    assert [frame["type"] for frame in frames] == ["delta", "delta", "turn"]
    assert "".join(frame["text"] for frame in frames if frame["type"] == "delta") == (
        "pandasを学ぶコースを作ろうか？"
    )
    turn = frames[-1]["turn"]
    assert turn["ready"] is True
    assert turn["brief"] == BRIEF


def test_learning_api_syllabus_stream_sse() -> None:
    structured = FakeStructuredLLM([_syllabus_turn()])
    client = TestClient(create_app(_database_components(structured)))
    response = client.post(
        "/api/learning/syllabus/stream", json={"brief": BRIEF, "messages": HISTORY}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = _stream_events(response)
    assert frames[-1]["type"] == "turn"
    assert frames[-1]["turn"]["confirmed"] is False
    assert frames[-1]["turn"]["syllabus"] == _syllabus()


def test_learning_api_stream_requires_streaming_structured() -> None:
    # structured 無しは 503。
    client = TestClient(create_app(_database_components(None)))
    no_structured = client.post("/api/learning/advisor/stream", json={"messages": HISTORY})
    assert no_structured.status_code == 503

    # complete_stream を持たない structured でも 503。
    class _NoStreamStructured:
        def complete(self, output_model, **kwargs):
            raise LLMError("使われません")

    client = TestClient(create_app(_database_components(_NoStreamStructured())))
    response = client.post("/api/learning/advisor/stream", json={"messages": HISTORY})
    assert response.status_code == 503


def _failed_validation_feedback_prompt(structured: FakeStructuredLLM) -> str | None:
    """修復再生成に使われたプロンプトがあれば返す。"""
    for call in structured.calls:
        if "前回の実行で出た問題" in call["prompt"]:
            return call["prompt"]
    return None


def test_generator_validates_every_lesson_before_adopting() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    observed: list[int] = []

    def validator(cells) -> str | None:
        observed.append(len(cells))
        return None

    course = CourseGenerator(structured, validator).generate(BRIEF, HISTORY, _syllabus_obj())
    assert len(course.lessons) == 3
    assert observed == [len(_lesson_cells()["cells"])] * 3


def test_generator_regenerates_lesson_when_validation_fails() -> None:
    # 1 レッスン目の 1 回目の実行検証だけ失敗し、修復再生成で通る。
    structured = FakeStructuredLLM(
        [_lesson_cells(), _lesson_cells(), _lesson_cells(), _lesson_cells()]
    )
    calls = {"count": 0}

    def validator(cells) -> str | None:
        calls["count"] += 1
        if calls["count"] == 1:
            return "2 番目のコードセルが実行に失敗しました: KeyError: 'price'"
        return None

    course = CourseGenerator(structured, validator).generate(BRIEF, HISTORY, _syllabus_obj())
    assert len(course.lessons) == 3
    assert calls["count"] == 4  # 3 レッスンの検証 + 1 回目の修復再検証
    prompt = _failed_validation_feedback_prompt(structured)
    assert prompt is not None
    assert "実行検証の結果" in prompt
    assert "KeyError: 'price'" in prompt


def test_generator_gives_up_after_max_attempts() -> None:
    responses = [_lesson_cells() for _ in range(LESSON_ATTEMPTS)]
    structured = FakeStructuredLLM(responses)
    attempts: list[int] = []

    def validator(cells) -> str | None:
        attempts.append(1)
        return "2 番目のコードセルが実行に失敗しました: NameError: df"

    with pytest.raises(LessonValidationError, match="エラーが解消できませんでした"):
        CourseGenerator(structured, validator).generate(BRIEF, HISTORY, _syllabus_obj())
    assert len(attempts) == LESSON_ATTEMPTS


def _generate_course(client: TestClient, headers: dict[str, str] | None = None) -> str:
    """コース生成ジョブを回して courseId を返す。"""
    created = client.post(
        "/api/learning/courses",
        json={"brief": BRIEF, "messages": HISTORY, "syllabus": _syllabus()},
        headers=headers or {},
    )
    job = client.get(f"/api/learning/courses/jobs/{created.json()['jobId']}").json()
    assert job["status"] == "done"
    return str(job["courseId"])


def test_generated_course_owned_by_account() -> None:
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    components = _database_components(structured)
    client = TestClient(create_app(components))
    components.store.create_child(components.family_id, "はるか", child_id="acct-haruka")
    components.store.create_child(components.family_id, "れん", child_id="acct-ren")
    headers = {"X-CurioQuest-Account": "acct-haruka"}

    course_id = _generate_course(client, headers)

    # 生成者.from は見える。匿名や他のアカウントには存在しないのと同じ
    assert client.get(f"/api/learning/courses/{course_id}", headers=headers).status_code == 200
    assert client.get(f"/api/learning/courses/{course_id}").status_code == 404
    assert (
        client.get(
            f"/api/learning/courses/{course_id}",
            headers={"X-CurioQuest-Account": "acct-ren"},
        ).status_code
        == 404
    )

    def visible_ids(hdr: dict[str, str] | None = None) -> list[str]:
        resp = client.get("/api/learning/materials", headers=hdr or {})
        return [item["id"] for item in resp.json()["materials"]]

    assert course_id in visible_ids(headers)
    assert course_id not in visible_ids()
    assert course_id not in visible_ids({"X-CurioQuest-Account": "acct-ren"})


def test_anonymous_course_visible_to_accounts() -> None:
    """ヘッダなしで生成したコースは共有教材としてどのアカウントからも見える。"""
    structured = FakeStructuredLLM([_lesson_cells(), _lesson_cells(), _lesson_cells()])
    components = _database_components(structured)
    client = TestClient(create_app(components))
    components.store.create_child(components.family_id, "はるか", child_id="acct-haruka")

    course_id = _generate_course(client)

    resp = client.get(
        "/api/learning/materials", headers={"X-CurioQuest-Account": "acct-haruka"}
    )
    assert course_id in [item["id"] for item in resp.json()["materials"]]
    assert client.get(
        f"/api/learning/courses/{course_id}", headers={"X-CurioQuest-Account": "acct-haruka"}
    ).status_code == 200
