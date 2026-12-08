"""scikit-learn インタラクティブ学習 API。

ノートブック風の UI（/learn）から呼ばれる、カリキュラム取得と
カーネルセッション操作を提供する。教材作成は
アドバイザー相談 → シラバス相談（会話で確定） → レッスン生成 の順で進む。
重たいセル実行（学習は数秒かかる）は
スレッドプールで実行し、イベントループを止めない。

家族向けホーム LAN 利用を想定した機能で、カーネルはサーバー権限で
任意の Python を実行する点に注意（learn/kernel.py の docstring 参照）。
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import logging
import queue
import threading
from collections.abc import Iterator, Mapping
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from curioquest.api.deps import API, AppComponents, cq
from curioquest.db.store import NotFound
from curioquest.learn import SKLEARN_COURSE, CellResult
from curioquest.learn.advisor import LearningAdvisor
from curioquest.learn.coursegen import (
    CourseGenerator,
    GeneratedCourses,
    LessonValidationError,
    LessonValidator,
    SyllabusDesigner,
    SyllabusOutput,
    _Job,
)
from curioquest.learn.environments import KernelEnvironments
from curioquest.learn.kernel import KernelDied
from curioquest.learn.materials import LearningMaterials
from curioquest.learn.sessions import LearningSessions
from curioquest.learn.validator import KernelLessonValidator
from curioquest.llm.base import LLMError
from curioquest.llm.structured import Completed, ReplyDelta, StreamEvent, StructuredLLM
from curioquest.search.base import WebSearchProvider

logger = logging.getLogger("curioquest.api.learning")

# 1 セル分のコードとして許す最大長。誤って巨大な貼り付けを弾くための緩和策。
MAX_CELL_CHARS = 20_000


class CellIn(BaseModel):
    code: str = Field(min_length=1, max_length=MAX_CELL_CHARS)


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10_000)


class AdvisorIn(BaseModel):
    messages: list[ConversationMessage] = Field(max_length=40)


class SyllabusIn(BaseModel):
    brief: dict[str, str]
    messages: list[ConversationMessage] = Field(max_length=40)
    # 相談中に確定しつつあるシラバス。最初は None、以降は毎回最新のものを送る。
    syllabus: SyllabusOutput | None = None


class CourseIn(BaseModel):
    brief: dict[str, str]
    messages: list[ConversationMessage] = Field(max_length=40)
    # 会話で確定したシラバス。これが無い状態でコース生成は始めない。
    syllabus: SyllabusOutput


class SessionIn(BaseModel):
    # 教材が教えるライブラリ。指定するとそのライブラリを import できる
    # カーネル環境を選ぶ (無ければ 409 → UI が環境準備を進める)。
    library: str | None = Field(default=None, max_length=100)


class EnvironmentIn(BaseModel):
    library: str = Field(min_length=1, max_length=100)


def sklearn_available() -> bool:
    """カーネルと同じ Python インタプリタで import できるかを調べる。"""
    return importlib.util.find_spec("sklearn") is not None


def add_learning_routes(
    app: FastAPI,
    components: AppComponents | None = None,
    learn_environments: KernelEnvironments | None = None,
    lesson_validator: LessonValidator | None = None,
) -> None:
    """学習 API とセッション管理をアプリに取り付ける。

    components.db がある場合、生成した教材は SQLite に恒久保存され、
    再起動後も `/learning/materials` 一覧から復習できる。
    lesson_validator を渡すとレッスン生成の実行検証を差し替えられる
    (既定は KernelLessonValidator で、実際にコードを実行して確認する)。
    """
    sessions = LearningSessions()
    app.state.learning_sessions = sessions
    environments = learn_environments or KernelEnvironments()
    app.state.learn_environments = environments
    db = components.db if components is not None else None
    materials = LearningMaterials(db) if db is not None else None
    generated_courses = GeneratedCourses(materials=materials)
    app.state.generated_courses = generated_courses
    # Starlette 1.10 には on_shutdown がないので、プロセス終了時の後始末として atexit を使う。
    # （呼ばれなくても GC で idle セッションは回収される）
    atexit.register(sessions.close_all)

    @app.get(f"{API}/learning/health")
    def learning_health() -> dict[str, bool]:
        """学習機能がこのインストールで使えるかの確認。"""
        return {
            "sklearn": importlib.util.find_spec("sklearn") is not None,
            "pandas": importlib.util.find_spec("pandas") is not None,
            "matplotlib": importlib.util.find_spec("matplotlib") is not None,
        }

    @app.get(f"{API}/learning/curriculum")
    def learning_curriculum() -> dict:
        """コースとレッスン（全セル）を一括で返す。"""
        return SKLEARN_COURSE.to_dict()

    @app.get(f"{API}/learning/materials")
    def learning_materials(request: Request) -> dict:
        """復習できる教材一覧。scikit-learn の静态コースを先頭に返す。

        利用アカウント (ヘッダ) の場合はそのアカウントの教材 + 共有教材、
        無しの場合は共有教材 (レガシー含む) のみを返す。
        """
        static_entry = {
            "id": "static",
            "title": SKLEARN_COURSE.title,
            "description": SKLEARN_COURSE.description,
            "library": SKLEARN_COURSE.library,
            "lessonCount": len(SKLEARN_COURSE.lessons),
            "createdAt": None,
            "static": True,
        }
        materials = generated_courses.list_materials(viewer=_account(request))
        return {"materials": [static_entry, *materials]}

    @app.post(f"{API}/learning/advisor")
    async def learning_advisor(body: AdvisorIn, request: Request) -> dict:
        structured = _require_structured(request)
        history = [message.model_dump() for message in body.messages]
        try:
            turn = await run_in_threadpool(
                LearningAdvisor(structured, cq(request).search).converse, history
            )
        except LLMError as exc:
            logger.warning("学習アドバイザーの応答に失敗: %s", exc)
            raise HTTPException(
                status_code=502, detail="アドバイザーの応答を作れませんでした"
            ) from exc
        return turn.to_dict()

    @app.post(f"{API}/learning/syllabus")
    async def learning_syllabus(body: SyllabusIn, request: Request) -> dict:
        """シラバス相談の 1 ターン。案の作成・改訂し、学習者が納得したら confirmed を返す。"""
        structured = _require_structured(request)
        history = [message.model_dump() for message in body.messages]
        try:
            turn = await run_in_threadpool(
                SyllabusDesigner(structured, cq(request).search).converse,
                body.brief,
                history,
                body.syllabus,
            )
        except LLMError as exc:
            logger.warning("シラバス相談の応答に失敗: %s", exc)
            raise HTTPException(status_code=502, detail="シラバスの相談ができませんでした") from exc
        return turn.to_dict()

    @app.post(f"{API}/learning/advisor/stream")
    def learning_advisor_stream(body: AdvisorIn, request: Request) -> StreamingResponse:
        """アドバイザー相談を SSE で 1 ターン。thinking/delta/turn を逐次配信する。"""
        structured = _require_streaming_structured(request)
        history = [message.model_dump() for message in body.messages]
        events = LearningAdvisor(structured).converse_stream(history)
        return _structured_stream_response(events, "アドバイザーの応答を作れませんでした")

    @app.post(f"{API}/learning/syllabus/stream")
    def learning_syllabus_stream(body: SyllabusIn, request: Request) -> StreamingResponse:
        """シラバス相談を SSE で 1 ターン。thinking/delta/turn を逐次配信する。"""
        structured = _require_streaming_structured(request)
        history = [message.model_dump() for message in body.messages]
        events = SyllabusDesigner(structured, cq(request).search).converse_stream(
            body.brief, history, body.syllabus
        )
        return _structured_stream_response(events, "シラバスの相談ができませんでした")

    @app.post(f"{API}/learning/courses", status_code=202)
    def learning_course_create(
        body: CourseIn,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> dict[str, str]:
        """会話で確定したシラバスをもとにレッスン生成ジョブを開始する。"""
        structured = _require_structured(request)
        owner = _account(request)
        job = generated_courses.new_job()
        history = [message.model_dump() for message in body.messages]
        validator = lesson_validator or KernelLessonValidator(
            body.brief.get("library", ""), environments
        )
        background_tasks.add_task(
            _generate_course_job,
            structured,
            generated_courses,
            job,
            body.brief,
            history,
            body.syllabus,
            validator,
            cq(request).search,
            owner,
        )
        return {"jobId": job.id}

    @app.get(f"{API}/learning/courses/jobs/{{job_id}}")
    def learning_course_job(job_id: str) -> dict:
        payload = generated_courses.get_job_snapshot(job_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="コース作成ジョブが見つかりません")
        return payload

    @app.get(f"{API}/learning/courses/{{course_id}}")
    def learning_course_get(course_id: str, request: Request) -> dict:
        course = generated_courses.get(course_id)
        # 他アカウントの教材は「見つからない」扱い (存在を教えない)
        visible = course is not None and _is_visible(
            generated_courses.owner_of(course_id), _account(request)
        )
        if not visible:
            raise HTTPException(status_code=404, detail="コースが見つかりません")
        return course.to_dict()

    @app.post(f"{API}/learning/sessions", status_code=201)
    def learning_session_create(request: Request, body: SessionIn | None = None) -> dict:
        owner = _account(request)
        library = (body.library or "").strip() if body is not None else ""
        if library:
            resolved = environments.resolve(library)
            if resolved is None:
                raise HTTPException(
                    status_code=409,
                    detail=f"{library} の実行環境がまだありません。画面の案内で用意してね",
                )
            session = sessions.create(
                executable=resolved.executable, environment=resolved.environment, owner=owner
            )
        else:
            session = sessions.create(owner=owner)
        logger.info("学習セッション開始 id=%s 環境=%s", session.id, session.environment)
        return session.to_dict()

    @app.get(f"{API}/learning/environments")
    def learning_environments(library: str | None = None) -> dict:
        """準備済み実行環境一覧。library を指定するとその環境の状態だけを返す。"""
        if library:
            return environments.status(library)
        return {"environments": environments.list_statuses()}

    @app.post(f"{API}/learning/environments", status_code=202)
    def learning_environment_prepare(body: EnvironmentIn) -> dict:
        """ライブラリ専用 venv の作成 (uv) をバックグラウンド開始する。"""
        return environments.ensure(body.library)

    @app.get(f"{API}/learning/sessions/{{session_id}}")
    def learning_session_get(session_id: str, request: Request) -> dict:
        session = _require_session(request, session_id)
        return session.to_dict()

    @app.post(f"{API}/learning/sessions/{{session_id}}/execute")
    async def learning_session_execute(session_id: str, body: CellIn, request: Request) -> dict:
        session = _require_session(request, session_id)
        try:
            result: CellResult = await run_in_threadpool(sessions.execute, session.id, body.code)
        except KernelDied as exc:
            # タイムアウトやクラッシュは「セルが失敗した」扱いで返す。
            # タイムアウト時はカーネル側で既に再起動済み（変数は初期状態）。
            return CellResult(ok=False, error=str(exc)).to_dict()
        payload = result.to_dict()
        payload["cellNo"] = session.cell_count
        return payload

    @app.post(f"{API}/learning/sessions/{{session_id}}/reset")
    async def learning_session_reset(session_id: str, request: Request) -> dict:
        session = _require_session(request, session_id)
        await run_in_threadpool(sessions.reset, session.id)
        logger.info("学習セッションリセット id=%s", session.id)
        return session.to_dict()

    @app.delete(f"{API}/learning/sessions/{{session_id}}", status_code=204)
    def learning_session_delete(session_id: str, request: Request) -> None:
        # 冪等に保つ: 存在しない ID は黙って 204。他のアカウントのセッションだけ 404。
        session = sessions.get(session_id)
        if session is None:
            return
        if not _is_visible(session.owner, _account(request)):
            raise HTTPException(status_code=404, detail=_SESSION_MISSING)
        sessions.delete(session_id)


# 利用アカウントを示すリクエストヘッダ。値は children.id (アカウント)。
ACCOUNT_HEADER = "X-CurioQuest-Account"

_SESSION_MISSING = "セッションが見つからないよ。ページを再読み込みしてね"


def _account(request: Request) -> str | None:
    """ヘッダから利用アカウントを解決する。未指定なら None (匿名扱い)。

    未登録の ID は 404。存在しないアカウントへリソースを紐づけないようにする。
    """
    raw = request.headers.get(ACCOUNT_HEADER, "").strip()
    if not raw:
        return None
    try:
        cq(request).store.get_child(raw)
    except NotFound as exc:
        raise HTTPException(status_code=404, detail="アカウントが見つかりません") from exc
    return raw


def _is_visible(owner: str | None, viewer: str | None) -> bool:
    """リソースの閲覧可否。共有 (owner None) は誰でも、それ以外は生成アカウントのみ。"""
    return owner is None or owner == viewer


def _require_session(request: Request, session_id: str):
    """存在しない・他アカウントのセッション ID は 404。作り直しを促すメッセージ付き。"""
    sessions: LearningSessions = request.app.state.learning_sessions
    session = sessions.get(session_id)
    if session is None or not _is_visible(session.owner, _account(request)):
        raise HTTPException(status_code=404, detail=_SESSION_MISSING)
    return session


def _require_structured(request: Request) -> StructuredLLM:
    structured = cq(request).structured
    if structured is None:
        raise HTTPException(status_code=503, detail="構造化 LLM が設定されていません")
    return structured


def _require_streaming_structured(request: Request) -> StructuredLLM:
    structured = _require_structured(request)
    if not hasattr(structured, "complete_stream"):
        raise HTTPException(status_code=503, detail="この構成ではストリーミング相談できません")
    return structured


_STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}
_STREAM_KEEPALIVE_SEC = 15.0


def _sse(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _structured_stream_response(
    events: Iterator[StreamEvent], fail_detail: str
) -> StreamingResponse:
    """構造化 LM ストリームイベント SSE に変換。`thinking` は表示専用。

    thought → `{{"type": "thinking", "text": ...}}`
    reply 差分 → `{{"type": "delta", "text": ...}}`
    確定 → `{{"type": "turn", "turn": {{...}}}}`（非ストリーム版と同じ JSON）
    """
    event_queue: queue.Queue[str | None] = queue.Queue(maxsize=200)

    _SENTINEL = None

    def put(item: str | None) -> None:
        # イベントが溢れても対話を止めない。Client 切断時 (GeneratorExit) もここで抜ける。
        while True:
            try:
                event_queue.put(item, timeout=5.0)
                return
            except queue.Full:
                continue

    def worker() -> None:
        try:
            for event in events:
                if isinstance(event, Completed):
                    put(_sse({"type": "turn", "turn": event.result.to_dict()}))
                elif isinstance(event, ReplyDelta):
                    put(_sse({"type": "delta", "text": event.text}))
                else:  # ThoughtDelta
                    put(_sse({"type": "thinking", "text": event.text}))
        except LLMError as exc:
            logger.warning("学習チャットのストリーミングに失敗: %s", exc)
            put(_sse({"type": "error", "detail": fail_detail, "status": 502}))
        except Exception:
            logger.exception("学習チャットのストリーミングで想定外エラー")
            put(_sse({"type": "error", "detail": fail_detail, "status": 502}))
        finally:
            put(_SENTINEL)

    def drain() -> Iterator[str]:
        while True:
            try:
                item = event_queue.get(timeout=_STREAM_KEEPALIVE_SEC)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is _SENTINEL:
                break
            yield item

    threading.Thread(target=worker, daemon=True, name="cq-learn-stream").start()
    return StreamingResponse(drain(), media_type="text/event-stream", headers=_STREAM_HEADERS)


def _generate_course_job(
    structured: StructuredLLM,
    courses: GeneratedCourses,
    job: _Job,
    brief: Mapping[str, str],
    history: list[dict[str, str]],
    syllabus: SyllabusOutput,
    validator: LessonValidator | None = None,
    search: WebSearchProvider | None = None,
    owner: str | None = None,
) -> None:
    def update_progress(done: int, total: int, stage: str) -> None:
        courses.update_job(job, done=done, total=total, stage=stage)

    try:
        course = CourseGenerator(structured, validator, search).generate(
            brief, history, syllabus, update_progress
        )
        course_id = courses.add(course, owner=owner)
        courses.update_job(job, status="done", course_id=course_id, stage="完了")
    except LLMError as exc:
        logger.warning("学習コース生成に失敗 job_id=%s: %s", job.id, exc)
        courses.update_job(job, status="error", error=f"コースを作成できませんでした: {exc}")
    except LessonValidationError as exc:
        logger.warning("学習コースの実行検証に失敗 job_id=%s: %s", job.id, exc)
        courses.update_job(job, status="error", error=str(exc))
    except Exception:
        logger.exception("学習コース生成中に予期しないエラー job_id=%s", job.id)
        courses.update_job(
            job,
            status="error",
            error="コース生成中に予期しないエラーが発生しました",
        )
