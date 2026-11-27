"""scikit-learn インタラクティブ学習 API。

ノートブック風の UI（/learn）から呼ばれる、カリキュラム取得と
カーネルセッション操作を提供する。重たいセル実行（学習は数秒かかる）は
スレッドプールで実行し、イベントループを止めない。

家族向けホーム LAN 利用を想定した機能で、カーネルはサーバー権限で
任意の Python を実行する点に注意（learn/kernel.py の docstring 参照）。
"""

from __future__ import annotations

import atexit
import importlib.util
import logging

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from curioquest.api.deps import API
from curioquest.learn import SKLEARN_COURSE, CellResult
from curioquest.learn.kernel import KernelDied
from curioquest.learn.sessions import LearningSessions

logger = logging.getLogger("curioquest.api.learning")

# 1 セル分のコードとして許す最大長。誤って巨大な貼り付けを弾くための緩和策。
MAX_CELL_CHARS = 20_000


class CellIn(BaseModel):
    code: str = Field(min_length=1, max_length=MAX_CELL_CHARS)


def sklearn_available() -> bool:
    """カーネルと同じ Python インタプリタで import できるかを調べる。"""
    return importlib.util.find_spec("sklearn") is not None


def add_learning_routes(app: FastAPI) -> None:
    """学習 API とセッション管理をアプリに取り付ける。"""
    sessions = LearningSessions()
    app.state.learning_sessions = sessions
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

    @app.post(f"{API}/learning/sessions", status_code=201)
    def learning_session_create() -> dict:
        session = sessions.create()
        logger.info("学習セッション開始 id=%s", session.id)
        return session.to_dict()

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
        sessions.delete(session_id)


def _require_session(request: Request, session_id: str):
    """存在しないセッション ID なら 404（作り直しを促す日本語メッセージ付き）。"""
    sessions: LearningSessions = request.app.state.learning_sessions
    session = sessions.get(session_id)
    if session is None:
        detail = "セッションが見つからないよ。ページを再読み込みしてね"
        raise HTTPException(status_code=404, detail=detail)
    return session
