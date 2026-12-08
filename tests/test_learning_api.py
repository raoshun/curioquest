"""学習 API（/api/learning/*）と /learn ページのテスト。

kernel を起動するセル実行を含むが、セルはどれも軽いものだけにして、
カリキュラム全体の実行保証は test_learning_curriculum.py に任せる。
"""

from __future__ import annotations

import importlib.util

import pytest
from fastapi.testclient import TestClient

from curioquest.api import create_app
from curioquest.api.deps import AppComponents
from curioquest.db.database import Database
from curioquest.db.seed import seed_default_data
from curioquest.db.store import DataStore
from curioquest.engine import DialogueEngine
from curioquest.llm.fake import FakeLLM


@pytest.fixture()
def client() -> TestClient:
    db = Database.in_memory()
    db.init_schema()
    store = DataStore(db)
    family_id = seed_default_data(store)
    engine = DialogueEngine(store=store, llm=FakeLLM(default_response="そうだな。やってみよう"))
    components = AppComponents(store=store, engine=engine, family_id=family_id)
    return TestClient(create_app(components), raise_server_exceptions=False)


def test_learn_page_served(client: TestClient) -> None:
    resp = client.get("/learn")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "CurioQuest まなぶ" in resp.text


def test_learning_health(client: TestClient) -> None:
    resp = client.get("/api/learning/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"sklearn", "pandas", "matplotlib"}
    # learn extra の有無に関係なく、インストール状況の正直な値を返すこと
    assert body["sklearn"] == (importlib.util.find_spec("sklearn") is not None)
    assert body["pandas"] == (importlib.util.find_spec("pandas") is not None)
    assert body["matplotlib"] == (importlib.util.find_spec("matplotlib") is not None)


def test_learning_curriculum(client: TestClient) -> None:
    resp = client.get("/api/learning/curriculum")
    assert resp.status_code == 200
    body = resp.json()
    assert body["title"]
    assert len(body["lessons"]) >= 5
    assert body["lessons"][0]["cells"]


def test_session_lifecycle(client: TestClient) -> None:
    created = client.post("/api/learning/sessions")
    assert created.status_code == 201
    session_id = created.json()["id"]
    assert created.json()["cellCount"] == 0

    # セル実行: 状態が次のセルに引き継がれ、In[n] 番号も増える
    first = client.post(f"/api/learning/sessions/{session_id}/execute", json={"code": "x = 41"})
    assert first.status_code == 200
    assert first.json()["ok"] is True
    assert first.json()["cellNo"] == 1

    second = client.post(f"/api/learning/sessions/{session_id}/execute", json={"code": "x + 1"})
    body = second.json()
    assert body["ok"] is True
    assert body["result"] == "42"
    assert body["cellNo"] == 2

    # 取得: 実行回数が反映される
    got = client.get(f"/api/learning/sessions/{session_id}")
    assert got.status_code == 200
    assert got.json()["cellCount"] == 2

    # リセット: カーネルの変数が飛んで実行回数も戻る
    reset = client.post(f"/api/learning/sessions/{session_id}/reset")
    assert reset.status_code == 200
    assert reset.json()["cellCount"] == 0
    after_reset = client.post(f"/api/learning/sessions/{session_id}/execute", json={"code": "x"})
    assert after_reset.json()["ok"] is False
    assert "NameError" in after_reset.json()["error"]

    # 削除したら 404。メッセージは日本語で作り直しを促す内容
    deleted = client.delete(f"/api/learning/sessions/{session_id}")
    assert deleted.status_code == 204
    gone = client.get(f"/api/learning/sessions/{session_id}")
    assert gone.status_code == 404
    assert "セッション" in gone.json()["detail"]


def test_execute_error_is_not_http_error(client: TestClient) -> None:
    """セルの例外は HTTP エラーにせず、ok=false + traceback で返す。"""
    session_id = client.post("/api/learning/sessions").json()["id"]
    resp = client.post(f"/api/learning/sessions/{session_id}/execute", json={"code": "1 / 0"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert "ZeroDivisionError" in body["error"]


def test_execute_validation(client: TestClient) -> None:
    session_id = client.post("/api/learning/sessions").json()["id"]
    assert (
        client.post(f"/api/learning/sessions/{session_id}/execute", json={"code": ""}).status_code
        == 422
    )
    too_long = client.post(
        f"/api/learning/sessions/{session_id}/execute", json={"code": "x" * 20_001}
    )
    assert too_long.status_code == 422


def test_unknown_session_returns_404(client: TestClient) -> None:
    resp = client.post("/api/learning/sessions/nope/execute", json={"code": "1"})
    assert resp.status_code == 404
    resp = client.get("/api/learning/sessions/nope")
    assert resp.status_code == 404
    # DELETE は幂等（なければないで 204 で戻してよい。UI が二重に押せても壊れない)
    assert client.delete("/api/learning/sessions/nope").status_code == 204


def _add_account(client: TestClient, child_id: str) -> dict[str, str]:
    """テスト用アカウントを登録し、ヘッダを作る。"""
    components = client.app.state.cq
    components.store.create_child(components.family_id, f"テスト{child_id}", child_id=child_id)
    return {"X-CurioQuest-Account": child_id}


def test_unknown_account_header_returns_404(client: TestClient) -> None:
    resp = client.get("/api/learning/materials", headers={"X-CurioQuest-Account": "ghost"})
    assert resp.status_code == 404
    assert "アカウント" in resp.json()["detail"]


def test_sessions_scoped_by_account(client: TestClient) -> None:
    haruka = _add_account(client, "acct-haruka")
    ren = _add_account(client, "acct-ren")

    created = client.post("/api/learning/sessions", headers=haruka)
    assert created.status_code == 201
    session_id = created.json()["id"]

    # 生成したアカウントからは使える
    assert client.get(f"/api/learning/sessions/{session_id}", headers=haruka).status_code == 200
    run = client.post(
        f"/api/learning/sessions/{session_id}/execute", json={"code": "1 + 1"}, headers=haruka
    )
    assert run.status_code == 200

    # 他のアカウントからは存在しないのと同じ (404、存在は匂ませない)
    assert (
        client.get(f"/api/learning/sessions/{session_id}", headers=ren).status_code == 404
    )
    denied = client.post(
        f"/api/learning/sessions/{session_id}/execute", json={"code": "1"}, headers=ren
    )
    assert denied.status_code == 404

    # 匿名からも同様に見えない。他のアカウントからの削除も失敗し、セッションは残る
    assert client.get(f"/api/learning/sessions/{session_id}").status_code == 404
    assert client.delete(f"/api/learning/sessions/{session_id}", headers=ren).status_code == 404
    assert client.get(f"/api/learning/sessions/{session_id}", headers=haruka).status_code == 200

    # 持ち主なら削除できる
    assert client.delete(f"/api/learning/sessions/{session_id}", headers=haruka).status_code == 204


def test_anonymous_session_visible_without_header(client: TestClient) -> None:
    """ヘッダなしで作った従来通りセッションは、ヘッダなしでそのまま使える。"""
    session_id = client.post("/api/learning/sessions").json()["id"]
    assert client.get(f"/api/learning/sessions/{session_id}").status_code == 200
