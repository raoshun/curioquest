"""ライブラリ別カーネル実行環境 (KernelEnvironments) のテスト。

venv 作成自体 (uv/pip) はフェイク installer で置き換え、
状態遷移とインタプリタ選択だけを検証する。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from curioquest.learn.environments import (
    STATUS_ABSENT,
    STATUS_ERROR,
    STATUS_PREPARING,
    STATUS_READY,
    KernelEnvironments,
    env_segment,
    import_name,
    pip_spec,
)


def _fake_installer_factory(tmp_path: Path, fail: bool = False):
    """bin/python を本物のサーバー Python へのシンボリックリンクにする偽 installer。"""

    def installer(executable: str, library: str) -> None:
        if fail:
            raise RuntimeError("network down")
        bin_dir = Path(executable).parent
        bin_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(sys.executable, executable)

    return installer


def test_import_name_and_segment_normalization() -> None:
    assert import_name("scikit-learn") == "sklearn"
    assert import_name("pymc>=5") == "pymc"
    assert import_name("Pillow") == "PIL"
    assert env_segment("Py MC[bartlett]") == "py-mc"


def test_pip_spec_normalizes_display_names() -> None:
    """表示名 (LLM が生成したコースの library など) を pip が受け付ける名前にする。"""
    assert pip_spec("Microsoft Copilot SDK (Python)") == "microsoft-copilot-sdk"
    assert pip_spec("scikit-learn>=1.4") == "scikit-learn>=1.4"
    assert pip_spec("pydantic [email]") == "pydantic[email]"
    assert pip_spec("Beautiful Soup") == "beautifulsoup4"
    assert pip_spec("Pillow") == "pillow"


def test_pip_spec_rejects_invalid_names() -> None:
    import pytest

    with pytest.raises(ValueError):
        pip_spec("   ")
    with pytest.raises(ValueError):
        pip_spec("C++ bindings")


def test_import_name_and_segment_use_normalized_spec() -> None:
    assert import_name("Microsoft Copilot SDK (Python)") == "copilot"
    assert env_segment("Microsoft Copilot SDK (Python)") == "microsoft-copilot-sdk"
    assert import_name("C++ bindings") == ""


def test_installer_passes_normalized_spec_to_uv(tmp_path, monkeypatch) -> None:
    """uv を呼ぶ時点で spec が正規化済みであること (PEP 508 パースエラー防止)。"""
    import curioquest.learn.environments as environments_module

    calls: list[list[str]] = []
    monkeypatch.setattr(
        environments_module.KernelEnvironments, "_run", staticmethod(lambda cmd: calls.append(cmd))
    )
    monkeypatch.setattr(environments_module.shutil, "which", lambda name: "/usr/local/bin/uv")
    envs = KernelEnvironments(root=tmp_path)
    envs._uv_or_pip_installer(
        str(tmp_path / "env" / "bin" / "python"), "Microsoft Copilot SDK (Python)"
    )
    assert calls[-1] == [
        "/usr/local/bin/uv",
        "pip",
        "install",
        "--python",
        str(tmp_path / "env" / "bin" / "python"),
        "microsoft-copilot-sdk",
    ]


def test_prepare_invalid_name_errors_without_subprocess(tmp_path) -> None:
    """正規化できない名前は uv/pip を起動せず、分かりやすいエラーになる。"""
    envs = KernelEnvironments(root=tmp_path)
    envs.ensure("C++ bindings")
    for _ in range(200):
        status = envs.status("C++ bindings")
        if status["status"] in (STATUS_READY, STATUS_ERROR):
            break
        time.sleep(0.02)
    status = envs.status("C++ bindings")
    assert status["status"] == STATUS_ERROR
    assert "インストール可能" in str(status["error"])


def test_resolve_prefers_default_interpreter_when_library_present(tmp_path) -> None:
    envs = KernelEnvironments(root=tmp_path)
    resolved = envs.resolve("json")  # どの Python にもある標準ライブラリ
    assert resolved is not None
    assert resolved.executable == sys.executable
    assert resolved.environment == "default"


def test_resolve_none_when_library_missing_everywhere(tmp_path) -> None:
    envs = KernelEnvironments(root=tmp_path)
    assert envs.resolve("definitely-not-installed-xyz") is None


def test_status_absent_then_prepare_then_ready(tmp_path) -> None:
    envs = KernelEnvironments(root=tmp_path, installer=_fake_installer_factory(tmp_path))
    assert envs.status("somelib")["status"] == STATUS_ABSENT
    started = envs.ensure("somelib")
    assert started["status"] in (STATUS_PREPARING, STATUS_READY)
    # フェイクなのでほぼ即 finished。ready になったら resolve が venv を指す。
    for _ in range(200):
        if envs.status("somelib")["status"] == STATUS_READY:
            break
        time.sleep(0.02)
    status = envs.status("somelib")
    assert status["status"] == STATUS_READY
    resolved = envs.resolve("somelib")
    assert resolved is not None
    assert resolved.environment == "somelib"
    assert resolved.executable.endswith("somelib/bin/python")


def test_prepare_failure_records_error(tmp_path) -> None:
    envs = KernelEnvironments(root=tmp_path, installer=_fake_installer_factory(tmp_path, fail=True))
    envs.ensure("brokenlib")
    for _ in range(200):
        status = envs.status("brokenlib")
        if status["status"] in (STATUS_READY, STATUS_ERROR):
            break
        time.sleep(0.02)
    assert envs.status("brokenlib")["status"] == STATUS_ERROR
    assert "network down" in str(envs.status("brokenlib")["error"])
    # 失敗したらディレクトリは掃除されている
    assert not (tmp_path / "brokenlib").exists()


def test_list_statuses_includes_default_and_ready_envs(tmp_path) -> None:
    envs = KernelEnvironments(root=tmp_path, installer=_fake_installer_factory(tmp_path))
    envs.ensure("somelib")
    for _ in range(200):
        if envs.status("somelib")["status"] == STATUS_READY:
            break
        time.sleep(0.02)
    entries = {item["environment"]: item for item in envs.list_statuses()}
    assert entries["default"]["status"] == STATUS_READY
    assert entries["somelib"]["status"] == STATUS_READY


def test_ready_env_deleted_on_disk_restarts_prepare(tmp_path) -> None:
    """ready 済みの環境ディレクトリが消えたら stale READY を捨てて再準備する。"""
    envs = KernelEnvironments(root=tmp_path, installer=_fake_installer_factory(tmp_path))
    envs.ensure("somelib")
    for _ in range(200):
        if envs.status("somelib")["status"] == STATUS_READY:
            break
        time.sleep(0.02)
    assert envs.resolve("somelib") is not None

    import shutil

    shutil.rmtree(tmp_path / "somelib")
    assert envs.resolve("somelib") is None
    # stale READY に騙されず absent 扱い → ensure で再インストールが始まる
    assert envs.status("somelib")["status"] == STATUS_ABSENT
    assert envs.ensure("somelib")["status"] in (STATUS_PREPARING, STATUS_READY)
    for _ in range(200):
        if envs.status("somelib")["status"] == STATUS_READY:
            break
        time.sleep(0.02)
    assert envs.resolve("somelib") is not None
    entries = {item["environment"]: item for item in envs.list_statuses()}
    assert entries["somelib"]["status"] == STATUS_READY


# ---------------------------------------------------------------- API


def _fake_installer(executable: str, library: str) -> None:
    time.sleep(0.05)
    bin_dir = Path(executable).parent
    bin_dir.mkdir(parents=True, exist_ok=True)
    if not Path(executable).exists():
        os.symlink(sys.executable, executable)


def _app_with_envs(tmp_path: Path):
    from curioquest.api import create_app
    from curioquest.api.deps import AppComponents
    from curioquest.db.database import Database
    from curioquest.db.seed import seed_default_data
    from curioquest.db.store import DataStore
    from curioquest.engine import DialogueEngine
    from curioquest.llm.fake import FakeLLM

    db = Database.in_memory()
    db.init_schema()
    store = DataStore(db)
    family_id = seed_default_data(store)
    engine = DialogueEngine(store=store, llm=FakeLLM())
    components = AppComponents(store=store, engine=engine, family_id=family_id, db=db)
    envs = KernelEnvironments(root=tmp_path, installer=_fake_installer)
    return TestClient(create_app(components, learn_environments=envs)), envs


def test_session_without_library_uses_default_environment(tmp_path) -> None:
    client, _ = _app_with_envs(tmp_path)
    response = client.post("/api/learning/sessions")
    assert response.status_code == 201
    assert response.json()["environment"] == "default"


def test_session_library_available_on_default_interpreter(tmp_path) -> None:
    client, _ = _app_with_envs(tmp_path)
    response = client.post("/api/learning/sessions", json={"library": "json"})
    assert response.status_code == 201
    assert response.json()["environment"] == "default"


def test_session_missing_library_conflicts_then_succeeds_after_prepare(tmp_path) -> None:
    client, _ = _app_with_envs(tmp_path)
    missing = "definitely-not-installed-xyz"
    response = client.post("/api/learning/sessions", json={"library": missing})
    assert response.status_code == 409

    prepared = client.post("/api/learning/environments", json={"library": missing})
    assert prepared.status_code == 202
    for _ in range(200):
        status = client.get(f"/api/learning/environments?library={missing}")
        if status.json()["status"] in (STATUS_READY, STATUS_ERROR):
            break
        time.sleep(0.02)
    assert client.get(f"/api/learning/environments?library={missing}").json()["status"] == (
        STATUS_READY
    )

    response = client.post("/api/learning/sessions", json={"library": missing})
    assert response.status_code == 201
    assert response.json()["environment"] == missing


def test_environments_listing_includes_default(tmp_path) -> None:
    client, _ = _app_with_envs(tmp_path)
    response = client.get("/api/learning/environments")
    assert response.status_code == 200
    entries = {item["environment"]: item for item in response.json()["environments"]}
    assert entries["default"]["status"] == STATUS_READY
