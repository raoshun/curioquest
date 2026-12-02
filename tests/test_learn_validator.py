"""KernelLessonValidator の単体テスト (カーネルと環境は偽物で差し替える)。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from curioquest.learn import validator as validator_module
from curioquest.learn.curriculum import Cell
from curioquest.learn.environments import STATUS_ERROR
from curioquest.learn.kernel import CellResult, KernelDied
from curioquest.learn.validator import KernelLessonValidator


def _cell(kind: str, source: str) -> Cell:
    return Cell(kind=kind, source=source)


def _ok() -> CellResult:
    return CellResult(ok=True, stdout="", stderr="", result=None, error=None, images=[])


def _fail(message: str) -> CellResult:
    return CellResult(ok=False, stdout="", stderr="", result=None, error=message, images=[])


class _FakeEnvironments:
    """resolve 結果を呼び出し毎に切り替える環境レジストリの偽物。"""

    def __init__(self, resolve_results: list, status_value: dict | None = None) -> None:
        self._resolve_results = list(resolve_results)
        self._status_value = status_value or {}
        self.ensure_calls: list[str] = []
        self.status_calls: list[str] = []

    def resolve(self, library: str):
        if len(self._resolve_results) > 1:
            return self._resolve_results.pop(0)
        return self._resolve_results[0]

    def ensure(self, library: str) -> None:
        self.ensure_calls.append(library)

    def status(self, library: str) -> dict:
        self.status_calls.append(library)
        return self._status_value


class _FakeKernel:
    """実行結果をスクリプトどおりへ返すカーネルの偽物。"""

    instances: list[_FakeKernel] = []

    def __init__(self, script: list, executable: str | None = None) -> None:
        self.script = list(script)
        self.executable = executable
        self.executed: list[str] = []
        self.closed = False

    def execute(self, source: str) -> CellResult:
        self.executed.append(source)
        outcome = self.script.pop(0) if self.script else _ok()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_kernel_factory(monkeypatch):
    _FakeKernel.instances = []

    def create_factory(script: list):
        def create(timeout_seconds: float, executable: str | None = None):
            kernel = _FakeKernel(script, executable)
            _FakeKernel.instances.append(kernel)
            return kernel

        monkeypatch.setattr(validator_module, "PythonKernel", create)

    return create_factory


def test_validator_passes_when_all_code_cells_succeed(fake_kernel_factory) -> None:
    fake_kernel_factory([_ok(), _ok()])
    environments = _FakeEnvironments([SimpleNamespace(executable="/usr/bin/python3")])
    validator = KernelLessonValidator("pandas", environments)

    message = validator(
        [_cell("markdown", "説明"), _cell("code", "a = 1"), _cell("code", "print(a)")]
    )

    assert message is None
    kernel = _FakeKernel.instances[0]
    assert kernel.executed == ["a = 1", "print(a)"]
    assert kernel.executable == "/usr/bin/python3"
    assert kernel.closed is True


def test_validator_reports_failing_cell(fake_kernel_factory) -> None:
    fake_kernel_factory([_ok(), _fail("KeyError: 'price'")])
    environments = _FakeEnvironments([SimpleNamespace(executable="/usr/bin/python3")])
    validator = KernelLessonValidator("pandas", environments)

    message = validator([_cell("code", "df = {}"), _cell("code", "df['price']")])

    assert message is not None
    assert "2 番目のコードセルが実行に失敗しました" in message
    assert "KeyError: 'price'" in message
    assert _FakeKernel.instances[0].closed is True


def test_validator_waits_for_environment_then_runs(fake_kernel_factory) -> None:
    fake_kernel_factory([_ok()])
    ready = SimpleNamespace(executable="/venv/bin/python")
    environments = _FakeEnvironments([None, ready])
    validator = KernelLessonValidator("pandas", environments, poll_interval_sec=0.0)

    message = validator([_cell("code", "print(1)")])

    assert message is None
    assert environments.ensure_calls == ["pandas"]
    assert _FakeKernel.instances[0].executable == "/venv/bin/python"


def test_validator_reports_environment_error(fake_kernel_factory) -> None:
    fake_kernel_factory([])
    environments = _FakeEnvironments(
        [None], status_value={"status": STATUS_ERROR, "error": "uv が見つかりません"}
    )
    validator = KernelLessonValidator(
        "pandas", environments, poll_interval_sec=0.0, env_timeout_sec=5.0
    )

    message = validator([_cell("code", "print(1)")])

    assert message == "教材環境の準備に失敗しました: uv が見つかりません"


def test_validator_reports_kernel_death(fake_kernel_factory) -> None:
    fake_kernel_factory([KernelDied("カーネルが応答しません")])
    environments = _FakeEnvironments([SimpleNamespace(executable="/usr/bin/python3")])
    validator = KernelLessonValidator("pandas", environments)

    message = validator([_cell("code", "import os; os._exit(1)")])

    assert message is not None
    assert "教材用カーネルが応答しなくなりました" in message
    assert _FakeKernel.instances[0].closed is True


def test_validator_reports_environment_resolve_crash() -> None:
    class _BrokenEnvironments:
        def resolve(self, library: str):
            raise RuntimeError("レジストリが壊れています")

    validator = KernelLessonValidator("pandas", _BrokenEnvironments())
    message = validator([_cell("code", "print(1)")])
    assert message == "レジストリが壊れています"
