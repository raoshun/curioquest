"""対話カーネル（learn/kernel.py）の実プロセス統合テスト。

フェイクではなく本物のサブプロセスカーネルを使い、ノートブックらしい
挙動（状態の維持・stdout・エラー・図のキャプチャ・再起動）を検証する。
"""

from __future__ import annotations

import importlib.util
import time

import pytest

from curioquest.learn.kernel import CellResult, KernelDied, PythonKernel


@pytest.fixture()
def kernel():
    k = PythonKernel()
    k.start()
    yield k
    k.close()


def test_state_persists_between_cells(kernel: PythonKernel) -> None:
    first = kernel.execute("x = 40")
    assert first.ok
    second = kernel.execute("x + 2")
    assert second.ok
    assert second.result == "42"
    assert kernel.cell_count == 2


def test_captures_stdout(kernel: PythonKernel) -> None:
    result = kernel.execute("print('こんにちは')\nprint('せかい')")
    assert result.ok
    assert "こんにちは" in result.stdout
    assert "せかい" in result.stdout


def test_failure_returns_traceback(kernel: PythonKernel) -> None:
    result = kernel.execute("1 / 0")
    assert not result.ok
    assert "ZeroDivisionError" in result.error
    # 失敗してもカーネルは生きたまま、次が実行できる
    nxt = kernel.execute("'まだ つかえる'")
    assert nxt.ok
    assert nxt.result == "'まだ つかえる'"


def test_stderr_is_captured(kernel: PythonKernel) -> None:
    result = kernel.execute("import sys\nprint('あ', file=sys.stderr)")
    assert result.ok
    assert "あ" in result.stderr


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib がない")
def test_matplotlib_figure_becomes_image(kernel: PythonKernel) -> None:
    result = kernel.execute("plt.plot([1, 2, 3], [1, 4, 9]);")
    assert result.ok
    assert len(result.images) == 1
    png = result.images[0]
    assert png.startswith(b"\x89PNG")  # まぎれもない PNG バイト列
    payload = result.to_dict()
    assert payload["images"][0].startswith("iVBOR")  # UI に渡るのは base64
    # 図は cell ごとに閉じられるので、同じ番号で再プロットしても増え続けない
    again = kernel.execute("plt.plot([0], [0]);")
    assert len(again.images) == 1


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib がない")
def test_plt_show_never_warns(kernel: PythonKernel) -> None:
    # Jupyter 風の plt.show() は黙って効き、Agg の警告で出力が汚れない
    result = kernel.execute("plt.plot([1, 2], [3, 4])\nplt.show()")
    assert result.ok
    assert len(result.images) == 1
    assert result.stderr == ""
    assert "non-interactive" not in result.stdout


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib がない")
def test_japanese_plot_labels_do_not_warn(kernel: PythonKernel) -> None:
    # グラフのタイトルや凡例に日本語を書いても、フォント欠落警告で
    # 学習者の stderr が汚れないこと（レッスン 6 が依存している ）
    result = kernel.execute(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.set_title('degree=20（暗記すぎ）')\n"
        "ax.legend(['学習データ'])\n"
        "fig.tight_layout()\n"
        "plt.show()"
    )
    assert result.ok
    assert len(result.images) == 1
    assert "Missing from font" not in result.stderr


def test_traceback_hides_kernel_internals(kernel: PythonKernel) -> None:
    result = kernel.execute("miwakanai_var")
    assert not result.ok
    assert "NameError" in result.error
    assert "<cell" in result.error
    assert "_kernel_worker" not in result.error


def test_reset_namespace(kernel: PythonKernel) -> None:
    kernel.execute("y = 1")
    kernel.reset_namespace()
    result = kernel.execute("y")
    assert not result.ok
    assert "NameError" in result.error


def test_timeout_kills_and_restarts() -> None:
    k = PythonKernel(timeout_seconds=1.0)
    k.start()
    try:
        with pytest.raises(KernelDied):
            k.execute("import time; time.sleep(30)")
        # タイムアウト後は自動再起動されており、変数は消えている
        result = k.execute("1 + 1")
        assert result.ok
        assert result.result == "2"
    finally:
        k.close()


def test_cell_result_roundtrip() -> None:
    original = CellResult(ok=True, stdout="アウト", result="3", images=[b"hogehoge"])
    restored = CellResult.from_dict(original.to_dict())
    assert restored.ok
    assert restored.stdout == "アウト"
    assert restored.result == "3"
    assert restored.images == [b"hogehoge"]


def test_close_is_idempotent() -> None:
    k = PythonKernel()
    k.start()
    k.close()
    started = time.monotonic()
    k.close()
    assert time.monotonic() - started < 2.0
