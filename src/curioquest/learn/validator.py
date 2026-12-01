"""生成レッスンを実際に実行して動作確認する検証器。

コース生成時 (バックグラウンドジョブ) に、LLM が作ったレッスンのコードセルを
上から順へ実行し、エラーが出る場合はその説明を返す。CourseGenerator はこの
説明を LLM へ返してレッスンを修復させる。
"""

from __future__ import annotations

import logging
import time

from curioquest.learn.curriculum import Cell
from curioquest.learn.environments import STATUS_ERROR, KernelEnvironments
from curioquest.learn.kernel import KernelDied, PythonKernel

logger = logging.getLogger(__name__)

# 環境の解決 (venv 準備含む) を待つ上限。pip/uv でのインストールは数分かかる
# ため、ジョブの進行表示があることを前提に長めに取る。
DEFAULT_ENV_TIMEOUT_SEC = 300.0
# コードセル1つの実行上限。学習用コードなので短めで十分。
DEFAULT_CELL_TIMEOUT_SEC = 60.0


class KernelLessonValidator:
    """ライブラリ専用の PythonKernel を起動し、レッスンのコードセルを順に実行する。

    検証のたびに新しいカーネルを起動するので、レッスンの名前空間は毎回作り直される。
    検証で失敗しても例外は投げず、修復用の説明文字列を返す。
    """

    def __init__(
        self,
        library: str,
        environments: KernelEnvironments,
        env_timeout_sec: float = DEFAULT_ENV_TIMEOUT_SEC,
        cell_timeout_sec: float = DEFAULT_CELL_TIMEOUT_SEC,
        poll_interval_sec: float = 2.0,
    ) -> None:
        self._library = library
        self._environments = environments
        self._env_timeout_sec = env_timeout_sec
        self._cell_timeout_sec = cell_timeout_sec
        self._poll_interval_sec = poll_interval_sec

    def __call__(self, cells: list[Cell]) -> str | None:
        try:
            executable = self._resolve_executable()
        except Exception as exc:  # noqa: BLE001 - 環境準備の失敗も修復対象として文言化
            return str(exc)
        try:
            kernel = PythonKernel(timeout_seconds=self._cell_timeout_sec, executable=executable)
        except Exception as exc:  # noqa: BLE001 - カーネル起動失敗も修復対象として文言化
            return f"教材用カーネルを起動できませんでした: {exc}"
        try:
            return self._run_lesson(kernel, cells)
        except KernelDied as exc:
            return f"コードの実行中に教材用カーネルが応答しなくなりました: {exc}"
        except Exception as exc:  # noqa: BLE001 - 検証器は例外を投げず説明を返す
            logger.exception("レッスンの実行検証で予期しないエラー")
            return f"レッスンの実行検証で予期しないエラーが発生しました: {exc}"
        finally:
            kernel.close()

    # -- 内部 ---------------------------------------------------------------

    def _resolve_executable(self) -> str:
        """教材ライブラリが使えるインタプリタを返す。が無ければ準備して待つ。"""
        resolved = self._environments.resolve(self._library)
        if resolved is not None:
            return resolved.executable
        self._environments.ensure(self._library)
        deadline = time.monotonic() + self._env_timeout_sec
        while time.monotonic() < deadline:
            time.sleep(self._poll_interval_sec)
            resolved = self._environments.resolve(self._library)
            if resolved is not None:
                return resolved.executable
            status = self._environments.status(self._library)
            if status.get("status") == STATUS_ERROR:
                detail = status.get("error") or "不明なエラー"
                raise TimeoutError(f"教材環境の準備に失敗しました: {detail}")
        raise TimeoutError(
            f"教材環境の準備が {int(self._env_timeout_sec)} 秒まで待っても完了しませんでした"
        )

    def _run_lesson(self, kernel: PythonKernel, cells: list[Cell]) -> str | None:
        """コードセルを上から順に実行し、最初の失敗の説明を返す。全成功なら None。"""
        code_number = 0
        for cell in cells:
            if cell.kind != "code":
                continue
            code_number += 1
            result = kernel.execute(cell.source)
            if result.error:
                return (
                    f"{code_number} 番目のコードセルが実行に失敗しました:\n{result.error.strip()}"
                )
        return None
