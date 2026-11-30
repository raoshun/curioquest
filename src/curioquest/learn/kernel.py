"""Jupyter 風のコード実行カーネル（親プロセス側）。

`PythonKernel` は `_kernel_worker.py` を別プロセスとして常に再起動せずに
保ち、セルごとに `execute()` を呼ぶ。対話セッションの「リセット」は
カーネルを作り直して名前空間まっさらに相当のことをする。

注意: カーネルはサーバーと同じ権限で任意の Python を実行する。
この機能は家庭内ローカル利用（05-safety-quality の前提）を想定しており、
外部に公開するデプロイでは無効化する運用とする。
"""

from __future__ import annotations

import base64
import contextlib
import itertools
import json
import os
import select
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_WORKER = Path(__file__).resolve().parent / "_kernel_worker.py"

DEFAULT_TIMEOUT_SECONDS = 60.0


class KernelDied(RuntimeError):
    """カーネルプロセスが応答できない（クラッシュ・タイムアウト・起動失敗）。"""


class KernelBusy(RuntimeError):
    """前のセルがまだ実行中。"""


@dataclass
class CellResult:
    """1 セルの実行結果。UI では stdout/result/images を順に表示する。"""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: str | None = None
    error: str | None = None
    images: list[bytes] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "result": self.result,
            "error": self.error,
            "images": [base64.b64encode(image).decode("ascii") for image in self.images],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> CellResult:
        return cls(
            ok=bool(payload.get("ok")),
            stdout=payload.get("stdout") or "",
            stderr=payload.get("stderr") or "",
            result=payload.get("result"),
            error=payload.get("error"),
            images=[base64.b64decode(s) for s in payload.get("images") or []],
        )


class PythonKernel:
    """1 学習セッションに対応する別プロセス REPL。状態はプロセス内に保持される。"""

    def __init__(
        self, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS, executable: str | None = None
    ) -> None:
        self.timeout_seconds = timeout_seconds
        # カーネルを起動する Python インタプリタ (既定はサーバー自身の venv)。
        # ライブラリ専用の venv を使いたい場合はその bin/python を渡す。
        self.executable = executable or sys.executable
        self._proc: subprocess.Popen | None = None
        self._pipe_out: int | None = None
        self._ids = itertools.count(1)
        self.cell_count = 0

    # ------------------------------------------------------------ 起動・停止

    def start(self) -> None:
        self.close()
        read_fd, write_fd = os.pipe()
        try:
            self._proc = subprocess.Popen(
                [self.executable, "-u", str(_WORKER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(write_fd,),
                env={
                    **os.environ,
                    "MPLBACKEND": "Agg",
                    "PYTHONIOENCODING": "utf-8",
                    "CURIOQUEST_KERNEL_RESPONSE_FD": str(write_fd),
                },
                text=True,
                encoding="utf-8",
            )
        finally:
            os.close(write_fd)
        self._pipe_out = read_fd

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if self._pipe_out is not None:
            with contextlib.suppress(OSError):
                os.close(self._pipe_out)
            self._pipe_out = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------ 実行

    def execute(self, code: str, timeout: float | None = None) -> CellResult:
        """セルを実行して結果を返す。タイムアウト時はカーネルを殺して KernelDied。"""
        if not self.running:
            self.start()
        assert self._proc is not None
        request_id = next(self._ids)
        payload = json.dumps({"id": request_id, "code": code}, ensure_ascii=False)
        try:
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise KernelDied(f"カーネルへの送信に失敗しました: {exc}") from exc

        limit = timeout or self.timeout_seconds
        line = self._read_line(limit)
        if line is None:
            self.close()
            raise KernelDied(
                f"セル実行が {limit:.0f} 秒を超えたため停止しました。"
                "カーネルはリセットされました（変数は消えています）"
            )
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            self.close()
            raise KernelDied(f"カーネルの応答が壊れています: {exc}") from exc
        self.cell_count += 1
        return CellResult.from_dict(response)

    def _read_line(self, timeout: float) -> str | None:
        """応答パイプから 1 行読む。タイムアウト・EOF は None。

        select ベースなので読み取り専有スレッドを持たず、タイムアウト後に
        fd を閉じても古いスレッドが新しいパイプを誤読する競合が起きない。
        """
        assert self._pipe_out is not None
        deadline = time.monotonic() + timeout
        buffer = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            readable, _, _ = select.select([self._pipe_out], [], [], remaining)
            if not readable:
                return None
            try:
                chunk = os.read(self._pipe_out, 1 << 16)
            except OSError:
                return None
            if not chunk:
                return None
            cut = chunk.find(b"\n")
            if cut >= 0:
                buffer += chunk[:cut]
                return buffer.decode("utf-8", errors="replace")
            buffer += chunk

    def reset_namespace(self) -> None:
        """プロセスを作り直して変数・グラフまっさらに（セッションのリセット）。"""
        self.close()
        self.cell_count = 0
        self.start()
