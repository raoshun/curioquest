#!/usr/bin/env python3
"""ノートブック カーネルの子プロセス本体。

curioquest のパッケージとしては import されず、
``sys.executable -u _kernel_worker.py`` で直接起動される。

プロトコル（行区切り JSON）:
- リクエスト: 標準入力へ ``{"id": int, "code": str}`` を 1 行
- レスポンス: 継承されたパイプのファイルディスクリプタ 3 へ 1 行

fd 3 を使うのは、ユーザーコードが stdout/stderr（C レベルの書き込みを含む）を
どれだけ汚しても応答チャネルが壊れないようにするため。
Python レベルの sys.stdout / sys.stderr はセル実行中 StringIO で受け、
応答 JSON に文章として乗せて返す。
"""

from __future__ import annotations

import ast
import base64
import io
import json
import linecache
import os
import sys
import traceback

# 親プロセスが開いたパイプの fd（Popen pass_fds + 環境変数で受け取る）。
PROTOCOL_FD = int(os.environ.get("CURIOQUEST_KERNEL_RESPONSE_FD", "3"))


def _setup_matplotlib(ns: dict) -> None:
    """グラフはファイルではなく PNG 画像として回収する前提。Agg バックエンドを使う。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams["figure.autolayout"] = True
    # プロットは実行後にまとめて PNG へ回収するため、Jupyter 風の plt.show() は
    # 何もしない（ Agg の「non-interactive」警告で学習者を混乱させない ）。
    plt.show = lambda *args, **kwargs: None
    # グラフのタイトルや凡例に日本語を使えるようにする。既定の DejaVu Sans に
    # CJK グリフが無いため、インストール済みの日本語フォントを検出して
    # 先頭に追加する（無い環境では警告だけ出て通常どおり DejaVu で描画される ）。
    _prefer_japanese_font(plt)
    ns["plt"] = plt


def _prefer_japanese_font(plt) -> None:
    try:
        from matplotlib import font_manager
    except ImportError:  # pragma: no cover - matplotlib が無いと話にならない
        return
    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = "Noto Sans CJK JP"
    if preferred in available and preferred not in plt.rcParams["font.family"]:
        plt.rcParams["font.family"] = [preferred, *plt.rcParams["font.family"]]


def _collect_figures() -> list[str]:
    """開いている Figure をすべて base64 PNG にして閉じる。"""
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return []
    images: list[str] = []
    for num in plt.get_fignums():
        fig = plt.figure(num)
        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", dpi=110)
            images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        finally:
            plt.close(fig)
    return images


def _format_error() -> str:
    """直前の例外を traceback 文字列へ。カーネル内部のフレームは除き、学習者の
    セル（ ``<cell N>`` ）だけのスタックして見せる。"""
    exc = traceback.TracebackException(*sys.exc_info())
    own = os.path.abspath(__file__)

    def strip(sub: traceback.TracebackException, seen: set[int]) -> None:
        if id(sub) in seen:
            return
        seen.add(id(sub))
        sub.stack = traceback.StackSummary(
            frame for frame in sub.stack if os.path.abspath(frame.filename or "") != own
        )
        for linked in (sub.__cause__, sub.__context__):
            if linked is not None:
                strip(linked, seen)

    strip(exc, set())
    return "".join(exc.format()).rstrip()


def _display(value) -> str | None:
    """Jupyter 風の表示値。None は黙る（シェルと同じ）。"""
    if value is None:
        return None
    if isinstance(value, str):
        return repr(value)
    text = getattr(value, "to_string", None)
    if callable(text):
        try:
            return text()
        except Exception:
            pass
    return str(value)


class Runner:
    """1 セッション分の名前空間でコードを実行し、出力・表示値・エラーを仕分けする。"""

    def __init__(self) -> None:
        self.ns: dict = {"__name__": "__user__"}
        _setup_matplotlib(self.ns)
        self.cell_no = 0

    def run(self, code: str) -> dict:
        self.cell_no += 1
        filename = f"<cell {self.cell_no}>"
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)

        out, err = io.StringIO(), io.StringIO()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out, err
        displayed: str | None = None
        error: str | None = None
        try:
            tree = ast.parse(code, filename=filename)
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                head = ast.Module(body=tree.body[:-1], type_ignores=[])
                last = tree.body[-1]
                exec(compile(head, filename, "exec"), self.ns)
                value = eval(compile(ast.Expression(last.value), filename, "eval"), self.ns)
                displayed = _display(value)
            else:
                exec(compile(tree, filename, "exec"), self.ns)
        except SystemExit:
            error = "SystemExit: セル実行ではプログラムの終了を試みられません"
        except BaseException:
            error = _format_error()
        finally:
            sys.stdout, sys.stderr = old_out, old_err

        return {
            "ok": error is None,
            "stdout": out.getvalue(),
            "stderr": err.getvalue(),
            "result": displayed,
            "error": error,
            "images": _collect_figures(),
        }


def _write(payload: dict) -> None:
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    os.write(PROTOCOL_FD, data)


def main() -> int:
    runner = Runner()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            _write({"id": None, "ok": False, "error": f"不正なリクエスト: {exc}"})
            continue
        try:
            result = runner.run(request.get("code", ""))
        except BaseException:
            result = {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": _format_error(),
                "images": [],
            }
        result["id"] = request.get("id")
        _write(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
