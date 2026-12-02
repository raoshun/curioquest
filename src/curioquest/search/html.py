"""HTML から読み出し用のテキストを抽出する最小ユーティリティ。

外部の Web ページは構造化されていないため、strict なパーサを持たず
script/style を落としてからタグを除去し、空白を正規化する。
"""

from __future__ import annotations

import re
from html import unescape

_SCRIPT_STYLE = re.compile(r"<(script|style)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_BREAK_TAG = re.compile(r"</?(?:p|br|div|li|h[1-6]|tr|section|article)\b[^>]*>", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")

DEFAULT_MAX_CHARS = 6000


def html_to_text(html: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """HTML を平坦なテキストへ変換し、max_chars で切る。"""
    text = _SCRIPT_STYLE.sub(" ", html)
    text = _COMMENT.sub(" ", text)
    text = _BREAK_TAG.sub("\n", text)
    text = _TAG.sub(" ", text)
    text = unescape(text)
    text = text.replace("\u00a0", " ")
    text = _SPACES.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    text = text.strip()
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text
