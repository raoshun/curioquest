"""ウェブ検索の抽象化。

検索 (web_search) と本文取得 (web_fetch) を分ける。検索エンジンは差し替え可能にし、
Copilot SDK などの外部エージェントからも MCP 経由で同じ実装を再利用できるようにする。
検索結果・取得ページは信頼できない外部入力として扱い、LLM への注入時は出典を明示する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

# 外部 API 呼び出しの既定タイムアウト (秒)
SEARCH_TIMEOUT_SECONDS = 15.0
FETCH_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_LIMIT = 10
USER_AGENT = "CurioQuestBot/0.1 (home learning assistant)"


class SearchError(RuntimeError):
    """ウェブ検索またはページ取得の失敗。"""


@dataclass(frozen=True)
class SearchResult:
    """検索結果 1 件。出典管理のため url と取得根拠 (snippet) を必ず保持する。"""

    title: str
    url: str
    snippet: str
    published: str | None = None

    def as_citation(self) -> str:
        """LLM プロンプトや UI に使う 引用形式の 1 行テキスト。"""
        line = f"- {self.title}: {self.url}"
        if self.published:
            line += f" (公開: {self.published})"
        return line


@runtime_checkable
class WebSearchProvider(Protocol):
    """検索クエリから検索結果を返すプロバイダ。"""

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
        """query に一致する検索結果を高順位から返す。失敗時は SearchError。"""


@runtime_checkable
class WebFetchProvider(Protocol):
    """指定 URL の本文テキストを取得するプロバイダ。"""

    def fetch(self, url: str, *, max_chars: int) -> str:
        """URL の本文テキストを max_chars 以内で返す。失敗時は SearchError。"""
