"""テスト・デモ用の検索スタブ。ネットワークを使わず決定論的に動作する。"""

from __future__ import annotations

from dataclasses import dataclass, field

from curioquest.search.base import SearchError, SearchResult


@dataclass
class FakeSearch:
    """WebSearchProvider スタブ。results を返し、query を記録する。"""

    results: list[SearchResult] = field(default_factory=list)
    fail: bool = False
    queries: list[str] = field(default_factory=list)

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        if self.fail:
            raise SearchError("FakeSearch は失敗するよう設定されています")
        return self.results[:max_results]


@dataclass
class FakeFetcher:
    """WebFetchProvider スタブ。url -> text の対応表を返す。"""

    pages: dict[str, str] = field(default_factory=dict)
    fail: bool = False
    urls: list[str] = field(default_factory=list)

    def fetch(self, url: str, *, max_chars: int = 6000) -> str:
        self.urls.append(url)
        if self.fail or url not in self.pages:
            raise SearchError(f"FakeFetcher に {url} のページがありません")
        return self.pages[url][:max_chars]
