"""ddgs と Tavily の検索、および URL 本文取得の実装。

ddgs は API キー不要なので自宅 LAN 構成の既定値にする。
以前は html.duckduckgo.com を直接スクレイピングしていたが、ボット拒否に弱かったため
複数バックエンドを自動選択・リトライする ddgs パッケージへ切り替えた。
Tavily は AI エージェント向けの抜粋を返すため TAVILY_API_KEY を設定したときの優先候補にする。
"""

from __future__ import annotations

from typing import Any

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from curioquest.search.base import (
    DEFAULT_MAX_RESULTS,
    FETCH_TIMEOUT_SECONDS,
    MAX_RESULTS_LIMIT,
    SEARCH_TIMEOUT_SECONDS,
    USER_AGENT,
    SearchError,
    SearchResult,
)
from curioquest.search.html import DEFAULT_MAX_CHARS, html_to_text

_TAVILY_SEARCH_ENDPOINT = "https://api.tavily.com/search"


class DuckDuckGoSearch:
    """API キー不要の DuckDuckGo 検索 (ddgs パッケージ経由)。"""

    def __init__(
        self,
        *,
        region: str = "jp-jp",
        backend: str = "auto",
        timeout: float = SEARCH_TIMEOUT_SECONDS,
        client: DDGS | None = None,
    ) -> None:
        self._region = region
        self._backend = backend
        self._timeout = timeout
        self._client = client or DDGS(timeout=timeout)

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
        try:
            raw = self._client.text(
                query,
                region=self._region,
                max_results=max_results,
                backend=self._backend,
                timeout=self._timeout,
            )
        except RatelimitException as exc:
            raise SearchError(f"DuckDuckGo の利用制限に達しました: {exc}") from exc
        except TimeoutException as exc:
            raise SearchError(f"DuckDuckGo の検索がタイムアウトしました: {exc}") from exc
        except DDGSException as exc:
            if _is_no_results(exc):
                return []
            raise SearchError(
                f"DuckDuckGo 検索に失敗しました: {exc} "
                "(時間をおくか、CURIOQUEST_WEB_SEARCH_PROVIDER=tavily を検討してください)"
            ) from exc
        return _map_ddgs_results(raw, max_results=max_results)


def _is_no_results(exc: Exception) -> bool:
    """ddgs が「結果なし」で投げる例外かどうかを判定する。"""
    return "no results found" in str(exc).lower()


def _map_ddgs_results(
    raw: list[dict[str, Any]], *, max_results: int = DEFAULT_MAX_RESULTS
) -> list[SearchResult]:
    """ddgs の結果 dict (title/href/body) の一覧を SearchResult へ変換する。"""
    results: list[SearchResult] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href") or "")
        title = str(item.get("title") or "")
        if not url or not title or _is_sponsored(url):
            continue
        results.append(SearchResult(title=title, url=url, snippet=str(item.get("body") or "")))
        if len(results) >= max_results:
            break
    return results


def _is_sponsored(url: str) -> bool:
    """検索連動広告のリンクリダイレクト (例: Bing ads) を除外する。"""
    return "/aclick" in url or "googleadservices" in url or "googleads.g" in url


class TavilySearch:
    """Tavily 検索 (AI 向け抜粋)。TAVILY_API_KEY が必要。"""

    def __init__(
        self,
        *,
        api_key: str,
        timeout: float = SEARCH_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise SearchError("Tavily を使うには API キーが必要です")
        self._api_key = api_key
        self._client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
        )

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
        body = {"query": query, "max_results": min(max_results, MAX_RESULTS_LIMIT)}
        try:
            response = self._client.post(
                _TAVILY_SEARCH_ENDPOINT,
                json=body,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise SearchError(f"Tavily がエラーを返しました: {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise SearchError(f"Tavily に接続できません: {exc}") from exc
        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            raise SearchError(f"Tavily の応答形式が想定外です: {data!r}")
        results: list[SearchResult] = []
        for item in raw_results[:max_results]:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "")
            if not url:
                continue
            results.append(
                SearchResult(
                    title=str(item.get("title") or url),
                    url=url,
                    snippet=str(item.get("content") or ""),
                    published=item.get("published_date")
                    if isinstance(item.get("published_date"), str)
                    else None,
                )
            )
        return results


class HttpFetcher:
    """任意 URL の本文テキスト取得。HTML は平坦化して返す。"""

    def __init__(
        self,
        *,
        timeout: float = FETCH_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self._client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )

    def fetch(self, url: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
        try:
            response = self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise SearchError(f"ページ取得に失敗しました: {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise SearchError(f"ページに接続できません: {exc}") from exc
        content_type = response.headers.get("content-type", "")
        body = response.text
        if "html" in content_type.lower() or body.lstrip()[:1] == "<":
            return html_to_text(body, max_chars=max_chars)
        if len(body) > max_chars > 0:
            body = body[:max_chars].rstrip() + "…"
        return body
