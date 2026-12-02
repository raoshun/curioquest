"""DuckDuckGo と Tavily の検索、および URL 本文取得の実装。

DuckDuckGo は API キー不要なので自宅 LAN 構成の既定値にする。
Tavily は AI エージェント向けの抜粋を返すため TAVILY_API_KEY を設定したときの優先候補にする。
"""

from __future__ import annotations

import re
import urllib.parse
from html import unescape

import httpx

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

_DDG_HTML_ENDPOINT = "https://html.duckduckgo.com/html/"
_TAVILY_SEARCH_ENDPOINT = "https://api.tavily.com/search"

_RESULT_ANCHOR = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
    re.DOTALL,
)
_RESULT_SNIPPET = re.compile(
    r'<(?:a|div)[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(?P<snippet>.*?)</(?:a|div)>',
    re.DOTALL,
)


class DuckDuckGoSearch:
    """API キー不要の DuckDuckGo HTML 検索。"""

    def __init__(
        self,
        *,
        region: str = "jp-jp",
        timeout: float = SEARCH_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self._region = region
        self._client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
        )

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
        payload = {"q": query, "kl": self._region}
        try:
            response = self._client.post(_DDG_HTML_ENDPOINT, data=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise SearchError(
                f"DuckDuckGo がエラーを返しました: {exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            raise SearchError(f"DuckDuckGo に接続できません: {exc}") from exc
        if _is_ddg_anomaly(response):
            raise SearchError(
                "DuckDuckGo にボット拒否 (anomaly) されました。時間をおくか、"
                "CURIOQUEST_WEB_SEARCH_PROVIDER=tavily と TAVILY_API_KEY を設定してください。"
            )
        results = parse_duckduckgo_html(response.text, max_results=max_results)
        if not results:
            raise SearchError("DuckDuckGo の応答から検索結果を解析できませんでした")
        return results


def _is_ddg_anomaly(response: httpx.Response) -> bool:
    """DuckDuckGo のボット対策ページ (202 anomaly) かどうかを判定する。"""
    if response.status_code == 202:
        return True
    head = response.text[:2000].lower()
    return "anomaly" in head and "result__a" not in response.text


def parse_duckduckgo_html(
    html: str, *, max_results: int = DEFAULT_MAX_RESULTS
) -> list[SearchResult]:
    """DuckDuckGo HTML 検索の応答本文から結果一覧を抽出する。"""
    anchors = list(_RESULT_ANCHOR.finditer(html))
    snippets = [_strip_tag_tags(m.group("snippet")) for m in _RESULT_SNIPPET.finditer(html)]
    results: list[SearchResult] = []
    for index, match in enumerate(anchors):
        url = _clean_ddg_url(unescape(match.group("href")))
        title = _strip_tag_tags(match.group("title"))
        if not url or not title:
            continue
        snippet = snippets[index] if index < len(snippets) else ""
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= max_results:
            break
    return results


def _clean_ddg_url(href: str) -> str:
    """KL redirect 形式 (//duckduckgo.com/l/?uddg=...) を実 URL に戻す。"""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlsplit(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg")
        if target:
            return unescape(target[0])
        return ""
    if not parsed.scheme.startswith("http"):
        return ""
    return href


def _strip_tag_tags(fragment: str) -> str:
    """結果フラグメントの <b> 等の装飾タグと空白を正規化する。"""
    text = re.sub(r"<[^>]+>", "", fragment)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()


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
