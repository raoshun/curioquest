"""ウェブ検索モジュールのテスト。ネットワークは MockTransport で代用する。"""

from __future__ import annotations

import json

import httpx
import pytest
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from curioquest.config import Settings
from curioquest.llm.base import ChatMessage
from curioquest.llm.factory import provider_from_settings, search_from_settings
from curioquest.llm.fake import FakeLLM
from curioquest.search.base import SearchError, SearchResult
from curioquest.search.fake import FakeFetcher, FakeSearch
from curioquest.search.html import html_to_text
from curioquest.search.mcp_server import SearchServer, serve
from curioquest.search.providers import (
    DuckDuckGoSearch,
    HttpFetcher,
    TavilySearch,
)
from curioquest.search.wrapper import WebSearchingLLM, build_search_context, parse_decision

# --- ddgs スタブ ---------------------------------------------------------------


class FakeDDGS:
    """ddgs.DDGS の代わり。text() の戻り値と例外を差し替えられる。"""

    def __init__(self, results=None, raises=None) -> None:
        self._results = results or []
        self._raises = raises
        self.calls: list[tuple[str, dict]] = []

    def text(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self._raises is not None:
            raise self._raises
        return self._results


# --- HTML テキスト化 -----------------------------------------------------------


def test_html_to_text_strips_script_and_collapses_whitespace() -> None:
    html = (
        "<html><head><script>var a=1;</script></head>"
        "<body><p>あ</p><br><p>い&amp;ろ</p></body></html>"
    )
    text = html_to_text(html)
    assert "var a=1" not in text
    assert text.split() == ["あ", "い&ろ"]


def test_html_to_text_truncates_with_marker() -> None:
    text = html_to_text("<p>" + "あ" * 100 + "</p>", max_chars=10)
    assert text.startswith("あ" * 10)
    assert text.endswith("…")


# --- 検索プロバイダ -----------------------------------------------------------


def test_ddgs_search_maps_results_and_options() -> None:
    client = FakeDDGS(
        results=[
            {
                "title": "ネコの すばらしい 世界",
                "href": "https://example.com/cats",
                "body": "哺乳類",
            },
            {"title": "イヌについて", "href": "https://example.org/dogs", "body": "伴侶動物"},
        ]
    )
    search = DuckDuckGoSearch(client=client)
    results = search.search("ネコ 生態", max_results=2)
    assert [r.url for r in results] == ["https://example.com/cats", "https://example.org/dogs"]
    assert results[0].title == "ネコの すばらしい 世界"
    assert results[0].snippet == "哺乳類"
    query, kwargs = client.calls[0]
    assert query == "ネコ 生態"
    assert kwargs["region"] == "jp-jp"
    assert kwargs["max_results"] == 2
    assert kwargs["backend"] == "auto"


def test_ddgs_search_skips_sponsored_and_incomplete_rows() -> None:
    client = FakeDDGS(
        results=[
            {
                "title": "広告",
                "href": "https://www.bing.com/aclick?ld=abc",
                "body": "スポンサー",
            },
            {"title": "", "href": "https://example.com/x", "body": "タイトルなし"},
            {"title": "本体", "href": "https://example.com/ok", "body": "", "published": None},
        ]
    )
    search = DuckDuckGoSearch(client=client)
    results = search.search("ネコ")
    assert [r.url for r in results] == ["https://example.com/ok"]


def test_ddgs_search_no_results_returns_empty() -> None:
    client = FakeDDGS(raises=DDGSException("No results found."))
    assert DuckDuckGoSearch(client=client).search("存在しない語") == []


def test_ddgs_search_wraps_errors() -> None:
    for exc, pattern in [
        (RatelimitException("429"), "利用制限"),
        (TimeoutException("timed out"), "タイムアウト"),
        (DDGSException("connection boom"), "検索に失敗"),
    ]:
        search = DuckDuckGoSearch(client=FakeDDGS(raises=exc))
        with pytest.raises(SearchError, match=pattern):
            search.search("x")


def test_tavily_search_maps_results() -> None:
    payload = {
        "results": [
            {
                "title": "Tavily 結果",
                "url": "https://tavily.example/a",
                "content": "抜粋テキスト",
                "published_date": "2026-01-02",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tvly-test"
        return httpx.Response(200, json=payload)

    search = TavilySearch(
        api_key="tvly-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    results = search.search("最新 ニュース")
    assert results[0].url == "https://tavily.example/a"
    assert results[0].published == "2026-01-02"
    assert "抜粋" in results[0].snippet


def test_tavily_requires_api_key() -> None:
    with pytest.raises(SearchError):
        TavilySearch(api_key="")


def test_http_fetcher_flattens_html_and_limits_chars() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><body><h1>見出し</h1><p>" + "本文" * 100 + "</p></body></html>",
        )

    fetcher = HttpFetcher(client=httpx.Client(transport=httpx.MockTransport(handler)))
    text = fetcher.fetch("https://example.com/page", max_chars=20)
    assert text.startswith("見出し")
    assert "<" not in text
    assert len(text) <= 21  # カットマーカー分


def test_http_fetcher_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    fetcher = HttpFetcher(client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(SearchError):
        fetcher.fetch("https://example.com/missing", max_chars=100)


# --- 検索ラッパー -------------------------------------------------------------


def test_parse_decision_variants() -> None:
    assert parse_decision("NO_SEARCH") is None
    assert parse_decision("SEARCH") == ("search", "")
    assert parse_decision("SEARCH: ネコ 平均寿命") == ("search", "ネコ 平均寿命")
    assert parse_decision("fetch: https://example.com/a") == ("fetch", "https://example.com/a")
    assert parse_decision("model が日本語で説明を開始した") is None


def test_wrapper_searches_when_llm_requests_and_injects_citations() -> None:
    inner = FakeLLM(
        responses=["SEARCH: ネコ 平均寿命", "平均寿命は約 15 年だよ (出典: example.com)"]
    )
    search = FakeSearch(
        results=[SearchResult(title="Cat", url="https://example.com", snippet="15 years")]
    )
    provider = WebSearchingLLM(inner, search=search)
    answer = provider.generate_response([ChatMessage.user("ネコの平均寿命は？")])
    assert answer.startswith("平均寿命")
    assert search.queries == ["ネコ 平均寿命"]
    # 2 回目の呼び出し (検索後) には検索結果 system メッセージが注入されている
    injected = inner.calls[1]["messages"]
    context = [m for m in injected if m.role == "system" and "example.com" in m.content]
    assert context, "検索結果の引用が注入されていない"
    assert "信頼できない" in context[0].content


def test_wrapper_falls_back_when_search_fails() -> None:
    inner = FakeLLM(responses=["SEARCH", "検索が使えなくても答えられる範囲で答える"])
    search = FakeSearch(fail=True)
    provider = WebSearchingLLM(inner, search=search)
    answer = provider.generate_response([ChatMessage.user("今週のニュースは？")])
    assert answer.startswith("検索が使えなくても")
    # 検索失敗後の生成には検索結果が注入されていない
    assert not [m for m in inner.calls[1]["messages"] if "信頼できない" in m.content]


def test_wrapper_fetches_page_when_llm_requests() -> None:
    inner = FakeLLM(responses=["FETCH: https://example.com/page", "ページによれば要点はこれ"])
    fetcher = FakeFetcher(pages={"https://example.com/page": "ページの要点はこれ"})
    provider = WebSearchingLLM(inner, search=FakeSearch(), fetcher=fetcher)
    provider.generate_response([ChatMessage.user("このページ読んで")])
    assert fetcher.urls == ["https://example.com/page"]
    injected = inner.calls[1]["messages"]
    assert any("ページの要点はこれ" in m.content for m in injected if m.role == "system")


def test_wrapper_empty_search_query_uses_latest_user_message() -> None:
    inner = FakeLLM(responses=["SEARCH", "はい"])
    search = FakeSearch(results=[SearchResult(title="t", url="https://e", snippet="s")])
    provider = WebSearchingLLM(inner, search=search)
    provider.generate_response(
        [ChatMessage.system("system"), ChatMessage.user("パンの作り方教えて")]
    )
    assert search.queries == ["パンの作り方教えて"]


def test_wrapper_delegates_evaluation_and_mission() -> None:
    inner = FakeLLM()
    provider = WebSearchingLLM(inner, search=FakeSearch())
    provider.evaluate_thinking([ChatMessage.user("考えたよ")])
    assert inner.calls[-1]["kind"] == "evaluate_thinking"


def test_build_search_context_lists_citations() -> None:
    context = build_search_context(
        [SearchResult(title="A", url="https://a", snippet="sa", published="2026-01-01")]
    )
    assert "https://a" in context
    assert "抜粋: sa" in context
    assert "公開: 2026-01-01" in context


# --- MCP サーバー -------------------------------------------------------------


def _requests() -> list[dict]:
    return [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "web_search",
                "arguments": {"query": "カバ 走 速い", "max_results": 2},
            },
        },
    ]


def test_mcp_server_handles_initialize_tools_and_search() -> None:
    search = FakeSearch(
        results=[
            SearchResult(title="カバ", url="https://a", snippet="速い"),
            SearchResult(title="カバ 速度", url="https://b", snippet="時速40km"),
        ]
    )
    server = SearchServer(search=search, fetcher=FakeFetcher())
    responses = [server.handle(req) for req in _requests()]
    init = responses[0]
    assert isinstance(init, dict)
    assert init["result"]["serverInfo"]["name"] == "curioquest-web-search"
    assert init["result"]["capabilities"] == {"tools": {}}
    assert responses[1] is None  # notification には応答しない
    tools = responses[2]["result"]["tools"]
    assert [t["name"] for t in tools] == ["web_search", "web_fetch"]
    call = responses[3]["result"]
    assert call["isError"] is False
    payload = json.loads(call["content"][0]["text"])
    assert payload[0]["url"] == "https://a"
    assert search.queries == ["カバ 走 速い"]


def test_mcp_server_unknown_method_and_tool_errors() -> None:
    server = SearchServer(search=FakeSearch())
    unknown = server.handle({"jsonrpc": "2.0", "id": 9, "method": "resources/list"})
    assert isinstance(unknown, dict)
    assert unknown["error"]["code"] == -32601
    bad_tool = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        }
    )
    assert isinstance(bad_tool, dict)
    assert bad_tool["error"]["code"] == -32603


def test_mcp_server_fetch_requires_configured_fetcher() -> None:
    server = SearchServer(search=FakeSearch())
    response = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "web_fetch", "arguments": {"url": "https://x"}},
        }
    )
    assert isinstance(response, dict)
    assert response["error"]["code"] == -32603


def test_serve_reads_lines_and_writes_responses() -> None:
    import io

    lines = "\n".join(json.dumps(r) for r in _requests()) + "\n"
    out = io.StringIO()
    serve((io.StringIO(lines), out), SearchServer(search=FakeSearch(), fetcher=FakeFetcher()))
    written = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in written] == [1, 2, 3]


# --- 設定とファクトリ ---------------------------------------------------------


def test_default_settings_keep_web_search_off() -> None:
    assert Settings().web_search_provider == "off"
    assert search_from_settings(Settings()) is None
    provider = provider_from_settings(Settings(llm_base_url="fake://"))
    assert isinstance(provider, FakeLLM)


def test_factory_wraps_llm_when_search_enabled() -> None:
    settings = Settings(llm_base_url="fake://", web_search_provider="duckduckgo")
    provider = provider_from_settings(settings)
    assert isinstance(provider, WebSearchingLLM)


def test_factory_search_provider_selection() -> None:
    ddg = search_from_settings(Settings(web_search_provider="duckduckgo"))
    assert isinstance(ddg, DuckDuckGoSearch)
    alias = search_from_settings(Settings(web_search_provider="ddgs"))
    assert isinstance(alias, DuckDuckGoSearch)
    tavily = search_from_settings(
        Settings(web_search_provider="tavily", tavily_api_key="k")
    )
    assert isinstance(tavily, TavilySearch)
    with pytest.raises(SearchError):
        search_from_settings(Settings(web_search_provider="tavily"))
    with pytest.raises(SearchError):
        search_from_settings(Settings(web_search_provider="google"))


def test_settings_from_env_reads_web_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CURIOQUEST_WEB_SEARCH_PROVIDER", "Tavily")
    monkeypatch.setenv("TAVILY_API_KEY", "env-key")
    monkeypatch.setenv("CURIOQUEST_WEB_SEARCH_MAX_RESULTS", "3")
    from curioquest.config import settings_from_env

    loaded = settings_from_env()
    assert loaded.web_search_provider == "tavily"
    assert loaded.tavily_api_key == "env-key"
    assert loaded.web_search_max_results == 3
    assert Settings().web_search_max_results == 5
