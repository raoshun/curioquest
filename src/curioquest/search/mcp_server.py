"""stdio MCP サーバー (Web Search / Web Fetch)。

Copilot SDK は MCP サーバー (stdio / HTTP) に対応しているため、このサーバーを
接続すると CurioQuest の検索実装をどのエージェントからも再利用できる。
追加依存を避けるため MCP (JSON-RPC 2.0, 1 行 1 メッセージ) は stdlib のみで実装する。

起動例 (Copilot SDK 側の mcp server 設定):
    command: "curioquest-search-mcp"  # または "python", "-m", "curioquest.search.mcp_server"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, TextIO

from curioquest.search.base import (
    DEFAULT_MAX_RESULTS,
    MAX_RESULTS_LIMIT,
    SearchError,
    WebFetchProvider,
    WebSearchProvider,
)
from curioquest.search.html import DEFAULT_MAX_CHARS

PROTOCOL_VERSION = "2025-03-26"
SERVER_NAME = "curioquest-web-search"
SERVER_VERSION = "0.1.0"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32603

_TOOLS = [
    {
        "name": "web_search",
        "description": (
            "ウェブを検索して、タイトル・URL・抜粋を順に返す。"
            "最新情報や事実確認に使い、回答には必ず URL を出典として挙げる。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "検索クエリ"},
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_RESULTS_LIMIT,
                    "default": DEFAULT_MAX_RESULTS,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": "指定 URL の本文を読む。検索結果から本当に読むページを絞って使う。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "取得する URL"},
                "max_chars": {
                    "type": "integer",
                    "minimum": 200,
                    "default": DEFAULT_MAX_CHARS,
                    "description": "返す本文の上限文字数",
                },
            },
            "required": ["url"],
        },
    },
]


def _text_content(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _search_result_payload(results: Iterable[Any]) -> dict[str, Any]:
    items = [
        {
            "title": r.title,
            "url": r.url,
            "snippet": r.snippet,
            "published": r.published,
        }
        for r in results
    ]
    return {"content": [_text_content(json.dumps(items, ensure_ascii=False, indent=2))]}


@dataclass
class SearchServer:
    """JSON-RPC メッセージを処理する MCP サーバーのコア。テストから直接呼べる。"""

    search: WebSearchProvider
    fetcher: WebFetchProvider | None = None
    server_info: dict[str, Any] = field(
        default_factory=lambda: {"name": SERVER_NAME, "version": SERVER_VERSION}
    )

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}
        if req_id is None:
            return None  # notification (notifications/initialized など) は応答しない
        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": self.server_info,
                }
                return self._success(req_id, result)
            if method in ("tools/list", "list_tools"):
                return self._success(req_id, {"tools": _TOOLS})
            if method == "tools/call":
                return self._success(req_id, self.call_tool(params))
            if method == "ping":
                return self._success(req_id, {})
        except SearchError as exc:
            return self._error(req_id, INTERNAL_ERROR, str(exc))
        return self._error(req_id, METHOD_NOT_FOUND, f"未対応のメソッドです: {method}")

    def call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name == "web_search":
            query = str(arguments.get("query") or "").strip()
            if not query:
                raise SearchError("query は必須です")
            max_results = int(arguments.get("max_results") or DEFAULT_MAX_RESULTS)
            results = self.search.search(query, max_results=min(max_results, MAX_RESULTS_LIMIT))
            return {**_search_result_payload(results), "isError": False}
        if name == "web_fetch":
            if self.fetcher is None:
                raise SearchError("このサーバー構成では web_fetch は利用できません")
            url = str(arguments.get("url") or "").strip()
            if not url:
                raise SearchError("url は必須です")
            max_chars = int(arguments.get("max_chars") or DEFAULT_MAX_CHARS)
            text = self.fetcher.fetch(url, max_chars=max_chars)
            return {"content": [_text_content(text)], "isError": False}
        raise SearchError(f"未対応のツールです: {name}")

    @staticmethod
    def _success(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def serve(streams: tuple[TextIO, TextIO], server: SearchServer) -> None:
    """1 行 1 JSON-RPC メッセージのループを EOF まで回す。"""
    reader, writer = streams
    for line in reader:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            response: dict[str, Any] | None = SearchServer._error(
                None, PARSE_ERROR, "JSON として解析できません"
            )
        else:
            if not isinstance(request, dict):
                response = SearchServer._error(
                    None, INVALID_REQUEST, "リクエストはオブジェクトである必要があります"
                )
            else:
                response = server.handle(request)
        if response is not None:
            writer.write(json.dumps(response, ensure_ascii=False) + "\n")
            writer.flush()


def _default_streams() -> tuple[TextIO, TextIO]:
    return (sys.stdin, sys.stdout)


def build_server_from_env() -> SearchServer:
    """設定環境変数から検索プロバイダを組み立てる (設定の読み取りは config 側に寄せる)。"""
    from curioquest.config import settings_from_env
    from curioquest.llm.factory import search_from_settings

    settings = settings_from_env()
    search = search_from_settings(settings)
    if search is None:
        raise SystemExit(
            "検索プロバイダが無効です。CURIOQUEST_WEB_SEARCH_PROVIDER を設定してください。"
        )
    from curioquest.search.providers import HttpFetcher

    return SearchServer(search=search, fetcher=HttpFetcher())


def main(argv: list[str] | None = None, streams: tuple[TextIO, TextIO] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="curioquest-search-mcp", description="Web Search MCP")
    parser.add_argument(
        "--provider", default=None, help="検索プロバイダ上書き (duckduckgo|ddgs|tavily)"
    )
    args = parser.parse_args(argv)
    if args.provider:
        import os

        os.environ["CURIOQUEST_WEB_SEARCH_PROVIDER"] = args.provider
    serve(streams or _default_streams(), build_server_from_env())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
