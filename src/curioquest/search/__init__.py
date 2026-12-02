"""ウェブ検索機能 (Copilot SDK 等のエージェントからも再利用できる独立レイヤー)。

検索 (web_search) と本文取得 (web_fetch) を分けた 2 プロトコルで提供する。

- providers: ddgs パッケージ経由の DuckDuckGo (キー不要) と Tavily (キーが必要) の検索実装
- wrapper:   既存 LLMProvider に検索結果を文脈として注入するラッパー
- mcp_server: stdio の MCP サーバー。Copilot SDK の MCP 連携から接続できる
"""
