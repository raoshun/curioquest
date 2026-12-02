"""Settings から LLM プロバイダを組み立てる。

`llm_base_url` が `fake://` のときは FakeLLM を返し、開発・テストでモデルを起動せずに済ませる。
"""

from __future__ import annotations

from curioquest.config import Settings
from curioquest.llm.base import LLMProvider
from curioquest.llm.fake import FakeLLM
from curioquest.llm.openai_compat import OpenAICompatLLM
from curioquest.llm.structured import FakeStructuredLLM, PydAIStructuredLLM, StructuredLLM
from curioquest.search.base import SearchError, WebSearchProvider
from curioquest.search.providers import DuckDuckGoSearch, HttpFetcher, TavilySearch
from curioquest.search.wrapper import WebSearchingLLM

FAKE_SCHEME = "fake://"
WEB_SEARCH_OFF = "off"
WEB_SEARCH_DUCKDUCKGO = "duckduckgo"
WEB_SEARCH_DDGS = "ddgs"  # duckduckgo と同じ (ddgs パッケージ経由)
WEB_SEARCH_TAVILY = "tavily"


def provider_from_settings(settings: Settings) -> LLMProvider:
    """設定に応じた LLM プロバイダを生成する。検索が有効なら WebSearchingLLM でラップする。"""
    if settings.llm_base_url.startswith(FAKE_SCHEME):
        base: LLMProvider = FakeLLM()
    else:
        base = OpenAICompatLLM(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
        )
    search = search_from_settings(settings)
    if search is None:
        return base
    return WebSearchingLLM(
        base,
        search=search,
        fetcher=HttpFetcher(),
        max_results=settings.web_search_max_results,
    )


def search_from_settings(settings: Settings) -> WebSearchProvider | None:
    """設定された検索プロバイダを生成する。off (既定) または未指定なら None。

    既定 off は外部 Web アクセスを明示的なオプトインにするため。
    """
    name = settings.web_search_provider.strip().lower()
    if name in ("", WEB_SEARCH_OFF):
        return None
    if name == WEB_SEARCH_TAVILY:
        if not settings.tavily_api_key:
            raise SearchError(
                "tavily を選ぶには TAVILY_API_KEY (または CURIOQUEST_TAVILY_API_KEY) が必要です"
            )
        return TavilySearch(api_key=settings.tavily_api_key)
    if name in (WEB_SEARCH_DUCKDUCKGO, WEB_SEARCH_DDGS):
        return DuckDuckGoSearch()
    raise SearchError(
        f"不明な web_search_provider です: {settings.web_search_provider} "
        "(off|duckduckgo|ddgs|tavily)"
    )


def structured_from_settings(settings: Settings) -> StructuredLLM:
    """Settings に対応する構造化出力 LLM を生成する。"""
    if settings.llm_base_url.startswith(FAKE_SCHEME):
        return FakeStructuredLLM()
    return PydAIStructuredLLM(
        base_url=settings.llm_base_url,
        model_name=settings.llm_model,
        api_key=settings.llm_api_key,
    )
