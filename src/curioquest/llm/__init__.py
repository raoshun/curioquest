"""LLM プロバイダパッケージ。

既定で OpenAI 互換プロバイダを提供する。高速化・評価分離の設定は Settings 経由。
"""

from __future__ import annotations

from curioquest.llm.base import (
    ChatMessage,
    GeneratedMission,
    LLMError,
    LLMProvider,
    ThinkingEvaluation,
)
from curioquest.llm.fake import FakeLLM
from curioquest.llm.openai_compat import OpenAICompatClient, OpenAICompatLLM
from curioquest.llm.structured import FakeStructuredLLM, PydAIStructuredLLM, StructuredLLM

__all__ = [
    "ChatMessage",
    "FakeLLM",
    "GeneratedMission",
    "LLMError",
    "LLMProvider",
    "FakeStructuredLLM",
    "OpenAICompatClient",
    "OpenAICompatLLM",
    "PydAIStructuredLLM",
    "StructuredLLM",
    "ThinkingEvaluation",
]
