"""PydanticAI による型付き LLM 出力。"""

from __future__ import annotations

from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel
from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError
from pydantic_ai.models import Model, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from curioquest.llm.base import LLMError

OutputT = TypeVar("OutputT", bound=BaseModel)


class StructuredLLM(Protocol):
    """検証済み Pydantic モデルを返す LLM インターフェース。"""

    def complete(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> OutputT:
        """PydanticAI で構造化出力を生成する。"""


class PydAIStructuredLLM:
    """OpenAI 互換 API を PydanticAI の PromptedOutput 経由で呼ぶ。"""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        timeout: float = 1800.0,
        attempts: int = 2,
        model: Model | None = None,
    ) -> None:
        self._model = model or OpenAIChatModel(
            model_name or "qwen2.5",
            provider=OpenAIProvider(
                base_url=base_url,
                api_key=api_key or "not-needed",
            ),
        )
        self._timeout = timeout
        self._attempts = max(1, attempts)

    def complete(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> OutputT:
        selected_model = self._model
        if model and isinstance(selected_model, OpenAIChatModel):
            selected_model = OpenAIChatModel(
                model,
                provider=selected_model.provider,
            )
        agent = Agent(
            selected_model,
            output_type=PromptedOutput(output_model),
            system_prompt=system,
            retries=2,
        )
        try:
            result = self._run_with_retry(
                agent,
                prompt,
                temperature=temperature,
            )
        except ModelHTTPError as exc:
            raise LLMError(
                f"構造化 LLM API がエラーを返しました: {exc}",
                status_code=exc.status_code,
            ) from exc
        except (AgentRunError, httpx.HTTPError, TimeoutError) as exc:
            raise LLMError(f"構造化 LLM の応答を取得できません: {exc}") from exc
        return result.output

    def _run_with_retry(self, agent: Agent, prompt: str, *, temperature: float):
        """タイムアウト系の過渡的な失敗だけを限回リトリ一する。"""
        for attempt in range(self._attempts):
            try:
                return agent.run_sync(
                    prompt,
                    model_settings=ModelSettings(temperature=temperature, timeout=self._timeout),
                )
            except (httpx.TimeoutException, TimeoutError):
                if attempt + 1 >= self._attempts:
                    raise


class FakeStructuredLLM:
    """テスト向けの、応答を明示的に設定する構造化 LLM。"""

    def __init__(self, responses: list[BaseModel | dict[str, object]] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> OutputT:
        self.calls.append(
            {
                "output_model": output_model,
                "system": system,
                "prompt": prompt,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise LLMError(f"{output_model.__name__} の FakeStructuredLLM 応答が設定されていません")
        response = self._responses.pop(0)
        if isinstance(response, output_model):
            return response
        return output_model.model_validate(response)
