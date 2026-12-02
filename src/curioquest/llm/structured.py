"""PydanticAI による型付き LLM 出力。

`complete` は結果が揃ってからまとめて返す同期呼び出し、
`complete_stream` は思考の断片 (ThoughtDelta)・返信の断片 (ReplyDelta) を
逐次 yield して最後に検証済みモデル (Completed) を返すストリーミング版。
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel
from pydantic_ai import Agent, PromptedOutput, Tool
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError
from pydantic_ai.models import Model, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from curioquest.llm.base import LLMError

logger = logging.getLogger("curioquest.llm.structured")

OutputT = TypeVar("OutputT", bound=BaseModel)


@dataclass(frozen=True)
class ThoughtDelta:
    """モデルの思考内容の断片（表示専用。検証には含まれない）。"""

    text: str


@dataclass(frozen=True)
class ReplyDelta:
    """返信 (reply フィールド) テキストの断片。"""

    text: str


@dataclass(frozen=True)
class Completed:
    """ストリーム終了。result は検証済みの output_model インスタンス。"""

    result: Any


StreamEvent = ThoughtDelta | ReplyDelta | Completed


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
        tools: Sequence[Tool] = (),
    ) -> OutputT:
        """PydanticAI で構造化出力を生成する。

        tools にはモデルが自発的に呼べる関数ツールを渡せる（ウェブ検索など）。
        """


class StreamingStructuredLLM(Protocol):
    """complete に加えて、思考・返信の差分を逐次出せる構造化 LLM。"""

    def complete(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> OutputT: ...

    def complete_stream(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> Iterator[StreamEvent]: ...


_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class ReplyFragmentExtractor:
    """ストリーミングされる JSON から "reply" の文字列値だけを逐次切り出す。

    JSON 全体が揃うのを待たずに返信テキストを画面へ出するための状態機械。
    JSON エスケープ (\" \\n \\uXXXX など) を復元しつつ、閉じ引用符で停止する。
    reply が現れない場合は何も出力しない（最終結果は Completed で保証される）。
    """

    _NEEDLE = re.compile(r'"reply"\s*:\s*"')
    _SEARCH_TAIL = 32

    def __init__(self) -> None:
        self._pending = ""
        self._active = False
        self._done = False
        self._after_backslash = False
        self._unicode: str | None = None

    def feed(self, chunk: str) -> str:
        """受信断片を渡き、reply テキストとして確定した部分文字列を返す。"""
        if self._done:
            return ""
        if not self._active:
            self._pending += chunk
            match = self._NEEDLE.search(self._pending)
            if match is None:
                if len(self._pending) > self._SEARCH_TAIL * 2:
                    self._pending = self._pending[-self._SEARCH_TAIL :]
                return ""
            self._pending = self._pending[match.end() :]
            self._active = True
            chunk, self._pending = self._pending, ""
        out: list[str] = []
        for char in chunk:
            if self._unicode is not None:
                self._unicode += char
                if len(self._unicode) == 4:
                    with contextlib.suppress(ValueError):
                        out.append(chr(int(self._unicode, 16)))
                    self._unicode = None
                continue
            if self._after_backslash:
                self._after_backslash = False
                if char == "u":
                    self._unicode = ""
                else:
                    out.append(_ESCAPES.get(char, char))
                continue
            if char == "\\":
                self._after_backslash = True
                continue
            if char == '"':
                self._done = True
                break
            out.append(char)
        return "".join(out)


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
        transport: httpx.BaseTransport | None = None,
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
        # ストリーミング用に素の OpenAI 互換エンドポイントを直接叩くための設定。
        # thinking (reasoning_content) を PydanticAI 経由では受け取れないため。
        self._base_url = (base_url or "").rstrip("/")
        self._model_name = model_name or "qwen2.5"
        self._api_key = api_key or "not-needed"
        self._transport = transport

    def complete(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
        tools: Sequence[Tool] = (),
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
            # tools を明示的に渡さないとき tools=None は弾かれるため、
            # 空のときは引数そのものを省略する。
            **({"tools": list(tools)} if tools else {}),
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

    def complete_stream(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> Iterator[StreamEvent]:
        """OpenAI 互換 API を stream:true で呼び、思考と返信の差分を逐次返す。

        JSON 全体の検証はストリーム終了後にまとめて行う。壊れていた場合は
        保険として非ストリーミングの complete() で作り直す。
        """
        if not self._base_url:
            raise LLMError("ストリーミングには base_url の設定が必要です")
        payload = {
            "model": model or self._model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "stream": True,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        content_parts: list[str] = []
        extractor = ReplyFragmentExtractor()
        try:
            with (
                httpx.Client(transport=self._transport) as client,
                client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self._timeout,
                ) as response,
            ):
                if response.status_code >= 400:
                    response.read()
                    raise LLMError(
                        f"構造化 LLM API がエラーを返しました: {response.status_code}",
                        status_code=response.status_code,
                    )
                for event in _iter_chat_events(response.iter_lines()):
                    thinking = event.get("reasoning") or event.get("reasoning_content")
                    if thinking:
                        yield ThoughtDelta(str(thinking))
                    piece = event.get("content")
                    if piece:
                        content_parts.append(str(piece))
                        fragment = extractor.feed(str(piece))
                        if fragment:
                            yield ReplyDelta(fragment)
        except LLMError:
            raise
        except httpx.HTTPError as exc:
            raise LLMError(f"構造化 LLM のストリームを取得できません: {exc}") from exc
        content = "".join(content_parts)
        try:
            result = output_model.model_validate_json(content)
        except ValueError:
            logger.warning("ストリーム出力の JSON 検証に失敗。非ストリーミングで作り直します")
            result = self.complete(
                output_model,
                system=system,
                prompt=prompt,
                temperature=temperature,
                model=model,
            )
        yield Completed(result)


def _iter_chat_events(lines: Iterator[str]) -> Iterator[dict[str, object]]:
    """OpenAI 互換 SSE 行から choices[0].delta の dict を順に返す。"""
    data_lines: list[str] = []
    for line in lines:
        if not line:
            data = "".join(data_lines)
            data_lines.clear()
            if not data or data == "[DONE]":
                continue
            try:
                parsed = json.loads(data)
            except ValueError:
                continue
            choices = parsed.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta:
                    yield delta
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())


class FakeStructuredLLM:
    """テスト向けの、応答を明示的に設定する構造化 LLM。"""

    def __init__(
        self,
        responses: list[BaseModel | dict[str, object]] | None = None,
        *,
        stream_chunk_size: int = 12,
    ) -> None:
        self._responses = list(responses or [])
        self._stream_chunk_size = max(1, stream_chunk_size)
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
        tools: Sequence[Tool] = (),
    ) -> OutputT:
        self.calls.append(
            {
                "output_model": output_model,
                "system": system,
                "prompt": prompt,
                "temperature": temperature,
                "tools": list(tools),
            }
        )
        if not self._responses:
            raise LLMError(f"{output_model.__name__} の FakeStructuredLLM 応答が設定されていません")
        response = self._responses.pop(0)
        if isinstance(response, output_model):
            return response
        return output_model.model_validate(response)

    def complete_stream(
        self,
        output_model: type[OutputT],
        *,
        system: str,
        prompt: str,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> Iterator[StreamEvent]:
        """complete と同じ応答を、reply を分割して ReplyDelta で返す。"""
        result = self.complete(
            output_model,
            system=system,
            prompt=prompt,
            temperature=temperature,
            model=model,
        )
        reply = str(getattr(result, "reply", ""))
        for start in range(0, len(reply), self._stream_chunk_size):
            yield ReplyDelta(reply[start : start + self._stream_chunk_size])
        yield Completed(result)
