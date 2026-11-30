"""OpenAI 互換 API アダプター（Ollama など、03-architecture 10-2）。

httpx を直接使用し、依存を最小にする。評価・生成の両経路を同一クライアントで持つが、
モデルやパラメータは経路ごとに切り替えられる。
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import httpx
from pydantic import BaseModel, Field

from curioquest.domain.models import ThinkingSignal
from curioquest.llm.base import (
    ChatMessage,
    GeneratedMission,
    LLMError,
    ThinkingEvaluation,
)
from curioquest.llm.prompts import (
    conversation_to_text,
    evaluation_system_prompt,
    mission_system_prompt,
    mission_user_prompt,
    parse_mission_category,
)
from curioquest.llm.structured import PydAIStructuredLLM, StructuredLLM

DEFAULT_TIMEOUT_SECONDS = 120.0


class _EvaluationOutput(BaseModel):
    signals: list[str] = Field(default_factory=list)
    shared_idea: bool = False
    summary: str | None = None


class _MissionOutput(BaseModel):
    title: str
    category: str = "curiosity"
    initial_question: str
    character_id: str | None = None
    target_skills: list[str] = Field(default_factory=list)
    estimated_minutes: int = 3


def parse_signals(payload: Mapping[str, Any]) -> list[ThinkingSignal]:
    """評価 JSON の signals 配列を検証付きで列挙型へ変換する。未知の値は捨てる。"""
    raw = payload.get("signals")
    if not isinstance(raw, list):
        return []
    signals: list[ThinkingSignal] = []
    for item in raw:
        try:
            signal = ThinkingSignal(str(item))
        except ValueError:
            continue
        if signal not in signals:
            signals.append(signal)
    return signals


class OpenAICompatClient:
    """OpenAI 互換 /chat/completions を呼ぶ最低限のクライアント。"""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        if client is not None:
            if api_key:
                msg = "client を渡す場合は client 側で認証ヘッダーを設定してください"
                raise ValueError(msg)
            self._client = client
        else:
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            self._client = httpx.Client(timeout=timeout, headers=headers)

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """1 回のチャット補完を実行し、アシスタント発話を返す。"""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [m.as_dict() for m in messages],
            "stream": False,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        try:
            response = self._client.post(self._endpoint, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"LLM API がエラーを返しました: {exc.response.status_code}",
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM API に接続できません: {exc}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"想定外の応答形式です: {data!r}") from exc
        return str(content or "")

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """SSE ストリーミング補完を実行し、テキスト差分を順に返す。"""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [m.as_dict() for m in messages],
            "stream": True,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        try:
            with self._client.stream("POST", self._endpoint, json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    raise LLMError(
                        f"LLM API がエラーを返しました: {response.status_code}",
                        status_code=response.status_code,
                    )
                yield from _iter_sse_text(response.iter_lines())
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM API に接続できません: {exc}") from exc


def _iter_sse_text(lines: Iterator[str]) -> Iterator[str]:
    """OpenAI 互換 SSE 行から choices[0].delta.content だけを抽出する。"""
    for line in lines:
        if not line or not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        piece = delta.get("content")
        if piece:
            yield str(piece)


class OpenAICompatLLM:
    """LLMProvider インターフェースを満たす OpenAI 互換プロバイダ。"""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        evaluation_model: str | None = None,
        response_temperature: float = 0.7,
        structured: StructuredLLM | None = None,
    ) -> None:
        self._chat_client = OpenAICompatClient(
            base_url=base_url, model=model, api_key=api_key, timeout=timeout, client=client
        )
        self._evaluation_model = evaluation_model
        self._response_temperature = response_temperature
        self._structured = structured or PydAIStructuredLLM(
            base_url=base_url,
            model_name=model,
            api_key=api_key,
            timeout=timeout,
        )

    def generate_response(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> str:
        temp = temperature if temperature is not None else self._response_temperature
        return self._chat_client.chat(messages, temperature=temp)

    def generate_response_stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> Iterator[str]:
        temp = temperature if temperature is not None else self._response_temperature
        return self._chat_client.stream_chat(messages, temperature=temp)

    def evaluate_thinking(self, conversation: Sequence[ChatMessage]) -> ThinkingEvaluation:
        payload = self._structured.complete(
            _EvaluationOutput,
            system=evaluation_system_prompt(),
            prompt=conversation_to_text([c.as_dict() for c in conversation]),
            temperature=0.0,
            model=self._evaluation_model,
        )
        return ThinkingEvaluation(
            signals=parse_signals(payload.model_dump()),
            shared_idea=payload.shared_idea,
            summary=payload.summary,
        )

    def generate_mission(
        self,
        profile: Mapping[str, Any],
        history: Sequence[str] = (),
    ) -> GeneratedMission:
        payload = self._structured.complete(
            _MissionOutput,
            system=mission_system_prompt(),
            prompt=mission_user_prompt(profile, history),
            temperature=0.9,
        )
        return GeneratedMission(
            title=payload.title,
            category=parse_mission_category(payload.category),
            initial_question=payload.initial_question,
            character_id=payload.character_id,
            target_skills=payload.target_skills,
            estimated_minutes=payload.estimated_minutes,
        )
