"""OpenAI 互換 LLM プロバイダと FakeLLM のテスト。"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel
from pydantic_ai.models import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from curioquest.config import Settings
from curioquest.domain.models import MissionCategory, ThinkingSignal
from curioquest.llm import (
    ChatMessage,
    FakeLLM,
    GeneratedMission,
    LLMError,
    LLMProvider,
    ThinkingEvaluation,
)
from curioquest.llm.factory import provider_from_settings, structured_from_settings
from curioquest.llm.openai_compat import OpenAICompatLLM
from curioquest.llm.prompts import evaluation_system_prompt, mission_system_prompt
from curioquest.llm.structured import FakeStructuredLLM, PydAIStructuredLLM


def make_llm(handler) -> OpenAICompatLLM:
    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    return OpenAICompatLLM(base_url="http://fake-llm/v1", model="test-model", client=client)


def completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


class TestGenerateResponse:
    def test_returns_assistant_content(self) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            assert request.url.path == "/v1/chat/completions"
            return completion("どうしてだと思う？")

        llm = make_llm(handler)
        reply = llm.generate_response([ChatMessage.system("s"), ChatMessage.user("そらってなぜ？")])
        assert reply == "どうしてだと思う？"
        assert seen["model"] == "test-model"
        assert seen["messages"][0] == {"role": "system", "content": "s"}
        assert "temperature" in seen

    def test_http_error_becomes_llm_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        llm = make_llm(handler)
        with pytest.raises(LLMError) as excinfo:
            llm.generate_response([ChatMessage.user("x")])
        assert excinfo.value.status_code == 500

    def test_connection_error_becomes_llm_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        llm = make_llm(handler)
        with pytest.raises(LLMError):
            llm.generate_response([ChatMessage.user("x")])


def sse_chunks(pieces: list[str]) -> httpx.Response:
    lines = [
        f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}" for piece in pieces
    ]
    lines.append("data: [DONE]")
    return httpx.Response(200, text="\n\n".join(lines) + "\n\n")


class TestGenerateResponseStream:
    def test_yields_text_deltas(self) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return sse_chunks(["どうして", "だと", "思う？"])

        llm = make_llm(handler)
        pieces = list(llm.generate_response_stream([ChatMessage.user("そらってなぜ？")]))
        assert "".join(pieces) == "どうしてだと思う？"
        assert seen["stream"] is True
        assert seen["model"] == "test-model"

    def test_skips_heartbeat_and_missing_delta(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = "\n\n".join(
                [
                    ": keep-alive",
                    "data: " + json.dumps({"choices": []}),
                    "data: " + json.dumps({"choices": [{"delta": {}}]}),
                    "data: " + json.dumps({"choices": [{"delta": {"content": "はい"}}]}),
                    "data: [DONE]",
                ]
            )
            return httpx.Response(200, text=body + "\n\n")

        llm = make_llm(handler)
        assert list(llm.generate_response_stream([ChatMessage.user("x")])) == ["はい"]

    def test_http_error_becomes_llm_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="unavailable")

        llm = make_llm(handler)
        with pytest.raises(LLMError) as excinfo:
            list(llm.generate_response_stream([ChatMessage.user("x")]))
        assert excinfo.value.status_code == 503

    def test_connection_error_becomes_llm_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        llm = make_llm(handler)
        with pytest.raises(LLMError):
            list(llm.generate_response_stream([ChatMessage.user("x")]))


class TestEvaluateThinking:
    def test_parses_signals_and_flags(self) -> None:
        captured: list[str] = []
        payload = {
            "signals": ["explained_reason", "未知のコード", "hypothesis", "explained_reason"],
            "shared_idea": True,
            "summary": "光の反射を自分で説明できた",
        }

        def respond(messages, _info):
            captured.extend(str(message) for message in messages)
            return ModelResponse(parts=[TextPart(content=json.dumps(payload, ensure_ascii=False))])

        llm = make_llm(lambda request: completion("unused"))
        llm._structured = PydAIStructuredLLM(model=FunctionModel(respond))
        evaluation = llm.evaluate_thinking(
            [
                ChatMessage.assistant("なぜだと思う？"),
                ChatMessage.user("ひかりが まぶしいから だと おもう"),
            ]
        )
        assert evaluation.signals == [ThinkingSignal.EXPLAINED_REASON, ThinkingSignal.HYPOTHESIS]
        assert evaluation.shared_idea is True
        assert evaluation.summary is not None
        assert "観察者" in "\n".join(captured)

    def test_invalid_json_raises(self) -> None:
        llm = make_llm(lambda request: completion("unused"))
        llm._structured = PydAIStructuredLLM(
            model=FunctionModel(
                lambda _messages, _info: ModelResponse(parts=[TextPart(content="違う")])
            )
        )
        with pytest.raises(LLMError):
            llm.evaluate_thinking([ChatMessage.user("えへへ")])

    def test_empty_signals_is_valid(self) -> None:
        llm = make_llm(lambda request: completion("unused"))
        llm._structured = PydAIStructuredLLM(
            model=FunctionModel(
                lambda _messages, _info: ModelResponse(
                    parts=[TextPart(content='{"signals": [], "shared_idea": false}')]
                )
            )
        )
        evaluation = llm.evaluate_thinking([ChatMessage.user("しらない")])
        assert evaluation.signals == []
        assert evaluation.shared_idea is False
        assert evaluation.summary is None


class TestGenerateMission:
    def test_parses_mission(self) -> None:
        captured: list[str] = []
        payload = {
            "title": "かべの ひび の ひみつ",
            "category": "reasoning",
            "initial_question": "かべの ひび、なにも つかわずに ふさぐには？",
            "target_skills": ["observation", "hypothesis"],
            "estimated_minutes": 4,
        }

        def respond(messages, _info):
            captured.extend(str(message) for message in messages)
            return ModelResponse(parts=[TextPart(content=json.dumps(payload, ensure_ascii=False))])

        llm = make_llm(lambda request: completion("unused"))
        llm._structured = PydAIStructuredLLM(model=FunctionModel(respond))
        mission = llm.generate_mission({"nickname": "あおい"}, ["そらは どうして あおい？"])
        assert mission.category is MissionCategory.REASONING
        assert mission.target_skills == ["observation", "hypothesis"]
        assert mission.estimated_minutes == 4
        assert "ゲームデザイナー" in "\n".join(captured)

    def test_unknown_category_falls_back(self) -> None:
        payload = {"title": "t", "category": "horror", "initial_question": "q"}
        llm = make_llm(lambda request: completion("unused"))
        llm._structured = PydAIStructuredLLM(
            model=FunctionModel(
                lambda _messages, _info: ModelResponse(
                    parts=[TextPart(content=json.dumps(payload, ensure_ascii=False))]
                )
            )
        )
        mission = llm.generate_mission({})
        assert mission.category is MissionCategory.CURIOSITY
        assert mission.estimated_minutes == 3

    def test_missing_required_field_raises(self) -> None:
        llm = make_llm(lambda request: completion("unused"))
        llm._structured = PydAIStructuredLLM(
            model=FunctionModel(
                lambda _messages, _info: ModelResponse(
                    parts=[TextPart(content='{"title": "だけ"}')]
                )
            )
        )
        with pytest.raises(LLMError):
            llm.generate_mission({})


class TestPrompts:
    def test_prompts_render_placeholders(self) -> None:
        eval_prompt = evaluation_system_prompt()
        assert "{signal_list}" not in eval_prompt
        assert "explained_reason" in eval_prompt
        assert "shared_idea" in eval_prompt
        mission_prompt = mission_system_prompt()
        assert "{{" not in mission_prompt
        assert "imagination" in mission_prompt

    def test_ミッション生成が特定の年齢層を対象にしない(self) -> None:
        """お題のプロンプトを観客の年齢で固定しない (01-overview.md §2)。"""
        assert "小学生" not in mission_system_prompt()


class TestFakeLLM:
    def test_consumes_scripted_responses(self) -> None:
        llm = FakeLLM(responses=["1つ目", "2つ目"], default_response="残り")
        msgs = [ChatMessage.user("x")]
        assert llm.generate_response(msgs) == "1つ目"
        assert llm.generate_response(msgs) == "2つ目"
        assert llm.generate_response(msgs) == "残り"
        assert len(llm.calls) == 3

    def test_stream_chunks_match_response(self) -> None:
        llm = FakeLLM(responses=["そらって、ひかりの まほうなんだ。"], stream_chunk_size=4)
        pieces = list(llm.generate_response_stream([ChatMessage.user("x")]))
        assert "".join(pieces) == "そらって、ひかりの まほうなんだ。"
        assert all(len(p) <= 4 for p in pieces)
        assert llm.calls[0]["kind"] == "generate_response_stream"

    def test_protocol_conformance(self) -> None:
        assert isinstance(FakeLLM(), LLMProvider)

    def test_evaluation_and_mission(self) -> None:
        mission = GeneratedMission(
            title="t", category=MissionCategory.IMAGINATION, initial_question="q"
        )
        evaluation = ThinkingEvaluation(shared_idea=True)
        llm = FakeLLM(evaluation=evaluation, mission=mission)
        assert llm.evaluate_thinking([]) is evaluation
        assert llm.generate_mission({"nickname": "はると"}) is mission


class TestFactory:
    def test_fake_scheme_returns_fake(self) -> None:
        provider = provider_from_settings(Settings(llm_base_url="fake://localhost"))
        assert isinstance(provider, FakeLLM)
        assert isinstance(
            structured_from_settings(Settings(llm_base_url="fake://localhost")), FakeStructuredLLM
        )

    def test_default_returns_compat(self) -> None:
        provider = provider_from_settings(
            Settings(llm_base_url="http://ollama:11434/v1", llm_model="qwen2.5")
        )
        assert isinstance(provider, OpenAICompatLLM)


class TestPydAIStructuredLLM:
    def test_returns_validated_pydantic_output(self) -> None:
        class Answer(BaseModel):
            answer: str

        structured = PydAIStructuredLLM(
            model=FunctionModel(
                lambda _messages, _info: ModelResponse(parts=[TextPart(content='{"answer":"42"}')])
            )
        )
        assert structured.complete(Answer, system="s", prompt="p").answer == "42"

    def test_fake_validates_fixture_using_output_model(self) -> None:
        class Answer(BaseModel):
            answer: str

        structured = FakeStructuredLLM([{"answer": "42"}])
        assert structured.complete(Answer, system="s", prompt="p").answer == "42"
