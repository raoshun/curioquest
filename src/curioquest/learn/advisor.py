"""チャット形式のラーニングアドバイザー。

学習者したいこと・学びたいライブラリをヒアリングし、準備が整ったら
教材生成用のブリーフ（ライブラリ・ゴール・レベル）を返す。
LLM の構造化出力は PydanticAI に委ね、検証済みの応答を返す。
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from curioquest.llm.structured import Completed, StreamEvent, StructuredLLM
from curioquest.search.agent_tools import (
    SEARCH_SYSTEM_GUIDANCE,
    create_search_tools,
)
from curioquest.search.base import WebSearchProvider
from curioquest.utils.dates import ConversationLevel, conversation_level_reference

MAX_HISTORY_MESSAGES = 20


class AdvisorBrief(BaseModel):
    library: str = ""
    goal: str = ""
    level: str = ""

    @field_validator("library", "goal", "level")
    @classmethod
    def strip_brief_values(cls, value: str) -> str:
        return value.strip()


class AdvisorReply(BaseModel):
    reply: str = Field(min_length=1)
    ready: bool = False
    brief: AdvisorBrief = Field(default_factory=AdvisorBrief)

    @field_validator("reply")
    @classmethod
    def nonempty_reply(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("reply は空にできません")
        return value

    @model_validator(mode="after")
    def ready_requires_complete_brief(self) -> AdvisorReply:
        if self.ready and not all((self.brief.library, self.brief.goal, self.brief.level)):
            raise ValueError("ready=true のときは brief の全項目が必要です")
        return self


def advisor_system_prompt(
    with_search: bool = False, conversation_level: ConversationLevel | None = None
) -> str:
    guidance = f"\n{SEARCH_SYSTEM_GUIDANCE}\n" if with_search else ""
    # 会話レベルの参考指示 (10-adult-expansion 22-4)。unknown・未指定では行を足さない
    level_ref = conversation_level_reference(conversation_level) if conversation_level else None
    level_block = f"\n{level_ref}\n" if level_ref else ""
    return (
        "あなたは Python ライブラリの学習コースを作るカウンセラーです。"
        "日本語でやさしく、くだけた口調で話します。\n\n"
        "役割: ユーザーが「やってみたいこと」や「学びたいライブラリ」を引き出して、"
        "専用の実習コースを計画するための情報を集めます。\n\n"
        "ヒアリングで明らかにすること（まとめて聞かず、1 回につき 1 質問まで）:\n"
        "1. 学びたいライブラリ、またはやってみたいこと（ライブラリが未定なら提案して決めてよい）\n"
        "2. そのライブラリで実現したいゴール（例:ノートブックで図を描きたい など）\n"
        "3. Python とその分野の経験レベル（はじめて / 少しやる / 中級以上）\n\n"
        "十分に聞けたら ready を true にし、これ以上質問せず「この内容でシラバスを作りませんか」"
        "と提案する reply を返す。その後さらに会話でシラバスを練り直してコースを作る流れになる。\n"
        "Python 以外の言語や、ライブラリ学習と程遠い要望には、無理にコース化せず正直に答える"
        "（その場合 ready は false のまま、reply で状況を説明する）。\n"
        f"{guidance}{level_block}"
        "\n"
        "出力は必ず次の形の JSON のみ。説明文を JSON の内外に書かない:\n"
        '{"reply": "ユーザーに表示する返信（日本語・1〜4文）",'
        ' "ready": false,'
        ' "brief": {"library": "", "goal": "", "level": ""}}\n'
        "brief は分かる項目だけ埋める。未確定は空文字。ready=true のときは 3 項目とも必須。\n"
        "brief.library には実際に pip でインストールできるパッケージ名を使う"
        "（例: scikit-learn、pygame。「(Python)」のような修飾語は付けない）。"
    )


@dataclass(frozen=True)
class AdvisorTurn:
    """アドバイザー 1 ターン分の応答。"""

    reply: str
    ready: bool = False
    brief: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"reply": self.reply, "ready": self.ready, "brief": self.brief}


class LearningAdvisor:
    """ヒアリング対話を 1 ターン進める。状態は持たず、毎回履歴を渡してもらう。"""

    def __init__(
        self,
        llm: StructuredLLM,
        search: WebSearchProvider | None = None,
    ) -> None:
        self._llm = llm
        self._search = search

    def converse(
        self,
        history: Sequence[Mapping[str, str]],
        conversation_level: ConversationLevel | None = None,
    ) -> AdvisorTurn:
        tools = self._tools()
        output = self._llm.complete(
            AdvisorReply,
            system=advisor_system_prompt(
                with_search=bool(tools), conversation_level=conversation_level
            ),
            prompt=self._transcript(history),
            temperature=0.4,
            tools=tools,
        )
        return self._to_turn(output)

    def converse_stream(
        self,
        history: Sequence[Mapping[str, str]],
        conversation_level: ConversationLevel | None = None,
    ) -> Iterator[StreamEvent]:
        """思考・返信の差分を yield し、最後に Completed(AdvisorTurn) を返す。

        ストリーミング経路の LLM プロトコルは関数ツール未対応のため、検索は
        非ストリーミングの converse() だけで有効になる。
        """
        raw = self._llm.complete_stream(  # type: ignore[attr-defined]
            AdvisorReply,
            system=advisor_system_prompt(conversation_level=conversation_level),
            prompt=self._transcript(history),
            temperature=0.4,
        )
        for event in raw:
            if isinstance(event, Completed):
                yield Completed(self._to_turn(event.result))
            else:
                yield event

    def _tools(self) -> tuple:
        """検索プロバイダを渡されたときだけ web_search ツールを有効にする。"""
        return () if self._search is None else tuple(create_search_tools(self._search))

    @staticmethod
    def _transcript(history: Sequence[Mapping[str, str]]) -> str:
        transcript: list[str] = []
        for item in list(history)[-MAX_HISTORY_MESSAGES:]:
            speaker = "アドバイザー" if item.get("role") == "assistant" else "学習者"
            transcript.append(f"{speaker}: {item.get('content', '')}")
        return "\n".join(transcript) or "学習者との会話はまだありません。"

    @staticmethod
    def _to_turn(output: AdvisorReply) -> AdvisorTurn:
        brief = {key: value for key, value in output.brief.model_dump().items() if value.strip()}
        return AdvisorTurn(reply=output.reply.strip(), ready=output.ready, brief=brief)
