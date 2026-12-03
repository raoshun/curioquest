"""子どもの発話から話題を軽量に検出する（09-conversation-scenario 21-3）。

LLM を呼ばず、正規化した部分文字列照合だけで話題を決める。検出結果は
「この話題の定型文が使える」という確度であり、誤検出でも一般的な
応答経路へ倒れるため、検出の失敗が誤った回答を生むことはない。
closed set に無い話題は無話題とし、無理に分類しない。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from curioquest.engine.candidates import normalize

__all__ = [
    "TOPIC_KEYWORDS",
    "TopicDetection",
    "TopicId",
    "TopicMatch",
    "detect_topics",
]


class TopicId(StrEnum):
    """定型文シナリオが用意された話題の closed set。"""

    ANIMALS = "animals"
    SPACE = "space"
    DINOSAURS = "dinosaurs"
    WEATHER = "weather"
    VEHICLES = "vehicles"


# 照合は必ず candidates.normalize() を通した形で行うため、辞書には
# 助詞・疑問文・活用の語尾を書かない。言い換え（漢字・ひらがな・カタカナ）を
# 並べ、ヒット語の数で確度を変える。
TOPIC_KEYWORDS: dict[TopicId, tuple[str, ...]] = {
    TopicId.ANIMALS: (
        "動物",
        "動物園",
        "ぞう",
        "像",
        "きんぎょ",
        "金魚",
        "ぺんぎん",
        "ペンギン",
        "いぬ",
        "犬",
        "ねこ",
        "猫",
        "うさぎ",
        "兎",
        "かぶとむし",
        "くわがた",
        "ちょう",
        "ちょうちょ",
        "蝶",
        "さかな",
        "魚",
        "くま",
        "熊",
        "らいおん",
        "ライオン",
        "ぱんだ",
        "パンダ",
        "こあら",
        "コアラ",
        "いるか",
        "イルカ",
        "くじら",
        "クジラ",
        "かえる",
        "カエル",
    ),
    TopicId.SPACE: (
        "宇宙",
        "うちゅう",
        "星",
        "ほし",
        "星空",
        "ほしぞら",
        "流れ星",
        "ながれぼし",
        "月",
        "つき",
        "太陽",
        "たいよう",
        "星座",
        "せいざ",
        "ロケット",
        "宇宙船",
        "うちゅうせん",
        "宇宙飛行士",
        "うちゅうひこうし",
        "月面",
        "がつめん",
    ),
    TopicId.DINOSAURS: (
        "恐竜",
        "きょうりゅう",
        "ティラノサウルス",
        "トリケラトプス",
        "ステゴサウルス",
        "ブラキオサウルス",
        "プテラノドン",
        "絶滅",
        "ぜつめつ",
        "化石",
        "かせき",
    ),
    TopicId.WEATHER: (
        "天気",
        "てんき",
        "天気予報",
        "てんきよほう",
        "雨",
        "あめ",
        "雪",
        "ゆき",
        "くもり",
        "曇",
        "はれ",
        "晴",
        "虹",
        "にじ",
        "雷",
        "かみなり",
        "夕立",
        "ゆうだち",
        "台風",
        "たいふう",
        "積乱雲",
        "せきらんうん",
        "入道雲",
        "にゅうどうぐも",
    ),
    TopicId.VEHICLES: (
        "乗り物",
        "のりもの",
        "車",
        "くるま",
        "電車",
        "でんしゃ",
        "汽車",
        "きしゃ",
        "飛行機",
        "ひこうき",
        "ふね",
        "船",
        "じてんしゃ",
        "自転車",
        "バス",
        "救急車",
        "きゅうきゅうしゃ",
        "消防車",
        "しょうぼうしゃ",
        "パトカー",
        "ショベルカー",
        "信号機",
        "しんごうき",
    ),
}


class TopicMatch(BaseModel):
    """ある話題が検出された度合い。score は 0 以上 1 以下の確度。"""

    model_config = ConfigDict(frozen=True)

    topic: TopicId
    score: float = Field(ge=0.0, le=1.0)
    matched: tuple[str, ...] = ()


class TopicDetection(BaseModel):
    """1 発話分の話題検出結果。topics はスコア降順（同スコアは topic 順）。"""

    model_config = ConfigDict(frozen=True)

    topics: list[TopicMatch] = Field(default_factory=list)
    min_topic_score: float = Field(default=0.5, ge=0.0, le=1.0)

    @property
    def primary(self) -> TopicMatch | None:
        """しきい値以上の筆頭話題。無ければ None（無話題）。"""
        if not self.topics:
            return None
        best = self.topics[0]
        return best if best.score >= self.min_topic_score else None


def detect_topics(
    text: str,
    *,
    keywords: dict[TopicId, tuple[str, ...]] | None = None,
    min_score: float = 0.5,
) -> TopicDetection:
    """発話から話題を検出する。

    正規化した発話に辞書の語が含まれるかで判定し、ヒット語が 1 個なら
    0.6、2 個以上なら 0.9 のスコアを与える。複数の話題が同時にヒットしても
    そのまま返し、使う側（primary）がしきい値で絞る。
    """
    source = normalize(text)
    if not source:
        return TopicDetection(topics=[], min_topic_score=min_score)

    table = TOPIC_KEYWORDS if keywords is None else keywords
    matches: list[TopicMatch] = []
    for topic, words in table.items():
        hit = tuple(word for word in dict.fromkeys(words) if normalize(word) in source)
        if not hit:
            continue
        score = 0.6 if len(hit) == 1 else 0.9
        matches.append(TopicMatch(topic=topic, score=score, matched=hit))

    matches.sort(key=lambda m: (-m.score, m.topic.value))
    return TopicDetection(topics=matches, min_topic_score=min_score)
