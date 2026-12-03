"""話題検出（engine/topics.py）のテスト。"""

from __future__ import annotations

import pytest

from curioquest.engine.topics import (
    TOPIC_KEYWORDS,
    TopicDetection,
    TopicId,
    TopicMatch,
    detect_topics,
)


def test_detect_topic_from_particle_filled_speech() -> None:
    result = detect_topics("ぞうさんは なにを たべるの？")
    assert result.primary is not None
    assert result.primary.topic is TopicId.ANIMALS
    assert "ぞう" in result.primary.matched


def test_detect_katakana_term() -> None:
    result = detect_topics("ティラノサウルスは なんで きえたの")
    assert result.primary is not None
    assert result.primary.topic is TopicId.DINOSAURS


def test_unrelated_speech_has_no_primary_topic() -> None:
    result = detect_topics("ただ おしゃべり したい な")
    assert result.primary is None
    assert result.topics == []


def test_empty_speech_has_no_topic() -> None:
    assert detect_topics("").primary is None
    assert detect_topics(" 。。。！？").primary is None


def test_multiple_topics_sorted_by_score() -> None:
    result = detect_topics("うちゅうの ロケットと でんしゃ どっちが はやい")
    assert {m.topic for m in result.topics} >= {TopicId.SPACE, TopicId.VEHICLES}
    scores = [m.score for m in result.topics]
    assert scores == sorted(scores, reverse=True)


def test_more_hits_score_higher() -> None:
    one = detect_topics("いぬ")
    two = detect_topics("いぬと ねこ")
    assert one.primary is not None and two.primary is not None
    assert one.primary.score < two.primary.score
    assert two.primary.score == 0.9


def test_primary_none_below_threshold() -> None:
    result = detect_topics("いぬ", min_score=0.95)
    assert result.topics  # ヒット自体はある
    assert result.primary is None


def test_custom_keywords_can_be_injected() -> None:
    keywords = {TopicId.SPACE: ("やま",)}
    result = detect_topics("やま のぼりたい", keywords=keywords)
    assert result.primary is not None
    assert result.primary.topic is TopicId.SPACE


def test_score_out_of_range_rejected() -> None:
    with pytest.raises(ValueError):
        TopicMatch(topic=TopicId.SPACE, score=1.5)


def test_detection_model_is_frozen() -> None:
    result = detect_topics("ほし")
    with pytest.raises((TypeError, ValueError)):
        result.topics = []  # type: ignore[misc]


def test_every_dictionary_word_self_matches() -> None:
    # 辞書語そのものは必ず検出できる（正規化の表記揺れ対策の担保）
    for topic, words in TOPIC_KEYWORDS.items():
        for word in words:
            detected = detect_topics(word)
            assert any(m.topic is topic for m in detected.topics), f"{topic}: {word}"


def test_default_min_topic_score() -> None:
    assert TopicDetection().min_topic_score == 0.5
