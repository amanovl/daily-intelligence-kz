from app.pipeline.youtube_link import profile_keywords, topic_relevance


_PROFILE = {
    "topic_priorities": [
        {"id": "kazakhstan_world_economy",
         "topics": ["экономика Казахстана", "инфляция", "тенге", "Национальный банк", "бюджет"]},
        {"id": "ai_models_and_industry", "topics": ["OpenAI", "DeepSeek"]},
    ]
}


def _segs(text):
    return [(0, text)]


def test_profile_keywords_collected():
    kws = profile_keywords(_PROFILE)
    assert "тенге" in kws
    assert "openai" in kws


def test_short_topics_skipped():
    kws = profile_keywords({"topic_priorities": [{"topics": ["AI", "ок"]}]})
    assert kws == []


def test_relevant_text_scores_high():
    text = "Национальный банк решил сохранить ставку, инфляция замедляется, тенге укрепляется, бюджет растёт"
    assert topic_relevance(_segs(text), profile_keywords(_PROFILE)) >= 0.5


def test_irrelevant_text_scores_zero():
    text = "Боксёр ударил комментатора после боя в Шымкенте, суд вынес приговор"
    assert topic_relevance(_segs(text), profile_keywords(_PROFILE)) == 0.0


def test_no_keywords_means_neutral():
    assert topic_relevance(_segs("что угодно"), []) == 1.0


def test_empty_text_scores_zero():
    assert topic_relevance([], profile_keywords(_PROFILE)) == 0.0
