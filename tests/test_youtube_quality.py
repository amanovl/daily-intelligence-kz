from app.pipeline.youtube_link import CIRYLLIC_MIN_RATIO, transcript_usable


def _segs(text: str, chunk: int = 60):
    return [(i * 1000, text[i:i + chunk]) for i in range(0, len(text), chunk)]


GOOD = ("Национальный банк Казахстана принял решение сохранить базовую ставку на уровне шестнадцати "
        "процентов годовых. Это решение объясняется замедлением инфляции и стабильной ситуацией на "
        "валютном рынке. Председатель отметил, что тенге укрепился относительно доллара за последний "
        "месяц, а золотовалютные резервы выросли. Экономисты ожидают сохранения ставки до конца года. "
        "Правительство также обсудило бюджет на следующий год и новые инвестиционные проекты в "
        "энергетике и логистике. Отдельно были озвучены планы по цифровой инфраструктуре. "
        "В ходе обсуждения поднимались вопросы поддержки малого и среднего бизнеса, субсидирования "
        "сельского хозяйства и развития транспортных коридоров через Каспий. Министр экономики "
        "подчеркнул, что рост валового внутреннего продукта сохраняется, а инфляция замедляется "
        "благодаря жёсткой денежно-кредитной политике. Аналитики отмечают, что дальнейшие решения "
        "будут зависеть от внешней конъюнктуры и цен на нефть. Отдельный блок был посвящён "
        "цифровизации государственных услуг и внедрению искусственного интеллекта в работу ведомств.")


def test_good_transcript_passes():
    ok, reason = transcript_usable(_segs(GOOD))
    assert ok, reason


def test_empty_transcript_rejected():
    ok, reason = transcript_usable([])
    assert not ok
    assert "нет субтитров" in reason


def test_short_garbage_rejected():
    ok, reason = transcript_usable(_segs("проблем телефон автобус позгал Алма техника"))
    assert not ok


def test_english_transcript_rejected():
    english = (
        "The National Bank of Kazakhstan decided to keep the base rate at sixteen percent. "
        "The decision reflects slower inflation and a stable currency market. The chairman said "
        "the tenge strengthened against the dollar over the past month while reserves increased. "
        "Economists expect the rate to stay unchanged until the end of the year. The government "
        "also discussed next year's budget and new investment projects in energy and logistics. "
        "Separately, officials announced plans for digital infrastructure and public services."
    )
    ok, reason = transcript_usable(_segs(english))
    assert not ok
    assert "не русский" in reason


def test_no_letters_rejected():
    ok, reason = transcript_usable([(0, "123 456 789 ---")])
    assert not ok


def test_music_heavy_rejected():
    text = "[музыка] " * 200
    ok, reason = transcript_usable(_segs(text))
    assert not ok


KAZAKH = ("Президент үкіметке су үнемдеу жұмыстарын жеделдетуді тапсырды. Осы мақсатқа екі жүз "
          "миллиард теңгеден астам қаражат бөлінді. Ауыл шаруашылығы өндірушілері субсидия алады "
          "және өңірлерде жаңа жобалар іске қосылады. Үкімет осы бағыттағы жұмыстарды тоқсан "
          "сайын қарап отырады деп мәлімдеді. Сарапшылар бұл шешімді оң бағалап, су тапшылығы "
          "мәселесін шешуге ықпал етеді деп есептейді. Өңір әкімдеріне нақты тапсырмалар берілді.")


def test_kazakh_transcript_rejected():
    ok, reason = transcript_usable(_segs(KAZAKH))
    assert not ok
    assert "казахский" in reason


def test_detect_language():
    from app.pipeline.youtube_link import detect_language

    assert detect_language(_segs(GOOD)) == "ru"
    assert detect_language(_segs(KAZAKH)) == "kk"
    assert detect_language(_segs("The National Bank decided to keep the rate unchanged today")) == "en"


def test_russian_with_kazakh_terms_passes():
    text = GOOD + " Обсуждали су үнемдеу и аграрную политику в регионах."
    ok, reason = transcript_usable(_segs(text))
    assert ok, reason
