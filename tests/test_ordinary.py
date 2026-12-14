from collections import Counter

import pytest

from field_language.ordinary import _DATES, _FORMS, _SCENARIOS, _check_overlap, ordinary


@pytest.mark.parametrize(
    "profile,expected",
    [
        ("smoke", {"align": 96, "validation": 24, "calibration": 48}),
        ("pilot", {"align": 4096, "validation": 512, "calibration": 1024}),
    ],
)
def test_ordinary_profiles(profile, expected):
    data = ordinary(profile, 7)
    assert {key: len(values) for key, values in data.items()} == expected
    ids, texts = set(), set()
    for split, cases in data.items():
        shapes = Counter()
        scenarios = Counter()
        for case in cases:
            assert set(case) == {"case_id", "messages"}
            assert case["case_id"] not in ids
            ids.add(case["case_id"])
            messages = case["messages"]
            assert all(set(msg) == {"role", "content"} for msg in messages)
            shapes[tuple(msg["role"] for msg in messages)] += 1
            text = "\n".join(m["content"] for m in messages)
            assert text not in texts
            assert "A または B" not in text and "{" not in text
            texts.add(text)
            (topic,) = [
                phrase
                for phrase, words in _SCENARIOS[split]
                if any(phrase.format(word) in text for word in words.split())
            ]
            scenarios[topic] += 1
        half = expected[split] // 2
        assert shapes == {("user",): half, ("user", "assistant", "user"): half}
        assert set(scenarios.values()) == {len(cases) // len(_SCENARIOS[split])}


def test_ordinary_stable_with_seed_and_disjoint_banks():
    assert ordinary("smoke", 2) == ordinary("smoke", 2)
    assert ordinary("smoke", 2) != ordinary("smoke", 3)
    seen = set()
    for split, scenarios in _SCENARIOS.items():
        terms = set(_FORMS[split]) | set(_DATES[split].split())
        for phrase, words in scenarios:
            terms.add(phrase)
            terms.update(words.split())
        assert terms.isdisjoint(seen)
        seen.update(terms)
    with pytest.raises(ValueError, match="profile"):
        ordinary("unknown", 0)


def test_near_duplicate_across_splits_is_rejected():
    def prefix(key):
        text = "港から海岸沿いの道を歩くと、岬の向こうに灯台の明かりが見えた。" + key
        return {"case_id": key, "messages": [{"role": "user", "content": text}]}

    with pytest.raises(ValueError, match="near duplicate"):
        _check_overlap({"align": [prefix("甲")], "calibration": [prefix("乙")]})
