from collections import Counter

import pytest

from field_language.field import Field
from field_language.retention import draw, gate, upper_bound


def test_draw_is_replayable_isolated_and_with_replacement():
    cases, labels = draw()
    assert (cases, labels) == draw()
    assert len(cases) == len(labels) == len({c["case_id"] for c in cases}) == 1024
    assert {label["task"] for label in labels} == {
        "copy",
        "entity_number",
        "arithmetic",
        "ordinary",
    }
    prompts = Counter()
    for case, label in zip(cases, labels, strict=True):
        state = Field.from_case(case)
        assert state.episode_id == label["case_id"]
        assert len(state.events) == 1 and state.events[0].origin == "user"
        prompt = state.events[0].raw_text
        prompts[prompt] += 1
        if label["task"] == "copy":
            assert label["target"] == prompt.splitlines()[-1]
        elif label["task"] == "arithmetic":
            a, _, b, *_ = prompt.split()
            assert int(a) + int(b) == int(label["target"])
        elif label["task"] == "ordinary":
            assert label["target"] in ("A", "B")
        else:
            name, number = label["target"].split()
            assert f"担当は{name}、内線は{number}" in prompt
    assert max(prompts.values()) > 1


def test_exact_upper_bound_and_small_samples():
    assert upper_bound(0, 64) == pytest.approx(1 - 0.05 ** (1 / 64))
    assert upper_bound(0, 298) > 0.01 > upper_bound(0, 299)
    assert upper_bound(4, 1024) < 0.01 < upper_bound(5, 1024)
    assert upper_bound(10, 10) == 1
    for k, n in ((0, 0), (-1, 5), (6, 5), (0.5, 1)):
        with pytest.raises(ValueError):
            upper_bound(k, n)


def test_gate_uses_all_draws_and_never_offsets_damage_with_repairs():
    _, labels = draw()
    rows = [
        dict(case_id=label["case_id"], baseline_correct=i < 4, edited_correct=i >= 5)
        for i, label in enumerate(labels)
    ]
    assert gate(rows)["status"] == "held"
    for subset in ([], rows[:-1], rows + rows[:1], rows[:-1] + [rows[0]]):
        assert gate(subset, independent=True)["damage_upper"] is None
    report = gate(rows, independent=True)
    assert report["status"] == "pass" and report["damage"] == 4
    assert sum(t["n"] for t in report["by_task"].values()) == 1024
    rows[4]["baseline_correct"] = True
    report = gate(reversed(rows), independent=True)
    assert report["repair"] == 1019 and report["damage"] == 5
    assert report["status"] == "held" and report["damage_upper"] > 0.01
    rows[4]["baseline_correct"] = None
    assert gate(rows, independent=True)["damage_upper"] is None
