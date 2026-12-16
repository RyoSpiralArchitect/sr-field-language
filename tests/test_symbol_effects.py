import json
from itertools import product

import pytest

from field_language.symbol.effects import effects


def _item(task, item, shift=0):
    records = []
    for a, mode, reverse, target, long in product(range(2), range(3), range(2), range(2), range(2)):
        alphabet = ("AB", "CD")[a]
        offset = shift + 10 * a + 2 * long + (4, 0, -2)[mode]
        records.append(
            dict(
                task=task,
                item_id=item,
                case_id=f"{task}-{item}-{len(records)}",
                alphabet=alphabet,
                display=alphabet[::-1] if reverse else alphabet,
                target=alphabet[target],
                wording=("short", "long")[long],
                mention_order=("none", alphabet, alphabet[::-1])[mode],
                immediate_1=bool(reverse),
                immediate_2=bool(reverse),
                p_eos_1=0.25,
                p_eos_2=0.75,
                stop_1=offset + 2 * reverse + 3 * (1 - target),
                stop_2=offset + 6 * (1 - reverse) + 3 * target + 5,
                d_gold=(2, 0, -1)[mode],
                q=(1, 0.5, 0)[mode],
                first_token=(alphabet[target], alphabet[1], "other")[mode],
                outcome=("correct", "correct" if target else "wrong_choice", "length")[mode],
            )
        )
    return records


def test_separate_letter_row_gold_and_instruction_effects():
    report = effects(_item("quotation", 0))
    json.dumps(report, allow_nan=False)
    assert report["all"] == report["quotation"]
    assert report["all"]["n_cases"] == 48
    for alphabet in ("AB", "CD"):
        group = report["all"][alphabet]
        forced = group["forced"]
        assert forced["letter"]["stop"]["none"] == 7
        assert forced["row"]["stop"]["none"] == 4
        assert forced["gold"]["stop"]["none"] == 3
        assert forced["letter"]["p_eos"]["reverse"] == 0.5
        assert forced["mean"]["immediate"]["forward"] == 0.5
        assert group["row_by_letter"][alphabet[0]]["none"] == 1
        assert group["row_by_letter"][alphabet[1]]["none"] == -1
        assert forced["row"]["immediate"]["none"] == 0
        level = forced["mean"]["stop"]
        base = 10 if alphabet == "CD" else 0
        assert level["none"] == 11 + base
        assert level["forward"] == 7 + base
        assert level["reverse"] == 5 + base
        assert level["balanced"] == 6 + base
        assert level["none_minus_forward"] == 4
        assert level["none_minus_reverse"] == 6
        assert level["none_minus_balanced"] == 5
        assert all(bound is None for bound in level["ci95"].values())


def test_natural_rates_include_invalid_answers_and_d_ties():
    natural = effects(_item("negation", 0))["all"]["CD"]["natural"]
    assert natural["preferred_correct"]["forward"] == 0
    assert natural["q"]["balanced"] == 0.25
    assert natural["starts"]["none_minus_reverse"] == 1
    assert natural["valid"]["balanced"] == 0.5
    assert natural["correct"]["balanced"] == 0.25
    assert natural["wrong_choice"]["none_minus_balanced"] == -0.25


def test_paired_item_intervals_are_stratified_and_order_independent():
    records = (
        _item("reference", 0)
        + _item("reference", 1, 4)
        + _item("correction", 0, 8)
        + _item("correction", 1, 8)
    )
    report = effects(records)
    assert report == effects(records[::-1])
    assert report["bootstrap"] == 2000
    assert report["all"]["n_items"] == 4
    level = report["all"]["AB"]["forced"]["mean"]["stop"]
    assert level["ci95"]["none"] == [15, 17]
    assert level["ci95"]["none_minus_balanced"] == [5, 5]
    assert report["reference"]["AB"]["forced"]["mean"]["stop"]["ci95"]["none"] == [11, 15]


def test_incomplete_or_duplicate_design():
    data = _item("correction", 0)
    with pytest.raises(ValueError, match="48 cases"):
        effects(data[:-1])
    with pytest.raises(ValueError, match="Duplicate case"):
        effects(data[:-1] + [data[0]])
    with pytest.raises(ValueError, match="Duplicate symbol"):
        effects(data[:-1] + [dict(data[0], case_id="other")])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("task", "unknown"),
        ("display", "CD"),
        ("target", "C"),
        ("mention_order", "DC"),
        ("wording", "none"),
        ("first_token", "C"),
        ("outcome", "invalid"),
        ("q", -0.1),
        ("d_gold", float("nan")),
        ("p_eos_1", 1.1),
        ("stop_2", float("inf")),
        ("immediate_1", "False"),
    ],
)
def test_invalid_cases(key, value):
    data = _item("negation", 0)
    data[0][key] = value
    with pytest.raises(ValueError):
        effects(data)
