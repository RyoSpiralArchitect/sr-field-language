import json
from itertools import product
from math import exp

import pytest

from field_language.position.effects import effects


def _item(task, item_id, slope=0):
    cells = []
    for alpha, letter, row, mention, gold, short in product((0, 1), repeat=6):
        alphabet = ("AB", "CD")[alpha]
        stop = (
            letter * (4 - 2 * alpha + slope + 8 * row - 6 * mention)
            + 2 * row
            - 3 * mention
            + gold
            + 5 * short
        )
        cells.append(
            dict(
                task=task,
                item_id=item_id,
                case_id=f"{task}-{item_id}-{len(cells)}",
                alphabet=alphabet,
                letter=alphabet[letter],
                row=row + 1,
                mention=mention + 1,
                is_gold=bool(gold),
                wording="short" if short else "long",
                immediate=bool(letter and short),
                p_eos=1 / (1 + exp(-stop)),
                stop=stop,
            )
        )
    return cells


def test_main_and_conditional_effects():
    data = _item("reference", "x")
    result = effects(data)
    json.dumps(result, allow_nan=False)
    assert result["all"] == result["reference"]
    assert result["all"]["n_branches"] == 64
    ab, cd = result["all"]["AB"], result["all"]["CD"]
    assert {k: v["stop"]["difference"] for k, v in ab["main"].items()} == {
        "letter": 5,
        "row": 6,
        "mention": -6,
        "gold": 1,
        "wording": 5,
    }
    assert ab["main"]["letter"]["immediate"] == dict(plus=0.5, minus=0, difference=0.5, ci95=None)
    assert ab["main"]["wording"]["immediate"]["difference"] == 0.5
    assert {k: v["stop"]["difference"] for k, v in ab["letter_by_position"].items()} == {
        "row1_mention1": 4,
        "row1_mention2": -2,
        "row2_mention1": 12,
        "row2_mention2": 6,
    }
    assert cd["row_by_letter"]["C"]["stop"]["difference"] == 2
    assert cd["row_by_letter"]["D"]["stop"]["difference"] == 10
    assert ab["mention_by_letter"]["A"]["stop"]["difference"] == -3
    assert ab["mention_by_letter"]["B"]["stop"]["difference"] == -9
    p = sum(r["p_eos"] for r in data if r["letter"] == "D" and r["row"] == 2) / 8
    assert cd["row_by_letter"]["D"]["p_eos"]["plus"] == pytest.approx(p)


def test_paired_item_bootstrap_stratifies_by_task():
    data = (
        _item("quotation", 0)
        + _item("quotation", 1, 4)
        + _item("negation", 0, 8)
        + _item("negation", 1, 8)
    )
    result = effects(data)
    assert result == effects(data[::-1])
    assert result["bootstrap"] == 2000
    assert result["all"]["n_items"] == 4
    assert result["quotation"]["AB"]["main"]["letter"]["stop"]["ci95"] == [5, 9]
    assert result["negation"]["AB"]["main"]["letter"]["stop"]["ci95"] == [13, 13]
    assert result["all"]["AB"]["main"]["letter"]["stop"]["ci95"] == [9, 11]
    assert result["all"]["AB_minus_CD"]["letter"]["stop"] == dict(
        plus=10, minus=8, difference=2, ci95=[2, 2]
    )


def test_reject_incomplete_or_duplicate_cells():
    data = _item("correction", "x")
    with pytest.raises(ValueError, match="complete"):
        effects(data[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        effects(data[:-1] + [data[0]])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("task", "unknown"),
        ("letter", "D"),
        ("row", True),
        ("mention", 3),
        ("is_gold", 1),
        ("wording", "other"),
        ("immediate", "false"),
        ("stop", float("nan")),
        ("p_eos", 1.1),
    ],
)
def test_reject_bad_levels_or_metrics(key, value):
    data = _item("correction", "x")
    data[0][key] = value
    with pytest.raises(ValueError):
        effects(data)
