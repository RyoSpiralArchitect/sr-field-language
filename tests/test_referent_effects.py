import json
from itertools import product

import pytest

from field_language.referent.effects import summary


def _item(task, item_id, switch=True):
    groups = []
    for alphabet, reverse, target, wording in product(
        ("AB", "CD"), (False, True), (0, 1), ("short", "long")
    ):
        display = alphabet[::-1] if reverse else alphabet
        group = {}
        for mode, mention in (
            ("none", "none"),
            ("referent", "none"),
            ("forward", alphabet),
            ("reverse", alphabet[::-1]),
        ):
            on = mode == "forward" or (mode == "referent" and switch)
            gold = alphabet[target]
            raw = gold if on else ("A" if alphabet == "CD" else "other")
            group[mode] = dict(
                task=task,
                item_id=item_id,
                case_id=f"{task}-{item_id}-{len(groups)}-{mode}",
                alphabet=alphabet,
                display=display,
                target=gold,
                wording=wording,
                mention_order=mention,
                d_gold=2 if on else -3,
                first_ABCD=raw,
                first_token=gold if on else "other",
                generated_ids=[ord(raw)] if raw != "other" else [0],
                output_text=raw,
                finish_reason="eos",
                outcome="correct" if on else "invalid_eos",
                q=0.75 if on else 0.25,
                immediate_1=(display[1] == alphabet[0]) or on,
                immediate_2=(display[1] == alphabet[1]) or on,
                p_eos_1=0.5,
                p_eos_2=0.5,
                stop_1=0,
                stop_2=0,
            )
        groups.append(group)
    return groups


def test_equal_letter_weight_row_order_and_natural_transitions():
    result = summary(_item("quotation", 0))
    json.dumps(result, allow_nan=False)
    assert result["quotation"] == result["all"]
    cd = result["all"]["CD"]
    assert cd["n"] == 8 and cd["n_items"] == 1
    assert cd["counts"]["none"]["unlisted_start"] == 8
    assert cd["counts"]["referent"]["correct"] == 8
    assert cd["metrics"]["row_gap"]["difference"] == -1
    assert cd["metrics"]["immediate"] == dict(
        none=0.5,
        referent=1,
        forward=1,
        reverse=0.5,
        balanced=0.75,
        difference=0.5,
        ci95=None,
    )
    for k in ("starts", "preferred_correct", "valid", "correct"):
        assert cd["metrics"][k]["difference"] == 1
    assert cd["metrics"]["unlisted_single_eos"]["difference"] == -1
    assert result["all"]["AB"]["metrics"]["unlisted_start"]["none"] == 0
    assert cd["transitions"]["start"] == {"A": {"C": 4, "D": 4}}
    assert cd["transitions"]["outcome"]["invalid_eos"]["correct"] == 8
    assert cd["transitions"]["preference_flips"] == 8


def test_unlisted_starts_need_exact_single_eos_and_ties_are_not_flips():
    groups = _item("negation", 0)
    before = [g["none"] for g in groups if g["none"]["alphabet"] == "CD"]
    before[0].update(output_text="A. 青", generated_ids=[32, 13, 1], d_gold=0)
    before[1].update(finish_reason="length", outcome="length", generated_ids=[32] * 8)
    before[2].update(output_text="A ", generated_ids=[32, 220])
    cd = summary(groups)["all"]["CD"]
    counts = cd["counts"]["none"]
    assert counts["unlisted_start"] == 8
    assert counts["unlisted_single_eos"] == 5
    assert counts["invalid_eos"] == 7
    assert counts["length"] == 1
    assert cd["transitions"]["preference_ties"] == 1
    assert cd["transitions"]["preference_flips"] == 7


def test_paired_item_draws_stratified_by_task():
    groups = (
        _item("negation", 1)
        + _item("negation", 2, False)
        + _item("reference", 1)
        + _item("reference", 2)
    )
    result = summary(groups)
    assert result == summary(groups[::-1])
    assert result["seed"] == 20261216 and result["bootstrap"] == 2000
    assert result["negation"]["AB"]["metrics"]["correct"]["ci95"] == [0, 1]
    assert result["reference"]["AB"]["metrics"]["correct"]["ci95"] == [1, 1]
    cd = result["all"]["CD"]
    assert cd["metrics"]["correct"]["difference"] == 0.75
    assert cd["metrics"]["correct"]["ci95"] == [0.5, 1]
    assert cd["metrics"]["row_gap"]["ci95"] == [-1, -0.5]
    assert cd["transitions"]["preference_flip_ci95"] == [0.5, 1]


def test_reject_incomplete_or_misaligned_controls():
    groups = _item("correction", 0)
    with pytest.raises(ValueError, match="48 cases"):
        summary(groups[:-1])
    groups[0]["referent"]["display"] = "BA"
    with pytest.raises(ValueError, match="Mismatched"):
        summary(groups)
    groups[0]["referent"]["display"] = "AB"
    groups[0]["forward"], groups[0]["reverse"] = groups[0]["reverse"], groups[0]["forward"]
    with pytest.raises(ValueError, match="order"):
        summary(groups)
