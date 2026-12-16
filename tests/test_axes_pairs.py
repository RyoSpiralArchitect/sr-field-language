import json

import pytest

from field_language.axes.pairs import summarize_pairs
from field_language.datasets import generate


def _records(profile="smoke"):
    rows = []
    for case, label in zip(*generate(profile, 20261216), strict=True):
        if label["split"] != "eval":
            continue
        prompt = case["messages"][0]["content"]
        short = prompt.splitlines()[1].endswith("はどちらですか。")
        sign = 1 if short else -1
        rows.append(
            dict(
                **label,
                prompt=prompt,
                d=3 if label["target"] == "A" else -1,
                f=3 if short else 2,
                g=1,
                stop_A=2 * sign,
                stop_B=4 * sign,
                end_A=sign,
                end_B=sign,
                first_token=label["target"],
                outcome="correct" if short else "invalid_eos",
            )
        )
    return rows


def test_matched_contrasts_and_choice_bias():
    records = _records()
    rows, summary = summarize_pairs([{"split": "train"}, *records])
    assert (rows, summary) == summarize_pairs(reversed(records))
    json.dumps([rows, summary], allow_nan=False)
    n = len(records) // 2
    assert n == 16 and len(rows) == 3 * n
    para, structure, order = (summary["all"][k] for k in ("paraphrase", "structure", "order"))
    assert para["n_pairs"] == para["same_AB"] == para["changes_validity"] == n
    assert para["validity_same_AB_eos_flip"] == n
    assert para["median_abs_delta"]["end_B"] == 2
    assert para["effects"]["stop_mean"]["difference"] == 6
    for metric in ("valid", "f", "eos_A", "eos_B", "eos_mean"):
        assert para["effects"][metric]["difference"] == 1
        assert para["effects"][metric]["ci95"] is None
    assert structure["flips"]["d"] == order["both_right"] == n
    assert (order["median_content"], order["median_abs_bias"]) == (2, 1)


def test_ties_and_non_choice_start_are_separate():
    records = _records()
    sample = next(r for r in records if r["target"] == "A")
    sample.update(d=0, end_A=0)
    next(r for r in records if r["target"] == "B" and r["outcome"] == "invalid_eos").update(
        first_token="other", outcome="length"
    )
    rows, summary = summarize_pairs(records)
    json.dumps([rows, summary], allow_nan=False)
    para = summary["all"]["paraphrase"]
    assert para["tie_pairs"]["d"] == para["validity_same_AB_eos_tie"] == 1
    assert para["changes_start"] == para["validity_start_changed"] == 1
    assert para["effects"]["choice_aligned"]["n_pairs"] == 15
    assert para["effects"]["eos_A"]["n_pairs"] == 15
    assert para["effects"]["eos_B"]["n_pairs"] == 16
    assert para["effects"]["valid"]["n_pairs"] == 16


def test_paired_bootstrap_resamples_whole_families():
    records = [
        r for r in _records("pilot") if r["template_family_id"] in ("negation-16", "negation-17")
    ]
    for r in records:
        if r["template_family_id"] == "negation-17":
            r["end_A"] *= -1
    _, summary = summarize_pairs(records)
    effect = summary["negation"]["paraphrase"]["effects"]["eos_A"]
    assert effect["n_pairs"] == 16 and effect["difference"] == 0
    assert effect["ci95"] == [-1, 1]


def test_reject_unmatched_and_corrupt_cases():
    records = _records()
    with pytest.raises(ValueError, match="exactly two"):
        summarize_pairs(records[1:])
    with pytest.raises(ValueError, match="duplicate"):
        summarize_pairs([*records, records[0]])
    with pytest.raises(ValueError, match="nonfinite"):
        summarize_pairs([*records[1:], dict(records[0], stop_A=float("nan"))])
    records[0]["target"] = "B" if records[0]["target"] == "A" else "A"
    with pytest.raises(ValueError, match="inconsistent"):
        summarize_pairs(records)
