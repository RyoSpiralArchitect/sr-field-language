import json

import pytest

from field_language.axes.factorial import factorial
from field_language.datasets import generate


def _records(profile="smoke"):
    rows = []
    for case, label in zip(*generate(profile, 20261216), strict=True):
        if label["split"] != "eval":
            continue
        prompt = case["messages"][0]["content"]
        lines = prompt.splitlines()
        w = 1 if lines[1].endswith("はどちらですか。") else -1
        so = 1 if label["target"] == "A" else -1
        o = 1 if lines[2][3:] < lines[3][3:] else -1
        s = so * o
        rows.append(
            dict(
                **label,
                prompt=prompt,
                d=1 + 2 * w - 3 * so + 4 * so * w,
                f=s + 2 * o + 3 * s * w + 4 * o * w,
                stop_A=0.1,
                stop_B=0.1,
            )
        )
    return rows


def test_known_orthogonal_contrasts_and_constants():
    rows = _records("pilot")
    summary = factorial([{"split": "train"}, *rows])
    assert summary == factorial(reversed(rows))
    json.dumps(summary, allow_nan=False)
    assert summary["all"]["n_blocks"] == 128
    for group in summary.values():
        d = group["d"]
        assert d["within_ss"] == 8 * group["n_blocks"] * 29
        assert d["constant_share"] == pytest.approx(1 / 30)
        assert d["mean_coefficients"] == {"W": 2, "SO": -3, "SOW": 4}
        assert d["shares"]["SO"] == pytest.approx(9 / 29)
        assert group["f"]["shares"] == pytest.approx(
            dict(S=1 / 30, O=4 / 30, SW=9 / 30, OW=16 / 30, W=0, SO=0, SOW=0)
        )
        assert group["stop_mean"]["constant_share"] == 1
        assert group["stop_diff"]["constant_share"] is None
        assert set(group["stop_mean"]["shares"].values()) == {None}


def test_invalid_cube_rejected():
    rows = _records()
    with pytest.raises(ValueError, match="eight"):
        factorial(rows[1:])
    with pytest.raises(ValueError, match="duplicate"):
        factorial([*rows, rows[0]])
    for change in (
        {"target": "B" if rows[0]["target"] == "A" else "A"},
        {"structure_pair_id": "bogus"},
        {"paraphrase_pair_id": "bogus"},
        {"stop_B": float("nan")},
    ):
        with pytest.raises(ValueError):
            factorial([dict(rows[0], **change), *rows[1:]])
