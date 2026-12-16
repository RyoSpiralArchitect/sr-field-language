import csv

import pytest

from field_language.files import read
from scripts.review_cues import ROOT, reconstruct


@pytest.mark.parametrize(
    "column, bad, reason",
    [
        ("output_text", '"X"', "decoded letter"),
        ("p_eos_1", "0.123456", "EOS log odds"),
        ("stop_2", "1.23456", "EOS log odds"),
    ],
)
def test_replay_rejects_internally_inconsistent_export(column, bad, reason):
    receipt = read(ROOT / "receipt.json")
    with (ROOT / "responses.csv").open(encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["generated_ids"] == "[32]")
    uid = row["case_id"]
    row[column] = bad

    def example():
        return [{"case_id": uid, "messages": [{"content": "example"}]}], [
            {"target": "A", "alphabet": "AB"}
        ]

    with pytest.raises(ValueError, match=reason):
        list(reconstruct(example, {uid: row}, receipt))
