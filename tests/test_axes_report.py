import pytest

from scripts.report_axes import continuation


@pytest.mark.parametrize(
    "text,kind",
    [
        ("A", "stop"),
        ("A. 赤", "option"),
        ("B. 青\n\n理由", "option"),
        ("A. 青", "conflict"),
        ("B. 赤", "conflict"),
        ("A または B", "instruction"),
        ("Aです", "other_continuation"),
        ("赤", "other_start"),
    ],
)
def test_literal_prefixes(text, kind):
    row = {
        "prompt": "箱がある。\n色は？\nA. 赤\nB. 青\nA または B の1文字だけで答えてください。",
        "first_token": text[0] if text[0] in "AB" else "other",
        "output_text": text,
        "immediate_A": text == "A",
        "immediate_B": text == "B",
    }
    assert continuation(row) == kind
