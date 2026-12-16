import numpy as np
import pytest
from field_language.position.analyze import (
    outcome,
    case_axes,
    verify_contrasts,
    arrangements,
)
from field_language.field import Field
from field_language.position.prepare import generate
from field_language.position.effects import effects


def test_only_designated_answers_allowed():
    for text, reason, result in [
        (" D\n", "eos", "correct"),
        ("C", "eos", "wrong_choice"),
        ("A", "eos", "invalid_eos"),
        ("", "eos", "invalid_eos"),
        ("CD", "eos", "invalid_eos"),
        ("D", "length", "length"),
    ]:
        assert outcome(dict(output_text=text, finish_reason=reason), "CD", "D") == result


def test_whole_design_recovers_row_only_and_preserves_intrusions():
    info = {"model": {"eos_token_ids": [5, 6]}, "tokens": dict(A=0, B=1, C=2, D=3)}
    cases, labels = generate()
    first = np.array([5, 2, 1, -1, 0, 0, 0])
    records, branches = [], []
    for i, (case, key) in enumerate(zip(cases, labels, strict=True)):
        view = Field.from_case(case).observe()
        second = np.zeros((2, 7))
        arms = {}
        for j, c in enumerate(key["alphabet"]):
            last = key["display"].endswith(c)
            second[j, 5 if last else 4] = 10
            ids = [info["tokens"][c]]
            arms[c] = dict(
                output_text=c if last else c + ". X",
                generated_ids=ids if last else ids + [4],
                finish_reason="eos",
            )
        rec = dict(
            index=i,
            prefix_id=view.prefix_id,
            state_rev=view.state_rev,
            case_id=key["case_id"],
            arms=arms,
            natural=arms.get("A", dict(output_text="A", generated_ids=[0], finish_reason="eos")),
        )
        row, pair = case_axes(i, info, case, key, rec, first, second)
        records.append(row)
        branches.extend(pair)
    cell = arrangements(records)
    fx = effects(branches)
    assert cell["all"]["CD"]["all"]["invalid_eos"] == 1024
    assert cell["all"]["AB"]["AB_BA"]["second_only"] == 256
    assert cell["all"]["AB"]["BA_BA"]["first_only"] == 256
    main = fx["all"]["AB"]["main"]
    assert main["row"]["immediate"]["difference"] == 1
    assert (
        main["letter"]["immediate"]["difference"] == main["mention"]["immediate"]["difference"] == 0
    )
    verify_contrasts(cell, fx)
    main["row"]["immediate"]["difference"] = 0
    with pytest.raises(ValueError, match="contrast"):
        verify_contrasts(cell, fx)
    rec["index"] = -1
    with pytest.raises(ValueError, match="lineage"):
        case_axes(i, info, case, key, rec, first, second)
