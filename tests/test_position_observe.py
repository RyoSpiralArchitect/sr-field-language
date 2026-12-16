from collections import Counter
import json

import numpy as np
import pytest
import torch

from field_language.datasets import generate as old_cases
from field_language.files import load_rows, read, check
from field_language.models import FrozenModels
from field_language.position.design import design
from field_language.position.observe import measured_case, visible_letters
from field_language.position.prepare import generate, prepare


def test_complete_crossed_design_and_seal(tmp_path):
    root = tmp_path / "p"
    prepare(root)
    with pytest.raises(FileExistsError):
        prepare(root)
    plan = read(root / "plan.json")
    assert plan["design"] == design()
    check(root / "inputs", plan["inputs"])
    check(root / "offline", plan["sealed"])
    prompts = load_rows(root / "inputs/tasks.jsonl")
    labels = load_rows(root / "offline/labels.jsonl")
    old_bodies = {
        case["messages"][0]["content"].splitlines()[0]
        for profile in ("smoke", "pilot")
        for case in old_cases(profile, 20261215)[0]
    }
    assert len(prompts) == len(labels) == 2048
    seen = Counter()
    for case, label in zip(prompts, labels, strict=True):
        assert visible_letters(case) == label["alphabet"]
        assert case["case_id"] == label["case_id"]
        body, question, first, last, instruction = case["messages"][0]["content"].splitlines()
        assert body not in old_bodies
        assert first[0] + last[0] == label["display"]
        assert question.endswith(plan["design"]["wordings"][label["wording"]])
        assert instruction[0] + instruction[6] == label["mention_order"]
        assert (
            dict((line[0], line[3:]) for line in (first, last))[label["target"]]
            == label["gold_text"]
        )
        seen[
            tuple(
                label[k]
                for k in ("item_id", "alphabet", "target", "display", "mention_order", "wording")
            )
        ] += 1
    assert len(seen) == 2048 and max(seen.values()) == 1
    assert len(set(r["item_id"] for r in labels)) == 64


def test_no_hidden_keys_or_mutated_text():
    cases, _ = generate()
    case = cases[0]
    with pytest.raises(ValueError):
        visible_letters(dict(case, target="A"))
    case["messages"][0]["content"] += "!"
    with pytest.raises(ValueError):
        visible_letters(case)


def test_tiny_wiring_and_order():
    torch.set_num_threads(1)
    model = FrozenModels("tiny", "cpu", 20261216)
    ids = {c: model.gtok.encode(c, add_special_tokens=False)[0] for c in "ABCD"}
    cases, _ = generate()
    for letters in ("AB", "CD"):
        case = next(c for c in cases if visible_letters(c) == letters)
        before = json.dumps(case)
        row, e, h, first, second = measured_case(model, case, ids)
        assert "".join(row["arms"]) == letters
        assert first.ndim == 1 and second.shape == (2, first.size)
        assert np.isfinite(e).all() and np.isfinite(h).all()
        assert row["natural"]["generated_ids"][0] == first.argmax()
        assert json.dumps(case) == before
        for j, c in enumerate(letters):
            arm = row["arms"][c]
            assert arm["generated_ids"][0] == ids[c]
            assert arm["generated_ids"][1] == second[j].argmax()
