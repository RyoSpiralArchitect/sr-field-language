from collections import Counter
import pytest
from field_language.position.prepare import generate as named
from field_language.position.observe import visible_letters
from field_language.symbol.prepare import generate, prepare
from field_language.symbol.design import INSTRUCTION
from field_language.files import load_rows, read, check


def test_exact_triplets():
    prev = {r["case_id"]: r["messages"][0]["content"] for r in next(named())}
    cases, labels = generate()
    assert len(cases) == len(labels) == 1024
    assert len(set(c["case_id"] for c in cases)) == 1024
    assert set(Counter(r["item_id"] for r in labels).values()) == {16}
    for c, r in zip(cases, labels, strict=True):
        assert c["case_id"] == r["case_id"] and visible_letters(c) == r["alphabet"]
        assert r["mention_order"] == "none"
        body, _, last = c["messages"][0]["content"].rpartition("\n")
        assert last == INSTRUCTION == "記号を1文字だけで答えてください。"
        for k, order in [("forward_id", r["alphabet"]), ("reverse_id", r["alphabet"][::-1])]:
            assert (
                prev.pop(r[k])
                == body + f"\n{order[0]} または {order[1]} の1文字だけで答えてください。"
            )
    assert not prev


def test_only_public_messages_in_runtime_input(tmp_path):
    p = tmp_path / "run"
    prepare(p)
    plan = read(p / "plan.json")
    check(p / "inputs", plan["inputs"])
    check(p / "offline", plan["sealed"])
    assert plan["design"]["n"] == 1024
    assert all(set(c) == {"messages", "case_id"} for c in load_rows(p / "inputs/tasks.jsonl"))
    with pytest.raises(FileExistsError):
        prepare(p)
