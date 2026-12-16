"""Collapse the two v0.1b instruction orders to one new observation per prefix."""

import argparse
from pathlib import Path

from ..field import digest
from ..files import rows, sha, write
from ..position.prepare import generate as position_generate
from .design import COUNT, INSTRUCTION, design


def generate():
    data = {}
    parents = set()
    for case, label in zip(*position_generate(), strict=True):
        text = case["messages"][0]["content"]
        prefix, _, last = text.rpartition("\n")
        order = label["mention_order"]
        if last != f"{order[0]} または {order[1]} の1文字だけで答えてください。":
            raise ValueError("unexpected parent instruction")
        prompt = prefix + "\n" + INSTRUCTION
        key = digest(["v0.1b", prompt])[:24]  # Same content-ID convention as v0.1b.
        sample = dict(case_id=key, messages=[dict(role="user", content=prompt)])
        new_label = {**label, "case_id": key, "mention_order": "none"}
        old_case, old_label, matched = data.setdefault(key, (sample, new_label, {}))
        condition = "forward" if order == label["alphabet"] else "reverse"
        if (
            sample != old_case
            or new_label != old_label
            or condition in matched
            or case["case_id"] in parents
        ):
            raise ValueError("ambiguous parent group")
        matched[condition] = case["case_id"]
        parents.add(case["case_id"])
    if len(data) != COUNT or len(parents) != 2 * COUNT or set(data) & parents:
        raise ValueError("missing or duplicate comparison")
    cases, labels = [], []
    for key in sorted(data):
        case, label, matched = data[key]
        if set(matched) != {"forward", "reverse"}:
            raise ValueError("incomplete pair")
        cases.append(case)
        labels.append(dict(**label, forward_id=matched["forward"], reverse_id=matched["reverse"]))
    return cases, labels


def prepare(root):
    cases, labels = generate()
    root.mkdir(exist_ok=False, parents=True)
    (root / "inputs").mkdir()
    (root / "offline").mkdir()
    rows(root / "inputs/tasks.jsonl", cases)
    rows(root / "offline/labels.jsonl", labels)
    write(
        root / "plan.json",
        dict(
            design=design(),
            inputs={"tasks.jsonl": sha(root / "inputs/tasks.jsonl")},
            sealed={"labels.jsonl": sha(root / "offline/labels.jsonl")},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
