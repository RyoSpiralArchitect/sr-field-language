"""Replace only the final line, retaining all three original IDs offline."""

import argparse
from pathlib import Path

from ..field import digest
from ..files import rows, sha, write
from ..symbol.design import INSTRUCTION as GENERIC
from ..symbol.prepare import generate as generic
from .design import COUNT, INSTRUCTION, design


def generate():
    data = {}
    parents = set()
    for case, key in zip(*generic(), strict=True):
        prefix, _, last = case["messages"][0]["content"].rpartition("\n")
        if last != GENERIC or key["case_id"] != case["case_id"]:
            raise ValueError("unexpected generic cue")
        prompt = prefix + "\n" + INSTRUCTION
        uid = digest(["v0.1b", prompt])[:24]
        data[uid] = (
            dict(case_id=uid, messages=[dict(role="user", content=prompt)]),
            {**key, "case_id": uid, "generic_id": case["case_id"]},
        )
        parents.update([case["case_id"], key["forward_id"], key["reverse_id"]])
    if len(data) != COUNT or len(parents) != 3 * COUNT or parents.intersection(data):
        raise ValueError("incomplete or duplicated comparison")
    cases, keys = zip(*(data[k] for k in sorted(data)), strict=True)
    return list(cases), list(keys)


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
