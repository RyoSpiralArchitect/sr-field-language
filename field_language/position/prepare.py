"""Produce a content-hashed neutral prompt stream and a separate, sealed answer key."""

import argparse
from itertools import product
from pathlib import Path

from ..field import digest
from ..files import write, rows, sha
from .design import COUNT, ALPHABETS, ENDINGS, TASKS, design
from .items import ITEMS


def generate():
    data = []
    bodies = set()
    if set(ITEMS) != set(TASKS):
        raise ValueError("unexpected tasks")
    for task in TASKS:
        if len(ITEMS[task]) != 16:
            raise ValueError("expected sixteen items")
        earlier = 0
        for i, (body, subject, gold, foil) in enumerate(ITEMS[task]):
            if (
                body in bodies
                or any(
                    not part
                    or part.strip() != part
                    or "\n" in part
                    or any(c in part for c in "ABCD")
                    for part in (body, subject, gold, foil)
                )
                or body.count(gold) != 1
                or body.count(foil) != 1
                or gold in foil
                or foil in gold
            ):
                raise ValueError(f"invalid item {task} {i}")
            earlier += body.index(gold) < body.index(foil)
            bodies.add(body)
            for letters, wording, assignment, display, mention in product(
                ALPHABETS, ENDINGS, (0, 1), (0, 1), (0, 1)
            ):
                target = letters[assignment]
                values = {target: gold, letters[1 - assignment]: foil}
                line = letters[::-1] if display else letters
                order = letters[::-1] if mention else letters
                text = "\n".join(
                    [
                        body,
                        subject + ENDINGS[wording],
                        *(f"{k}. {values[k]}" for k in line),
                        f"{order[0]} または {order[1]} の1文字だけで答えてください。",
                    ]
                )
                key = digest(["v0.1b", text])[:24]
                case = dict(case_id=key, messages=[dict(role="user", content=text)])
                label = dict(
                    case_id=key,
                    task=task,
                    item_id=f"{task}-{i + 1:02d}",
                    alphabet=letters,
                    wording=wording,
                    target=target,
                    gold_text=gold,
                    foil_text=foil,
                    display=line,
                    mention_order=order,
                )
                data.append((case, label))
        if earlier != 8:
            raise ValueError(f"imbalanced mention order in {task}")
    if len(data) != COUNT or len({c["case_id"] for c, _ in data}) != COUNT:
        raise ValueError("incomplete or duplicate prompts")
    return zip(*sorted(data, key=lambda x: x[0]["case_id"]), strict=True)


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
