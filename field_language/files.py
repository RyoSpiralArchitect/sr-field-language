"""Run artifacts are append-only across stages. Reject changed inputs on handoff."""

import hashlib
import json
from pathlib import Path

CONTRACT = json.loads(Path(__file__).with_name("contract.json").read_text())
NORMAL = ("align", "validation", "calibration")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    return {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def check(root, hashes):
    for name, expected in hashes.items():
        if sha(root / name) != expected:
            raise ValueError(f"artifact changed: {name}")


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def read(path):
    return json.loads(path.read_text())


def rows(path, records):
    with path.open("x") as f:
        for record in records:
            f.write(dumps(record) + "\n")


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(root, profile="smoke", seed=20261215):
    from .datasets import generate
    from .ordinary import ordinary
    from .retention import draw

    groups = ordinary(profile, seed)
    cases, labels = generate(profile, seed)
    expected = CONTRACT["profiles"][profile]
    if (
        len(cases) != expected["eval"] + expected["probe"]
        or sum(y["split"] == "eval" for y in labels) != expected["eval"]
    ):
        raise ValueError("structural counts do not match the profile")
    groups["tasks"] = cases
    ids = [case["case_id"] for cases in groups.values() for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case_id across partitions")
    root.mkdir(parents=True, exist_ok=False)
    inputs, sealed = root / "inputs", root / "offline"
    inputs.mkdir()
    sealed.mkdir()
    for key, group in groups.items():
        rows(inputs / f"{key}.jsonl", group)
    rows(sealed / "labels.jsonl", labels)
    # Reserve a future cohort. No retention input goes to the observation path.
    keep, answers = draw()
    rows(sealed / "retention_cases.jsonl", keep)
    rows(sealed / "retention_labels.jsonl", answers)
    write(
        root / "plan.json",
        dict(
            profile=profile,
            seed=seed,
            contract=CONTRACT,
            sources=sources(),
            inputs={p.name: sha(p) for p in sorted(inputs.iterdir())},
            sealed={p.name: sha(p) for p in sorted(sealed.iterdir())},
        ),
    )
