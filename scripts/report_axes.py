"""Build a local, self-contained pair explorer from an unmodified v0.1a.1 analysis."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def continuation(row):
    """Literal prefixes only. Never upgrade invalid responses to correct answers."""
    c = row["first_token"]
    if c == "other":
        return "other_start"
    if row["immediate_" + c]:
        return "stop"
    text = row["output_text"]
    prompt = row["prompt"].splitlines()
    if text.startswith(prompt[2 + (c == "B")]):
        return "option"
    if len(text) > 1 and prompt[-1].startswith(text):
        return "instruction"
    if text.startswith(c + ". " + prompt[2 + (c == "A")][3:]):
        return "conflict"
    return "other_continuation"


def collect(root):
    receipt = read(root / "complete.json")
    for name, expected in receipt["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed file {name}")
    summary = read(root / "summary.json")
    data = {r["case_id"]: r for r in lines(root / "cases.jsonl") if r["split"] == "eval"}
    if len(data) != summary["behavior"]["all"]["n"]:
        raise ValueError("missing cases")
    for r in data.values():
        r["continuation"] = continuation(r)
    pairs = []
    for row in lines(root / "pairs.jsonl"):
        i, j = row["case_ids"]
        if row["kind"] == "paraphrase":
            pairs.append([i, j])
        else:
            data[i][row["kind"]] = j
            data[j][row["kind"]] = i
    if sorted(i for pair in pairs for i in pair) != sorted(data):
        raise ValueError("incomplete wording pairs")
    if any(not all(k in r for k in ("structure", "order")) for r in data.values()):
        raise ValueError("missing matched contrast")
    # Open the wristwatch example used in the earlier two-axis audit, if present.
    pairs.sort(key=lambda pair: ("38f311255ff0a612c261ef98" not in pair, *pair))
    extra = {}
    for task in summary["behavior"]:
        sample = [r for r in data.values() if task == "all" or r["task"] == task]
        same = [
            (data[i], data[j])
            for i, j in pairs
            if (task == "all" or data[i]["task"] == task)
            and data[i]["first_token"] == data[j]["first_token"] != "other"
        ]
        flipped = [
            (a, b)
            for a, b in same
            if a["immediate_" + a["first_token"]] != b["immediate_" + b["first_token"]]
        ]
        valid = {"correct", "wrong_choice"}
        invalid = [r for r in sample if r["outcome"] not in valid and r["first_token"] != "other"]
        shifts = [r for r in sample if r["d"] * r["d_completed"] < 0]
        extra[task] = dict(
            after_ab_invalid=dict(Counter(r["continuation"] for r in invalid)),
            exact_option=sum(
                r["output_text"] == r["prompt"].splitlines()[2 + (r["first_token"] == "B")]
                for r in invalid
            ),
            same_start_eos_flips=len(flipped),
            same_start_transitions=dict(
                Counter(a["outcome"] + " -> " + b["outcome"] for a, b in flipped)
            ),
            same_start_high_mass=sum(min(a["q"], b["q"]) > 0.99 for a, b in flipped),
            shorter_stops=sum(a["immediate_" + a["first_token"]] for a, _ in flipped),
            a_to_b=sum(r["d"] > 0 for r in shifts),
            b_to_a=sum(r["d"] < 0 for r in shifts),
            other_start_shifts=sum(r["first_token"] == "other" for r in shifts),
            shifts_on_valid=sum(r["outcome"] in valid for r in shifts),
            forced_by_gold={
                c: {
                    target: sum(r["immediate_" + c] for r in sample if r["target"] == target)
                    for target in "AB"
                }
                for c in "AB"
            },
        )
    return dict(cases=data, pairs=pairs, summary=summary, extra=extra)


def render(root, out):
    data = collect(root)
    template = Path(__file__).with_name("three_axes.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with out.open("x", encoding="utf-8") as f:
        f.write(template.replace("__PAYLOAD__", payload))
    with out.with_suffix(".json").open("x", encoding="utf-8") as f:
        json.dump(data["extra"], f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.analysis, args.out)
