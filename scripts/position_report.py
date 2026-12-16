"""Generate a dependency-free viewer from an intact position analysis."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def build(root, output):
    receipt = json.loads((root / "complete.json").read_text())
    for name, value in receipt["files"].items():
        if sha256((root / name).read_bytes()).hexdigest() != value:
            raise ValueError(f"analysis file changed {name}")
    summary = json.loads((root / "summary.json").read_text())
    count = 0
    data = {}
    for line in (root / "cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        count += 1
        word = case["wording"]
        letters = case["alphabet"]
        group = letters + str(letters.index(case["target"])) + word
        variants = data.setdefault(case["item_id"], {}).setdefault(group, {})
        cell = case["display"] + "_" + case["mention_order"]
        if cell in variants:
            raise ValueError("duplicate view cell")
        variants[cell] = {
            k: case[k]
            for k in (
                "case_id",
                "target",
                "prompt",
                "d",
                "q",
                "output_text",
                "outcome",
                "immediate_1",
                "immediate_2",
                "stop_1",
                "stop_2",
                "p_eos_1",
                "p_eos_2",
                "output_text_1",
                "output_text_2",
                "finish_reason_1",
                "finish_reason_2",
            )
        }
    if (
        count != 2048
        or len(data) != 64
        or any(len(d) != 8 or any(len(group) != 4 for group in d.values()) for d in data.values())
    ):
        raise ValueError("missing view cell")
    embedded = json.dumps(
        dict(items=data, summary=summary),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).replace("<", "\\u003c")
    html = Path(__file__).with_name("position.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(html.replace("__DATA__", embedded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.analysis, args.output)
