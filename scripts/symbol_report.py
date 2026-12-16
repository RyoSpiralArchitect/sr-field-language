"""Render three response instructions side by side, without an external data request."""

from hashlib import sha256
from pathlib import Path
import argparse
import json


def build(root, output):
    receipt = json.loads((root / "complete.json").read_text())
    for name, value in receipt["files"].items():
        if sha256((root / name).read_bytes()).hexdigest() != value:
            raise ValueError(f"changed analysis: {name}")
    summary = json.loads((root / "summary.json").read_text())
    cases = {}
    for line in (root / "matched.jsonl").read_text().splitlines():
        g = json.loads(line)
        r = g["none"]
        a = r["alphabet"]
        key = "|".join((a, r["wording"], str(a.index(r["target"])), str(int(a != r["display"]))))
        group = cases.setdefault(r["item_id"], {})
        if key in group:
            raise ValueError("duplicate view cell")
        group[key] = dict(stem=r["prompt"].splitlines()[:4], target=r["target"], conditions={})
        for name, x in g.items():
            entry = {
                field: x[field]
                for field in (
                    "case_id",
                    "first_token",
                    "outcome",
                    "output_text",
                    "q",
                    "d",
                    "output_text_1",
                    "output_text_2",
                    "p_eos_1",
                    "p_eos_2",
                    "immediate_1",
                    "immediate_2",
                    "finish_reason_1",
                    "finish_reason_2",
                )
            }
            entry["instruction"] = x["prompt"].splitlines()[-1]
            group[key]["conditions"][name] = entry
    if len(cases) != 64 or any(len(group) != 16 for group in cases.values()):
        raise ValueError("incomplete matched cases")
    payload = json.dumps(
        dict(items=cases, summary=summary),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    html = Path(__file__).with_name("symbol.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(html.replace("__DATA__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.analysis, args.output)
