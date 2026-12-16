"""Align by the three parent IDs and verify the four-line context before scoring."""

import argparse
from pathlib import Path

from ..files import load_rows
from ..symbol.analyze import compare, match as match_named
from ..symbol.design import INSTRUCTION as GENERIC
from .design import INSTRUCTION, MARGIN, design
from .effects import summary
from .prepare import generate


def match(records, prior):
    controls = {g["none"]["case_id"]: g for g in prior}
    if len(controls) != len(prior) or len(controls) != len(records):
        raise ValueError("unbalanced comparison")
    groups = []
    for r in records:
        g = controls.pop(r["generic_id"], None)
        if g is None or set(g) != {"none", "forward", "reverse"}:
            raise ValueError("missing or reused parent")
        old = g["none"]
        prefix, _, last = r["prompt"].rpartition("\n")
        if (
            last != INSTRUCTION
            or old["prompt"] != prefix + "\n" + GENERIC
            or r["mention_order"] != "none"
            or any(
                r[k] != old[k]
                for k in (
                    "task",
                    "item_id",
                    "alphabet",
                    "target",
                    "display",
                    "wording",
                    "mention_order",
                    "gold_text",
                    "foil_text",
                    "forward_id",
                    "reverse_id",
                )
            )
            or any(g[k]["case_id"] != r[k + "_id"] for k in ("forward", "reverse"))
        ):
            raise ValueError("unmatched instruction, prefix or key")
        match_named([old], [g["forward"], g["reverse"]])
        groups.append({**g, "referent": r})
    return groups


def summarize(groups):
    result = summary(groups)
    cd = result["all"]["CD"]["metrics"]
    result["criteria"] = dict(
        fewer_unlisted_starts=cd["unlisted_start"]["ci95"][1] < 0,
        preserved_immediate_eos=cd["immediate"]["ci95"][0] > -MARGIN,
        margin=MARGIN,
    )
    return result


def analyze(root, baseline, out):
    compare(
        root,
        baseline,
        out,
        protocol=design,
        cohort=generate,
        join=lambda records, path: match(records, load_rows(path / "matched.jsonl")),
        report=summarize,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    analyze(args.root, args.baseline, args.out)
