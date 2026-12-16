"""Offline case alignment and comparison of named and unnamed response cues."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

from ..files import check, read, sha, write, load_rows, rows
from ..position.analyze import opened, case_axes, behavior
from ..position.design import ALPHABETS, SEED, TASKS
from .design import INSTRUCTION, design
from .effects import effects
from .prepare import generate


def match(records, prior):
    """Match both earlier orders once, preserving the original row order and target."""
    by_id = {r["case_id"]: r for r in prior}
    if len(by_id) != len(prior) or len(prior) != 2 * len(records):
        raise ValueError("unbalanced parent")
    result = []
    for r in records:
        prefix, _, last = r["prompt"].rpartition("\n")
        if last != INSTRUCTION or r["mention_order"] != "none":
            raise ValueError("unexpected new condition")
        group = {"none": r}
        for name in ("forward", "reverse"):
            parent = by_id.pop(r[name + "_id"], None)
            if parent is None:
                raise ValueError("duplicate or unknown parent")
            letters = r["alphabet"]
            order = letters if name == "forward" else letters[::-1]
            expected = f"{prefix}\n{order[0]} または {order[1]} の1文字だけで答えてください。"
            if (
                parent["prompt"] != expected
                or parent["mention_order"] != order
                or any(
                    parent[k] != r[k]
                    for k in (
                        "alphabet",
                        "task",
                        "item_id",
                        "target",
                        "display",
                        "wording",
                        "gold_text",
                        "foil_text",
                    )
                )
            ):
                raise ValueError("unmatched prefix or key")
            group[name] = parent
        result.append(group)
    if by_id:
        raise ValueError("unmatched controls")
    return result


def transitions(groups, name):
    moves = Counter()
    changed_start = changed_preference = better = worse = valid_up = valid_down = 0
    valid = {"correct", "wrong_choice"}
    for g in groups:
        a, b = g[name], g["none"]
        moves[a["outcome"] + " -> " + b["outcome"]] += 1
        changed_start += (a["first_token"] == "other") != (b["first_token"] == "other")
        changed_preference += a["d"] * b["d"] < 0
        better += a["outcome"] != "correct" and b["outcome"] == "correct"
        worse += a["outcome"] == "correct" and b["outcome"] != "correct"
        valid_up += a["outcome"] not in valid and b["outcome"] in valid
        valid_down += a["outcome"] in valid and b["outcome"] not in valid
    return dict(
        n=len(groups),
        changed_start=changed_start,
        changed_preference=changed_preference,
        gained_correct=better,
        lost_correct=worse,
        gained_valid=valid_up,
        lost_valid=valid_down,
        moves=dict(moves),
    )


def summarize(groups):
    fx = effects([r for g in groups for r in g.values()], seed=SEED)
    by_task = {}
    for task in ("all", *TASKS):
        by_task[task] = {}
        for letters in ALPHABETS:
            sample = [
                g
                for g in groups
                if g["none"]["alphabet"] == letters and (task == "all" or g["none"]["task"] == task)
            ]
            conditions = {}
            for name in ("none", "forward", "reverse"):
                cases = [g[name] for g in sample]
                by_display = {
                    order: behavior([r for r in cases if r["display"] == order])
                    for order in (letters, letters[::-1])
                }
                total = behavior(cases)

                # Reconstruct the lower minus upper contrast from discordant counts.
                def gap(order):
                    cell = by_display[order]
                    return (cell["second_only"] - cell["first_only"]) / cell["n"]

                check_delta = (gap(letters) - gap(letters[::-1])) / 2
                if abs(check_delta - fx[task][letters]["forced"]["row"]["immediate"][name]) > 1e-10:
                    raise ValueError("independent row contrast failed")
                by_wording = {
                    w: behavior([r for r in cases if r["wording"] == w]) for w in ("short", "long")
                }
                conditions[name] = dict(total=total, display=by_display, wording=by_wording)
            by_task[task][letters] = dict(
                conditions=conditions,
                transitions={k: transitions(sample, k) for k in ("forward", "reverse")},
            )
    return dict(effects=fx, behavior=by_task)


def compare(root, baseline, out, *, protocol, cohort, join, report):
    """Check all sealed inputs and the historical analysis before matching any responses."""
    plan = protocol()
    count = plan["n"]
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    try:
        if sha(baseline / "complete.json") != plan["baseline_complete"]:
            raise ValueError("unexpected comparison run")
        check(baseline, read(baseline / "complete.json")["files"])
        if read(baseline / "summary.json")["run_id"] != plan["baseline_run"]:
            raise ValueError("comparison run ID drift")
        manifest, done, stream = opened(root, protocol=protocol, cohort=cohort)
        records, arms = [], []
        for i, parts in enumerate(stream):
            row, both = case_axes(i, manifest, *parts)
            records.append(row)
            arms.extend(both)
        if (
            len(records) != count
            or len(arms) != 2 * count
            or any(a["mention"] is not None for a in arms)
            or sum(a["natural_start"] for a in arms) != done["matched_natural"]
        ):
            raise ValueError("invalid branch records")
        groups = join(records, baseline)
        result = report(groups)
        result.update(
            stage=plan["stage"],
            run_id=manifest["run_id"],
            runtime_sha256=sha(root / "runtime/complete.json"),
            baseline_run=plan["baseline_run"],
            baseline_complete=plan["baseline_complete"],
            observation=done,
        )
        rows(out / "matched.jsonl", groups)
        for name, values in (("cases", records), ("branches", arms)):
            rows(out / f"{name}.jsonl", values)
            with (out / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
        write(out / "summary.json", result)
        write(
            out / "complete.json",
            dict(
                files={p.name: sha(p) for p in sorted(out.iterdir())},
                analyzer_sha256=sha(Path(__file__)),
                elapsed_s=perf_counter() - start,
            ),
        )
    except Exception as exc:
        write(out / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise


def analyze(root, baseline, out):
    compare(
        root,
        baseline,
        out,
        protocol=design,
        cohort=generate,
        join=lambda records, path: match(records, load_rows(path / "cases.jsonl")),
        report=summarize,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    analyze(args.root, args.baseline, args.out)
