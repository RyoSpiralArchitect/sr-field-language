"""Reconstruct the 4,096 prompts and reproduce the cue comparison without weights."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
import shutil

from scipy.special import expit

from field_language.files import check, dumps, load_rows, read, sha, write
from field_language.position.analyze import outcome, verify_trace
from field_language.position.prepare import generate as named
from field_language.referent.analyze import match, summarize
from field_language.referent.prepare import generate as referent
from field_language.symbol.analyze import match as match_named
from field_language.symbol.prepare import generate as generic

ROOT = Path("results/2026-12-16-cues")
FIELDS = (
    "case_id",
    "generated_ids",
    "output_text",
    "finish_reason",
    "first_id",
    "d_gold",
    "q",
    "next_id_1",
    "next_id_2",
    "stop_1",
    "stop_2",
    "p_eos_1",
    "p_eos_2",
)


def export(job, root):
    """Project the closed local analysis onto a small table of observable quantities."""
    analysis = job / "analysis"
    complete = read(analysis / "complete.json")
    check(analysis, complete["files"])
    manifest = read(job / "run/runtime/manifest.json")
    result = read(analysis / "summary.json")
    if result["run_id"] != manifest["run_id"] or result["observation"]["files"][
        "manifest.json"
    ] != sha(job / "run/runtime/manifest.json"):
        raise ValueError("manifest mismatch")
    root.mkdir(exist_ok=False, parents=True)
    with (root / "responses.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for group in load_rows(analysis / "matched.jsonl"):
            for name in ("forward", "reverse", "none", "referent"):
                row = group[name]
                writer.writerow(
                    [
                        dumps(row[k]) if k in ("generated_ids", "output_text") else row[k]
                        for k in FIELDS
                    ]
                )
    shutil.copyfile(analysis / "summary.json", root / "summary.json")
    write(
        root / "receipt.json",
        dict(
            commit=(job / "commit.txt").read_text().strip(),
            run_id=manifest["run_id"],
            tokens=manifest["tokens"],
            eos=manifest["model"]["eos_token_ids"],
            source_matched_sha256=complete["files"]["matched.jsonl"],
            files={name: sha(root / name) for name in ("summary.json", "responses.csv")},
        ),
    )


def reconstruct(cohort, data, receipt):
    for case, key in zip(*cohort(), strict=True):
        row = data.pop(case["case_id"])
        for k in FIELDS[1:]:
            if k != "finish_reason":
                row[k] = json.loads(row[k])
        eos = receipt["eos"]
        verify_trace(row, row["first_id"], eos)
        tokens = receipt["tokens"]
        raw = next((letter for letter, idx in tokens.items() if idx == row["first_id"]), "other")
        if len(row["generated_ids"]) == 1 and raw in tokens and row["output_text"] != raw:
            raise ValueError("single token and decoded letter disagree")
        for i in (1, 2):
            if not isclose(
                expit(row[f"stop_{i}"]), row[f"p_eos_{i}"], rel_tol=1e-12, abs_tol=1e-15
            ):
                raise ValueError("inconsistent EOS log odds and probability")
        row.update(
            key,
            prompt=case["messages"][0]["content"],
            first_ABCD=raw,
            first_token=raw if raw in tuple(key["alphabet"]) else "other",
            outcome=outcome(row, key["alphabet"], key["target"]),
            immediate_1=row["next_id_1"] in eos,
            immediate_2=row["next_id_2"] in eos,
        )
        if raw in tuple(key["alphabet"]):
            i = key["alphabet"].index(raw) + 1
            ids = row["generated_ids"]
            if (len(ids) == 1) != row[f"immediate_{i}"] or (
                len(ids) > 1 and ids[1] != row[f"next_id_{i}"]
            ):
                raise ValueError("natural and forced branches disagree")
        yield row


def agrees(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(agrees(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(agrees(a, b) for a, b in zip(x, y, strict=True))
    if isinstance(x, float):
        return isclose(x, y, rel_tol=0, abs_tol=1e-10)
    return x == y


def review(root):
    receipt = read(root / "receipt.json")
    check(root, receipt["files"])
    expected = read(root / "summary.json")
    if receipt["run_id"] != expected["run_id"]:
        raise ValueError("wrong run")
    with (root / "responses.csv").open(encoding="utf-8", newline="") as f:
        entries = list(csv.DictReader(f))
    data = {r["case_id"]: r for r in entries}
    if len(data) != len(entries):
        raise ValueError("duplicate observation")
    old, new, current = [list(reconstruct(c, data, receipt)) for c in (named, generic, referent)]
    groups = match(current, match_named(new, old))
    result = summarize(groups)
    if data or not all(agrees(result[k], expected[k]) for k in result):
        raise ValueError("unmatched cases or inconsistent result")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Local job directory for a new publication")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.export:
        export(args.export, args.root)
    result = review(args.root)
    print("Verified four cues for", sum(v["n"] for v in result["all"].values()), "groups")
    print(dumps(result["criteria"]))
