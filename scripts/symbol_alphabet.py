"""Exploratory decomposition after noticing off-list A/B initials on C/D prompts.

Reuse saved first-token logits. No model call and no change to scoring.
"""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.special import logsumexp


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def calculate(job, old):
    analysis = job / "analysis"
    summary = read(analysis / "summary.json")
    if summary["runtime_sha256"] != sha(job / "run/runtime/complete.json") or summary[
        "baseline_complete"
    ] != sha(old / "analysis/complete.json"):
        raise ValueError("unmatched runs")
    records = []
    for base, key in ((job, "run_id"), (old, "baseline_run")):
        rt = base / "run/runtime"
        manifest = read(rt / "manifest.json")
        done = read(rt / "complete.json")
        path = base / "analysis/cases.jsonl"
        if (
            summary[key] != done["run_id"]
            or manifest["run_id"] != done["run_id"]
            or read(base / "analysis/complete.json")["files"]["cases.jsonl"] != sha(path)
            or any(
                sha(rt / f) != done["files"][f]
                for f in ("manifest.json", "first.npy", "records.jsonl")
            )
        ):
            raise ValueError("artifact mismatch")
        letters = manifest["tokens"]
        ids = [letters[c] for c in "ABCD"]
        first = np.load(rt / "first.npy", mmap_mode="r", allow_pickle=False)
        cases = list(map(json.loads, path.read_text().splitlines()))
        raw = list(map(json.loads, (rt / "records.jsonl").read_text().splitlines()))
        for i, (r, t, xx) in enumerate(zip(cases, raw, first, strict=True)):
            if r["index"] != i or r["case_id"] != t["case_id"] or r["first_id"] != int(xx.argmax()):
                raise ValueError("unaligned logits")
            x = xx.astype(float)
            z = x[ids]
            prob = np.exp(z - logsumexp(x))
            right = slice(0, 2) if r["alphabet"] == "AB" else slice(2, 4)
            if not np.isclose(prob[right].sum(), r["q"], rtol=1e-10, atol=1e-13):
                raise ValueError("mismatched letter probability")
            y = r["output_text"]
            records.append(
                dict(
                    alphabet=r["alphabet"],
                    case_id=r["case_id"],
                    order=r["mention_order"],
                    start=r["first_ABCD"],
                    p_four=float(prob.sum()),
                    q=r["q"],
                    p_set_given_four=float(np.exp(logsumexp(z[right]) - logsumexp(z))),
                    single=y if y in tuple("ABCD") and r["finish_reason"] == "eos" else None,
                    task=r["task"],
                    display=r["display"],
                )
            )
    table = {}
    for letters in ("AB", "CD"):
        table[letters] = {}
        for order in ["none", letters, letters[::-1]]:
            sample = [r for r in records if r["alphabet"] == letters and r["order"] == order]
            if len(sample) != 512:
                raise ValueError("wrong count")
            off = [r for r in sample if r["start"] != "other" and r["start"] not in letters]
            table[letters][order] = dict(
                n=len(sample),
                off_list=len(off),
                by_task=dict(Counter(r["task"] for r in off)),
                by_display=dict(Counter(r["display"] for r in off)),
                off_list_single=sum(r["single"] is not None for r in off),
                single=sum(r["single"] is not None for r in sample),
                starts_four=sum(r["start"] != "other" for r in sample),
                **{
                    k: float(np.mean([r[k] for r in sample]))
                    for k in ("q", "p_four", "p_set_given_four")
                },
            )
    return dict(
        note="post hoc restricted alphabet ABCD, original grades preserved",
        table=table,
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "old", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = calculate(args.job, args.old)
    with args.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
    print(json.dumps(result["table"]))
