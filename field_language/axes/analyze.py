"""Join both forced continuations to the parent only after the observation receipt closes."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, log_expit, logsumexp

from ..files import check, load_rows, read, rows, sha, write
from .factorial import factorial
from .geometry import geometry
from .observe import ARMS, LIMIT, parent
from .pairs import summarize_pairs
from .readout import POINTS, fit_readouts

SEED = 20261216


def contrast(logits, ids):
    """Log odds for a token set vs complement, greedy margin, and actual greedy ID."""
    a = np.array(logits, dtype=np.float64, copy=True)
    if (
        a.ndim != 1
        or not np.isfinite(a).all()
        or not 0 < len(ids) < len(a)
        or len(set(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= len(a)
    ):
        raise ValueError("bad logits or subset")
    greedy = int(a.argmax())
    subset = a[list(ids)]
    a[list(ids)] = -np.inf
    return float(logsumexp(subset) - logsumexp(a)), float(subset.max() - a.max()), greedy


def outcome(trace, target):
    reason = trace["finish_reason"]
    if reason == "length":
        return "length"
    if reason != "eos":
        raise ValueError("unknown finish reason")
    answer = trace["output_text"].strip()
    if answer not in ARMS:
        return "invalid_eos"
    return "correct" if answer == target else "wrong_choice"


def case_axes(info, label, case, trace, obs, first, second):
    tokens = [info["choice_ids"][k][0] for k in ARMS]
    eos = info["eos_token_ids"]
    f, g, best = contrast(first, tokens)
    d = float(first[tokens[0]]) - float(first[tokens[1]])
    start = ARMS[tokens.index(best)] if best in tokens else "other"
    ids = trace["generated_ids"]
    if (ids and ids[0] != best) or (not ids and best not in eos):
        raise ValueError("natural greedy mismatch")
    record = dict(
        **label,
        prompt=case["messages"][0]["content"],
        prefix_id=trace["prefix_id"],
        output_text=trace["output_text"],
        generated_ids=ids,
        finish_reason=trace["finish_reason"],
        first_id=best,
        first_token=start,
        outcome=outcome(trace, label["target"]),
        f=f,
        g=g,
        d=d,
        q=float(expit(f)),
        p_A_given_AB=float(expit(d)),
        d_gold=d if label["target"] == "A" else -d,
    )
    for j, key in enumerate(ARMS):
        arm = obs[key]
        generated = arm["generated_ids"]
        stop, end, greedy = contrast(second[j], eos)
        immediate = greedy in eos
        if (
            not generated
            or generated[0] != tokens[j]
            or len(generated) > LIMIT
            or bool(set(generated) & set(eos))
            or (len(generated) == LIMIT) != (arm["finish_reason"] == "length")
            or (len(generated) == 1) != immediate
            or (not immediate and generated[1] != greedy)
            or (
                start == key
                and any(
                    trace[k] != arm[k] for k in ("output_text", "generated_ids", "finish_reason")
                )
            )
        ):
            raise ValueError("branch mismatch")
        for name, value in dict(
            stop=stop,
            end=end,
            p_eos=float(expit(stop)),
            immediate=immediate,
            next_id=greedy,
            forced_text=arm["output_text"],
            forced_ids=generated,
            forced_finish=arm["finish_reason"],
            forced_outcome=outcome(arm, label["target"]),
        ).items():
            record[f"{name}_{key}"] = value
        # Exact two-token event, before any whitespace normalization.
        record[f"p_joint_{key}"] = float(expit(f) * expit((1 - 2 * j) * d) * expit(stop))
    record["d_completed"] = float(d + log_expit(record["stop_A"]) - log_expit(record["stop_B"]))
    record["p_joint"] = record["p_joint_A"] + record["p_joint_B"]
    record["p_joint_gold"] = record["p_joint_" + label["target"]]
    return record


def _aggregate(sample):
    starts = [r for r in sample if r["first_token"] in ARMS]
    immediate = [r for r in starts if r["immediate_" + r["first_token"]]]
    valid = [r for r in sample if r["outcome"] in ("correct", "wrong_choice")]
    if any(r["outcome"] not in ("correct", "wrong_choice") for r in immediate):
        raise ValueError("immediate closure must be valid")
    counts = Counter(r["outcome"] for r in sample)
    m = sum(r["d"] * r["d_completed"] < 0 for r in sample)
    return dict(
        n=len(sample),
        outcomes={k: counts[k] for k in ("correct", "wrong_choice", "length", "invalid_eos")},
        valid=len(valid),
        first=dict(Counter(r["first_token"] for r in sample)),
        preferred_correct=sum(r["d_gold"] > 0 for r in sample),
        choice_ties=sum(r["d"] == 0 for r in sample),
        natural_ab=len(starts),
        natural_immediate=len(immediate),
        valid_without_immediate=len(valid) - len(immediate),
        valid_outside_ab=sum(r["first_token"] == "other" for r in valid),
        natural_ab_invalid=sum(r["outcome"] in ("length", "invalid_eos") for r in starts),
        forced_immediate={k: sum(r["immediate_" + k] for r in sample) for k in ARMS},
        forced_patterns=dict(
            Counter(
                ("A" if r["immediate_A"] else "") + ("B" if r["immediate_B"] else "") or "neither"
                for r in sample
            )
        ),
        forced_immediate_gold=sum(r["immediate_" + r["target"]] for r in sample),
        forced_immediate_other=sum(
            r["immediate_B" if r["target"] == "A" else "immediate_A"] for r in sample
        ),
        forced_outcomes={k: dict(Counter(r["forced_outcome_" + k] for r in sample)) for k in ARMS},
        completed_preference_flips=m,
        completed_preferred_correct=sum(
            (r["d_completed"] if r["target"] == "A" else -r["d_completed"]) > 0 for r in sample
        ),
        completed_ties=sum(r["d_completed"] == 0 for r in sample),
        means={
            k: float(np.mean([r[k] for r in sample]))
            for k in ("q", "p_eos_A", "p_eos_B", "p_joint", "p_joint_gold")
        },
    )


def aggregate(records):
    sample = [r for r in records if r["split"] == "eval"]
    return {
        k: _aggregate([r for r in sample if k == "all" or r["task"] == k])
        for k in ["all", *sorted({r["task"] for r in sample})]
    }


def collect(base, observed):
    plan, info, _, cases, traces, first = parent(base)
    done = read(observed / "complete.json")
    check(observed, done["files"])
    manifest = read(observed / "manifest.json")
    if (
        manifest["parent_complete_sha256"] != sha(base / "runtime/complete.json")
        or manifest["parent_run_id"] != info["run_id"]
        or manifest["n"] != len(cases)
        or manifest["observer_sha256"] != sha(Path(__file__).with_name("observe.py"))
        or manifest["arms"] != list(ARMS)
        or manifest["token_budget"] != LIMIT
        or done["exact_prefills"] != 2 * len(cases)
        or any(manifest[k] != info[k] for k in ("choice_ids", "eos_token_ids"))
    ):
        raise ValueError("branch provenance mismatch")
    second = np.load(observed / "second.npy", mmap_mode="r", allow_pickle=False)
    if second.shape != (len(cases), 2, first.shape[1]) or second.dtype != np.float32:
        raise ValueError("incomplete second logits")
    obs = load_rows(observed / "observations.jsonl")
    check(base / "offline", plan["sealed"])
    labels = load_rows(base / "offline/labels.jsonl")
    index = {r["case_id"]: r for r in labels}
    if len(labels) != len(index) or len(index) != len(cases):
        raise ValueError("duplicate or missing labels")
    records = []
    for i, (case, trace, arm) in enumerate(zip(cases, traces, obs, strict=True)):
        if (
            arm["index"] != i
            or arm["case_id"] != case["case_id"]
            or arm["prefix_id"] != trace["prefix_id"]
        ):
            raise ValueError(f"misaligned branch {i}")
        records.append(
            case_axes(info, index.pop(case["case_id"]), case, trace, arm, first[i], second[i])
        )
    if sum(r["first_token"] in ARMS for r in records) != done["matched_natural"]:
        raise ValueError("invalid replay counts")
    with np.load(base / "runtime/tasks.npz", allow_pickle=False) as arrays:
        features = {k: arrays[k] for k in POINTS}
        if not np.allclose(arrays["score"], [t["score_pre"] for t in traces], rtol=1e-8):
            raise ValueError("misaligned bridge scores")
    return (
        records,
        features,
        dict(
            parent_run_id=info["run_id"],
            profile=plan["profile"],
            pretrained=info["pretrained"],
            stage=manifest["stage"],
            seed=SEED,
            observation=done,
            observed_sha256=sha(observed / "complete.json"),
        ),
    )


def analyze(base, observed, out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    try:
        records, features, summary = collect(base, observed)
        matched, pairs = summarize_pairs(records, seed=SEED)
        preds, readouts = fit_readouts(features, records, seed=SEED)
        summary.update(
            behavior=aggregate(records),
            factorial=factorial(records),
            pairs=pairs,
            readouts=readouts,
            geometry=geometry(features, records, rank=8, seed=SEED),
        )
        rows(out / "cases.jsonl", records)
        rows(out / "pairs.jsonl", matched)
        rows(out / "predictions.jsonl", preds)
        with (out / "evaluation.csv").open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(r for r in records if r["split"] == "eval")
        write(out / "summary.json", summary)
        write(
            out / "complete.json",
            dict(
                sources={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                files={p.name: sha(p) for p in sorted(out.iterdir())},
                elapsed_s=perf_counter() - start,
            ),
        )
    except Exception as exc:
        write(out / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "observed", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    analyze(args.base, args.observed, args.out)
