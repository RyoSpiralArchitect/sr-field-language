"""Offline v0.1b analysis. Keep natural behavior and forced branches distinct."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, log_expit

from ..axes.analyze import contrast
from ..field import Field, digest
from ..files import check, read, sha, write, load_rows, rows, CONTRACT
from .design import ALPHABETS, COUNT, SEED, TASKS, design
from .prepare import generate
from .effects import effects


def outcome(trace, letters, target):
    if trace["finish_reason"] == "length":
        return "length"
    if trace["finish_reason"] != "eos":
        raise ValueError("unexpected finish")
    word = trace["output_text"].strip()
    if word not in tuple(letters):
        return "invalid_eos"
    return "correct" if word == target else "wrong_choice"


def verify_trace(trace, start, eos):
    ids = trace["generated_ids"]
    limit = CONTRACT["closed_max_new_tokens"]
    if (
        len(ids) > limit
        or set(eos).intersection(ids)
        or (ids and ids[0] != start)
        or (not ids and start not in eos)
        or (len(ids) == limit) != (trace["finish_reason"] == "length")
        or trace["finish_reason"] not in ("eos", "length")
    ):
        raise ValueError("trace inconsistent with first token or EOS budget")


def opened(root, *, protocol=design, cohort=generate):
    expected = protocol()
    count = expected["n"]
    plan = read(root / "plan.json")
    rt = root / "runtime"
    done = read(rt / "complete.json")
    check(rt, done["files"])
    manifest = read(rt / "manifest.json")
    info = manifest["model"]
    tokens = manifest["tokens"]
    if (
        expected != plan["design"]
        or manifest["plan_sha256"] != sha(root / "plan.json")
        or done["run_id"] != manifest["run_id"]
        or done["run_id"] != digest([plan, info, tokens])
        or done["exact_prefills"] != 2 * count
        or manifest["hidden_edits"]
        or manifest["arm_order"] != "alphabetical"
        or not info["pretrained"]
    ):
        raise ValueError("manifest mismatch")
    check(root / "inputs", plan["inputs"])
    check(root / "offline", plan["sealed"])
    prompts = load_rows(root / "inputs/tasks.jsonl")
    labels = load_rows(root / "offline/labels.jsonl")
    cases, keys = cohort()
    if list(cases) != prompts or list(keys) != labels:
        raise ValueError("sealed design mismatch")
    recs = load_rows(rt / "records.jsonl")
    arrays = []
    for name, shape in (("first", (count,)), ("second", (count, 2))):
        x = np.load(rt / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if x.shape != shape + (info["generator_vocab"],) or x.dtype != np.float32:
            raise ValueError("logit array mismatch")
        arrays.append(x)
    return manifest, done, zip(prompts, labels, recs, *arrays, strict=True)


def classify_text(prompt, trace, letter):
    if letter == "other":
        return "other_start"
    words = trace["output_text"]
    lines = prompt.splitlines()
    own, other = sorted(lines[2:4], key=lambda t: t[0] != letter)
    if words.strip() == letter and trace["finish_reason"] == "eos":
        return "letter"
    if words.startswith(own):
        return "option"
    if words.startswith(letter + ". " + other[3:]):
        return "conflict"
    if len(words) > 1 and lines[-1].startswith(words):
        return "instruction"
    return "other_continuation"


def case_axes(index, manifest, case, key, rec, first, second):
    view = Field.from_case(case).observe()
    tokens = manifest["tokens"]
    eos = manifest["model"]["eos_token_ids"]
    letters = key["alphabet"]
    if (
        rec["case_id"] != key["case_id"]
        or case["case_id"] != key["case_id"]
        or rec["prefix_id"] != view.prefix_id
        or rec["state_rev"] != view.state_rev
        or rec["index"] != index
        or set(rec["arms"]) != set(letters)
    ):
        raise ValueError(f"lineage mismatch {index}")
    ids = [tokens[c] for c in letters]
    f, g, top = contrast(first, ids)
    d = float(first[ids[0]]) - float(first[ids[1]])
    raw = next((k for k, v in tokens.items() if v == top), "other")
    start = raw if raw in tuple(letters) else "other"
    natural = rec["natural"]
    verify_trace(natural, top, eos)
    prompt = case["messages"][0]["content"]
    row = dict(
        **key,
        prompt=prompt,
        prefix_id=view.prefix_id,
        index=index,
        first_id=top,
        first_token=start,
        first_ABCD=raw,
        d=d,
        d_gold=d if key["target"] == letters[0] else -d,
        f=f,
        g=g,
        q=float(expit(f)),
        **natural,
        outcome=outcome(natural, letters, key["target"]),
        continuation=classify_text(prompt, natural, start),
    )
    arms = []
    for j, c in enumerate(letters):
        arm = rec["arms"][c]
        verify_trace(arm, tokens[c], eos)
        stop, end, best = contrast(second[j], eos)
        immediate = best in eos
        generated = arm["generated_ids"]
        if (
            (len(generated) == 1) != immediate
            or (not immediate and generated[1] != best)
            or (start == c and natural != arm)
        ):
            raise ValueError(f"invalid continuation at {index}/{c}")
        arms.append(
            dict(
                task=key["task"],
                item_id=key["item_id"],
                case_id=key["case_id"],
                alphabet=letters,
                wording=key["wording"],
                letter=c,
                row=key["display"].index(c) + 1,
                mention=None
                if key["mention_order"] == "none"
                else key["mention_order"].index(c) + 1,
                is_gold=c == key["target"],
                natural_start=c == start,
                stop=stop,
                end=end,
                immediate=immediate,
                p_eos=float(expit(stop)),
                next_id=best,
                continuation=classify_text(prompt, arm, c),
                **arm,
            )
        )
        for name in (
            "immediate",
            "p_eos",
            "stop",
            "end",
            "output_text",
            "finish_reason",
            "next_id",
        ):
            row[f"{name}_{j + 1}"] = arms[-1][name]
    row["d_completed"] = float(d + log_expit(arms[0]["stop"]) - log_expit(arms[1]["stop"]))
    return row, arms


def behavior(records):
    """Within the same prompt, compare canonical letter 2 to letter 1."""
    n = len(records)
    outcomes = Counter(r["outcome"] for r in records)
    immediate = Counter((r["immediate_1"], r["immediate_2"]) for r in records)
    natural = [r for r in records if r["first_token"] != "other"]
    invalid = ["invalid_eos", "length"]
    return dict(
        n=n,
        first=dict(Counter(r["first_ABCD"] for r in records)),
        natural_start=len(natural),
        natural_invalid_after_start=sum(r["outcome"] in invalid for r in natural),
        continuation=dict(Counter(r["continuation"] for r in records)),
        preferred_correct=sum(r["d_gold"] > 0 for r in records),
        d_ties=sum(r["d"] == 0 for r in records),
        g_ties=sum(r["g"] == 0 for r in records),
        q_mean=float(np.mean([r["q"] for r in records])),
        valid=outcomes["correct"] + outcomes["wrong_choice"],
        **{k: outcomes[k] for k in ("correct", "wrong_choice", *invalid)},
        first_only=immediate[True, False],
        second_only=immediate[False, True],
        both=immediate[True, True],
        neither=immediate[False, False],
        stops=[sum(r[f"immediate_{j}"] for r in records) for j in (1, 2)],
        end_ties=sum(r[f"end_{j}"] == 0 for r in records for j in (1, 2)),
        gap={
            metric: float(np.mean([r[metric + "_2"] - r[metric + "_1"] for r in records]))
            for metric in ("immediate", "p_eos", "stop")
        },
    )


def arrangements(records):
    result = {}
    for task in ("all", *TASKS):
        result[task] = {}
        for alphabet in ALPHABETS:
            sample = [
                r
                for r in records
                if r["alphabet"] == alphabet and (task == "all" or r["task"] == task)
            ]
            cells = {"all": behavior(sample)}
            for display in (alphabet, alphabet[::-1]):
                for order in (alphabet, alphabet[::-1]):
                    cell = [
                        r for r in sample if r["display"] == display and r["mention_order"] == order
                    ]
                    cells[display + "_" + order] = behavior(cell)
                    for w in ("short", "long"):
                        cells[display + "_" + order + "_" + w] = behavior(
                            [r for r in cell if r["wording"] == w]
                        )
            result[task][alphabet] = cells
    return result


def verify_contrasts(stats, contrasts):
    # A second computation uses only within-prompt differences with +/-1 order signs.
    for task in stats:
        for alt, cells in stats[task].items():
            for metric in ("immediate", "p_eos", "stop"):
                y = np.array(
                    [
                        cells[d + "_" + m]["gap"][metric]
                        for d in (alt, alt[::-1])
                        for m in (alt, alt[::-1])
                    ]
                )
                for name, sign in [
                    ("letter", [1, 1, 1, 1]),
                    ("row", [1, 1, -1, -1]),
                    ("mention", [1, -1, 1, -1]),
                ]:
                    expected = contrasts[task][alt]["main"][name][metric]["difference"]
                    if not np.isclose(y @ sign / 4, expected, rtol=0, atol=1e-10):
                        raise ValueError(f"contrast mismatch {task}/{alt}/{name}/{metric}")


def analyze(root, out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    try:
        manifest, done, stream = opened(root)
        records, arms = [], []
        for i, parts in enumerate(stream):
            row, both = case_axes(i, manifest, *parts)
            records.append(row)
            arms.extend(both)
        if (
            len(arms) != COUNT * 2
            or sum(a["natural_start"] for a in arms) != done["matched_natural"]
        ):
            raise ValueError("incomplete branches")
        stats = arrangements(records)
        contrasts = effects(arms, SEED)
        verify_contrasts(stats, contrasts)
        summary = dict(
            stage="v0.1b",
            run_id=manifest["run_id"],
            runtime_sha256=sha(root / "runtime/complete.json"),
            effects=contrasts,
            arrangements=stats,
            observations=done,
        )
        for name, values in (("cases", records), ("branches", arms)):
            rows(out / f"{name}.jsonl", values)
            with (out / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
        write(out / "summary.json", summary)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.root, args.out)
