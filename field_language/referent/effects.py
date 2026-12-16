"""Matched generic → referent instruction effects on the v0.1b.1 items.

Natural rates include every prompt. Unlisted means a token from the other
tested alphabet. A single unlisted reply requires that exact token and EOS.
Immediate is the equally weighted mean across forced letters. Row gap is
lower minus upper, independent of which letter appears below. Every CI is
pointwise, with the same paired whole-item draws stratified by task. Only
referent minus none is contrasted; the named conditions provide context.
"""

from collections import Counter, defaultdict

import numpy as np

from ..position.design import ALPHABETS, SEED
from ..symbol.effects import _DRAWS, _NATURAL, _cubes, _values

_MODES = ("none", "referent", "forward", "reverse")
_EXTRA = ("unlisted_start", "unlisted_single_eos", "length", "invalid_eos")
_METRICS = (*_NATURAL, *_EXTRA, "upper", "lower", "immediate", "row_gap")
_MATCH = ("task", "item_id", "alphabet", "target", "display", "wording")


def _measures(r):
    # Reuse the same natural metrics and input validation as the symbol analysis.
    natural = _values(r)[-len(_NATURAL) :]
    raw = r["first_ABCD"]
    if raw not in ("A", "B", "C", "D", "other") or r["first_token"] != (
        raw if raw in r["alphabet"] else "other"
    ):
        raise ValueError("Inconsistent start")
    unlisted = raw != "other" and raw not in r["alphabet"]
    single = (
        unlisted
        and r["finish_reason"] == "eos"
        and len(r["generated_ids"]) == 1
        and r["output_text"] == raw
    )
    upper, lower = (int(r[f"immediate_{r['alphabet'].index(c) + 1}"]) for c in r["display"])
    return [
        *natural,
        unlisted,
        single,
        r["outcome"] == "length",
        r["outcome"] == "invalid_eos",
        upper,
        lower,
        (upper + lower) / 2,
        lower - upper,
    ]


def _preference(r):
    return "correct" if r["d_gold"] > 0 else "wrong" if r["d_gold"] < 0 else "tie"


def _moves(groups, state):
    counts = defaultdict(Counter)
    for g in groups:
        counts[state(g["none"])][state(g["referent"])] += 1
    return {k: dict(v) for k, v in counts.items()}


def _report(groups, weights):
    n = len(groups)
    values = np.asarray([[_measures(g[k]) for k in _MODES] for g in groups], dtype=float)
    a, b = ([g[k]["d_gold"] for g in groups] for k in ("none", "referent"))
    flips = np.sign(a) * np.sign(b) < 0
    # In each alphabet there are 2 wordings × 2 displays × 2 targets per item.
    paired = (
        np.column_stack((values[:, 1] - values[:, 0], flips)).reshape(n // 8, 8, -1).mean(axis=1)
    )
    delta = paired.mean(axis=0)
    ci = [None] * len(delta)
    if weights is not None:
        draws = weights.dot(paired) / len(paired)
        ci = np.quantile(draws, (0.025, 0.975), axis=0).T.tolist()
    metrics = {}
    for j, (name, levels) in enumerate(zip(_METRICS, values.mean(axis=0).T, strict=True)):
        metrics[name] = dict(zip(_MODES, levels.tolist(), strict=True))
        metrics[name].update(
            balanced=float((levels[2] + levels[3]) / 2), difference=float(delta[j]), ci95=ci[j]
        )
    counts = {}
    for mode, totals in zip(_MODES, values.sum(axis=0), strict=True):
        counts[mode] = {
            k: int(v)
            for k, v in zip(_METRICS, totals, strict=True)
            if k not in ("q", "immediate", "row_gap")
        }
        counts[mode]["first_ABCD"] = dict(Counter(g[mode]["first_ABCD"] for g in groups))
    return dict(
        n=n,
        n_items=len(paired),
        metrics=metrics,
        counts=counts,
        transitions=dict(
            outcome=_moves(groups, lambda r: r["outcome"]),
            start=_moves(groups, lambda r: r["first_ABCD"]),
            preference=_moves(groups, _preference),
            preference_flips=int(flips.sum()),
            preference_ties=int(sum(x == 0 or y == 0 for x, y in zip(a, b, strict=True))),
            preference_flip_rate=float(delta[-1]),
            preference_flip_ci95=ci[-1],
        ),
    )


def summary(groups):
    """Report each task and their stratified pool. Singleton strata give null intervals."""
    groups = list(groups)
    # Validate the original full 48-case cubes, including both named orders.
    cubes = _cubes([g[k] for g in groups for k in ("none", "forward", "reverse")])
    seen = set()
    grouped = defaultdict(list)
    for g in groups:
        r = g["none"]
        a = r["alphabet"]
        orders = tuple(g[k]["mention_order"] for k in _MODES)
        if orders != ("none", "none", a, a[::-1]):
            raise ValueError("Instruction order mismatch")
        for mode in _MODES:
            row = g[mode]
            if any(row[k] != r[k] for k in _MATCH) or row["case_id"] in seen:
                raise ValueError("Mismatched or duplicate case")
            seen.add(row["case_id"])
        grouped[r["task"], a].append(g)
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "bootstrap": _DRAWS}
    pooled = defaultdict(list)
    draws = []
    for task, cube in cubes.items():
        n = len(cube)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=_DRAWS) if n > 1 else None
        draws.append(weights)
        result[task] = {}
        for a in ALPHABETS:
            sample = sorted(
                grouped[task, a], key=lambda g: (g["none"]["item_id"], g["none"]["case_id"])
            )
            result[task][a] = _report(sample, weights)
            pooled[a].extend(sample)
    weights = np.hstack(draws) if all(w is not None for w in draws) else None
    result["all"] = {a: _report(pooled[a], weights) for a in ALPHABETS}
    return result
