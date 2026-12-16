"""Item-paired analysis of named choices versus the generic symbol instruction.

Within each alphabet, forward names the letters in alphabetical order and
reverse names them in reverse order, independently of display order. Balanced
is their equally weighted mean. Each item contributes equally. Forced effects
are lower minus upper displayed row, second minus first alphabetical letter
and gold minus foil. Natural rates use all prompts in that condition, including
invalid answers. Intervals are pointwise, using the same whole-item draws
within each task across all outcomes, instructions, alphabets and contrasts.
"""

from collections import defaultdict

import numpy as np

_TASKS = ("quotation", "correction", "negation", "reference")
_ALPHABETS = ("AB", "CD")
_FORCED = ("immediate", "p_eos", "stop")
_NATURAL = ("preferred_correct", "q", "starts", "valid", "correct", "wrong_choice")
_ESTIMATES = (
    "none",
    "forward",
    "reverse",
    "balanced",
    "none_minus_forward",
    "none_minus_reverse",
    "none_minus_balanced",
)
_DRAWS = 2000


def _values(r):
    outcome = r["outcome"]
    if outcome not in ("correct", "wrong_choice", "invalid_eos", "length"):
        raise ValueError("Invalid natural outcome")
    if r["first_token"] not in (*r["alphabet"], "other"):
        raise ValueError("Invalid natural start")
    if not all(isinstance(r[f"immediate_{i}"], (bool, np.bool_)) for i in (1, 2)):
        raise ValueError("Expected boolean immediate stops")
    if not all(0 <= r[k] <= 1 for k in ("p_eos_1", "p_eos_2", "q")) or not all(
        np.isfinite(r[k]) for k in ("stop_1", "stop_2", "d_gold")
    ):
        raise ValueError("Invalid probability or logit")
    return [
        *(r[f"{name}_{i}"] for i in (1, 2) for name in _FORCED),
        r["d_gold"] > 0,
        r["q"],
        r["first_token"] != "other",
        outcome in ("correct", "wrong_choice"),
        outcome == "correct",
        outcome == "wrong_choice",
    ]


def _cubes(records):
    items = defaultdict(dict)
    seen = set()
    for r in records:
        a = r["alphabet"]
        if a not in _ALPHABETS or r["task"] not in _TASKS:
            raise ValueError("Invalid alphabet or task")
        if r["case_id"] in seen:
            raise ValueError("Duplicate case_id")
        seen.add(r["case_id"])
        # Explicit coordinates keep alphabetical arm identity independent of display.
        key = (
            _ALPHABETS.index(a),
            ("none", a, a[::-1]).index(r["mention_order"]),
            (a, a[::-1]).index(r["display"]),
            tuple(a).index(r["target"]),
            ("short", "long").index(r["wording"]),
        )
        cells = items[r["task"], r["item_id"]]
        if key in cells:
            raise ValueError("Duplicate symbol cell")
        cells[key] = _values(r)
    if not items or any(len(cells) != 48 for cells in items.values()):
        raise ValueError("Expected 48 cases per item")
    groups = defaultdict(list)
    for (task, _), cells in sorted(items.items()):
        groups[task].append([cells[k] for k in sorted(cells)])
    return {
        task: np.asarray(cubes, dtype=float).reshape(len(cubes), 2, 3, 2, 2, 2, -1)
        for task, cubes in groups.items()
    }


def _measures(cubes):
    # Average wordings. Axes left: item, alphabet, instruction, display, target, measure.
    values = cubes.mean(axis=5)
    first, second = values[..., :3], values[..., 3:6]
    delta = second - first
    # In forward display the second letter is lower. With target 2 it is gold.
    row = (delta[..., 0, :, :] - delta[..., 1, :, :]).mean(axis=-2) / 2
    gold = (delta[..., 1, :] - delta[..., 0, :]).mean(axis=-2) / 2
    letter = delta.mean(axis=(-3, -2))
    average = (first + second).mean(axis=(-3, -2)) / 2
    row_first = (first[..., 1, :, 0] - first[..., 0, :, 0]).mean(axis=-1)
    row_second = (second[..., 0, :, 0] - second[..., 1, :, 0]).mean(axis=-1)
    natural = values[..., 6:].mean(axis=(-3, -2))
    return np.concatenate(
        (average, row, letter, gold, row_first[..., None], row_second[..., None], natural), axis=-1
    )


def _contrasts(measures):
    none, forward, reverse = np.moveaxis(measures, -2, 0)
    balanced = (forward + reverse) / 2
    return np.stack(
        (none, forward, reverse, balanced, none - forward, none - reverse, none - balanced),
        axis=-1,
    )


def _report(measures, weights):
    n = len(measures)
    estimates = _contrasts(measures.mean(axis=0))
    bounds = None
    if weights is not None:
        draws = weights.dot(measures.reshape(n, -1)).reshape(-1, *measures.shape[1:]) / n
        bounds = np.quantile(_contrasts(draws), (0.025, 0.975), axis=0)
    report = {"n_items": n, "n_cases": n * 48}
    for i, alphabet in enumerate(_ALPHABETS):
        leaves = []
        for j, values in enumerate(estimates[i]):
            leaf = dict(zip(_ESTIMATES, values.tolist(), strict=True))
            leaf["ci95"] = dict.fromkeys(_ESTIMATES)
            if bounds is not None:
                leaf["ci95"] = dict(zip(_ESTIMATES, bounds[:, i, j].T.tolist(), strict=True))
            leaves.append(leaf)
        report[alphabet] = {
            "forced": {
                key: dict(zip(_FORCED, leaves[3 * k : 3 * k + 3], strict=True))
                for k, key in enumerate(("mean", "row", "letter", "gold"))
            },
            "row_by_letter": dict(zip(alphabet, leaves[12:14], strict=True)),
            "natural": dict(zip(_NATURAL, leaves[14:], strict=True)),
        }
    return report


def effects(records, seed=20261216):
    """Report each task and their stratified pool. Singleton strata give null intervals."""
    groups = _cubes(records)
    rng = np.random.default_rng(seed)
    report = {"seed": seed, "bootstrap": _DRAWS}
    pooled, draws = [], []
    for task, cubes in groups.items():
        n = len(cubes)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=_DRAWS) if n > 1 else None
        measures = _measures(cubes)
        report[task] = _report(measures, weights)
        pooled.append(measures)
        draws.append(weights)
    weights = np.hstack(draws) if all(w is not None for w in draws) else None
    report["all"] = _report(np.concatenate(pooled), weights)
    return report
