"""Balanced within-item contrasts for forced-letter stopping.

Plus means the second letter, second option row, second instruction mention,
gold, or short wording. Average over all other crossed factors within the
item before contrasting items. For AB_minus_CD, plus/minus are themselves
paired effects. Immediate and p_eos are on the probability scale, stop in
log odds. Intervals are pointwise percentile intervals, using identical
whole-item resamples across contrasts, alphabets and metrics within each
task. Overall draws pool these same stratified samples by item count.
"""

from collections import defaultdict

import numpy as np

_ALPHABETS = ("AB", "CD")
_TASKS = ("quotation", "correction", "negation", "reference")
_METRICS = ("immediate", "p_eos", "stop")
_DRAWS = 2000


def _cubes(branches):
    """Index the 64 cells by six binary coordinates, last coordinate fastest."""
    items = defaultdict(dict)
    for r in branches:
        task, alphabet, letter = r["task"], r["alphabet"], r["letter"]
        if task not in _TASKS or alphabet not in _ALPHABETS or letter not in tuple(alphabet):
            raise ValueError("Invalid task, alphabet or letter")
        if any(
            isinstance(r[k], (bool, np.bool_)) or r[k] not in (1, 2) for k in ("row", "mention")
        ) or r["wording"] not in ("short", "long"):
            raise ValueError("Invalid row, mention or wording")
        if not all(isinstance(r[k], (bool, np.bool_)) for k in ("is_gold", "immediate")):
            raise ValueError("Expected boolean is_gold and immediate")
        values = np.asarray([r[k] for k in _METRICS], dtype=float)
        if not np.isfinite(values).all() or not 0 <= values[1] <= 1:
            raise ValueError("Invalid stopping metrics")
        key = (
            _ALPHABETS.index(alphabet),
            alphabet.index(letter),
            r["row"] - 1,
            r["mention"] - 1,
            int(r["is_gold"]),
            int(r["wording"] == "short"),
        )
        cells = items[task, r["item_id"]]
        if key in cells:
            raise ValueError("Duplicate position cell")
        cells[key] = values
    if not items or any(len(cells) != 64 for cells in items.values()):
        raise ValueError("Expected a complete 64-cell cube per item")
    groups = defaultdict(list)
    for (task, _), cells in sorted(items.items()):
        groups[task].append([cells[key] for key in sorted(cells)])
    return {task: np.stack(cubes) for task, cubes in groups.items()}


def _summarize(plus, minus, weights):
    delta = plus - minus
    bounds = None
    if weights is not None:
        draws = weights.dot(delta) / len(delta)
        bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    return {
        metric: {
            "plus": float(plus[:, j].mean()),
            "minus": float(minus[:, j].mean()),
            "difference": float(delta[:, j].mean()),
            "ci95": bounds[:, j].tolist() if bounds is not None else None,
        }
        for j, metric in enumerate(_METRICS)
    }


def _report(cubes, weights):
    alphabet, letter, row, mention, gold, wording = np.indices((2,) * 6).reshape(6, 64)
    factors = dict(letter=letter, row=row, mention=mention, gold=gold, wording=wording)
    report = {"n_items": len(cubes), "n_branches": 64 * len(cubes)}
    contrasts = defaultdict(list)

    def paired(mask, factor):
        return tuple(cubes[:, mask & (factor == level)].mean(axis=1) for level in (1, 0))

    for i, labels in enumerate(_ALPHABETS):
        keep = alphabet == i
        main = {}
        for name, factor in factors.items():
            plus, minus = paired(keep, factor)
            main[name] = _summarize(plus, minus, weights)
            contrasts[name].append(plus - minus)
        report[labels] = {
            "main": main,
            "letter_by_position": {
                f"row{r + 1}_mention{m + 1}": _summarize(
                    *paired(keep & (row == r) & (mention == m), letter), weights
                )
                for r in (0, 1)
                for m in (0, 1)
            },
            "row_by_letter": {
                label: _summarize(*paired(keep & (letter == j), row), weights)
                for j, label in enumerate(labels)
            },
            "mention_by_letter": {
                label: _summarize(*paired(keep & (letter == j), mention), weights)
                for j, label in enumerate(labels)
            },
        }
    report["AB_minus_CD"] = {name: _summarize(*arms, weights) for name, arms in contrasts.items()}
    return report


def effects(branches, seed=20261216):
    """Return task and pooled summaries. A singleton stratum makes its CI unavailable."""
    groups = _cubes(branches)
    rng = np.random.default_rng(seed)
    report = {"seed": seed, "bootstrap": _DRAWS}
    draws = []
    for task, cubes in groups.items():
        n = len(cubes)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=_DRAWS) if n > 1 else None
        report[task] = _report(cubes, weights)
        draws.append(weights)
    pooled = np.hstack(draws) if all(w is not None for w in draws) else None
    report["all"] = _report(np.concatenate(list(groups.values())), pooled)
    return report
