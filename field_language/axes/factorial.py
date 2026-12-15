"""Offline, balanced 2³ contrasts. The evaluation key only orients and checks the cube."""

from collections import defaultdict

import numpy as np

from .pairs import _LONG, _SHORT, _orient

_TERMS = ("W", "S", "O", "SO", "SW", "OW", "SOW")
_METRICS = ("d", "f", "stop_mean", "stop_diff")


def _cube(rows):
    if len(rows) != 8:
        raise ValueError("expected eight cases per factorial block")
    cells = {}
    for row in rows:
        lines = row["prompt"].splitlines()
        w = 1 if lines[1].endswith(_SHORT) else -1
        o = 1 if lines[2][3:] < lines[3][3:] else -1
        s = o * (1 if row["target"] == "A" else -1)
        cells[s, o, w] = row
    if len(cells) != 8:
        raise ValueError("unbalanced factorial block or inconsistent gold signs")
    design, values = [], []
    for (s, o, w), row in sorted(cells.items()):
        for kind, neighbor in (
            ("structure", (-s, o, w)),
            ("order", (s, -o, w)),
            ("paraphrase", (s, o, -w)),
        ):
            if (s, o, w) < neighbor:
                other = cells[neighbor]
                _orient(kind, [row, other])
                if kind != "order" and row[kind + "_pair_id"] != other[kind + "_pair_id"]:
                    raise ValueError(f"mismatched {kind} pair IDs")
        design.append([1, w, s, o, s * o, s * w, o * w, s * o * w])
        a, b = row["stop_A"], row["stop_B"]
        values.append([row["d"], row["f"], (a + b) / 2, (a - b) / 2])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite factorial input")
    # Subtract a common offset first so even a non-integer constant has exactly zero contrasts.
    values = np.asarray(values, dtype=float)
    coefficients = np.asarray(design).T @ (values - values[0]) / 8
    coefficients[0] += values[0]
    return coefficients


def _summary(blocks):
    coefficients = np.stack(blocks)
    result = {"n_blocks": len(blocks)}
    for name, metric in zip(_METRICS, coefficients.T, strict=True):
        ss = 8 * (metric**2).sum(axis=1)
        within, total = float(ss[1:].sum()), float(ss.sum())
        result[name] = {
            "within_ss": within,
            "constant_share": float(ss[0] / total) if total else None,
            "shares": {
                term: float(ss[i] / within) if within else None for i, term in enumerate(_TERMS, 1)
            },
            "mean_coefficients": {
                term: float(metric[_TERMS.index(term) + 1].mean()) for term in ("W", "SO", "SOW")
            },
        }
    return result


def factorial(records):
    """Pool contrast sums of squares across blocks. W=short+, SO=gold A+."""
    groups = defaultdict(list)
    seen = set()
    for row in records:
        if row["split"] != "eval":
            continue
        lines = row["prompt"].splitlines()
        if len(lines) != 5 or row["case_id"] in seen or row["target"] not in ("A", "B"):
            raise ValueError("invalid or duplicate factorial case")
        seen.add(row["case_id"])
        subject = lines[1].removesuffix(_SHORT).removesuffix(_LONG)
        options = tuple(sorted((lines[2][3:], lines[3][3:])))
        groups[row["task"], row["template_family_id"], subject, options].append(row)
    if not groups:
        raise ValueError("no evaluation cases")
    by_task = defaultdict(list)
    for key, rows in sorted(groups.items()):
        cube = _cube(rows)
        by_task[key[0]].append(cube)
        by_task["all"].append(cube)
    return {task: _summary(blocks) for task, blocks in by_task.items()}
