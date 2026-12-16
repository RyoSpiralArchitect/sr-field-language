"""Offline linear prediction of generator behavior, independent of the gold answers.

d measures A vs B, f measures A/B vs other starts, and stop_mean averages
next-token EOS log odds after *both* forced prefixes. Auxiliary g measures the
greedy start margin and stop_diff is half the A minus B stopping contrast.
Fit independent pooled ridge heads (MSE + lambda * squared L2) with a free
intercept. Standardize columns on train and normalize blocks by sqrt(width).
The joint kernel gives h and e equal weight. The negative control permutes
e by a single random cycle within each task and split, preserving dimensions.

Select each lambda on validation MSE (stronger wins exact ties), without refit.
Test R² uses the pooled training mean even within task slices. Sign agreement
treats zero as a separate sign. Percentile intervals resample test families,
paired across models, conditional on fitted weights and one fixed permutation.
These are predictive comparisons, not evidence of independent causal axes.
"""

from collections import defaultdict

import numpy as np

from ..diagnostics import _metrics, _weights

AXES = ("d", "f", "g", "stop_mean", "stop_diff")
POINTS = ("e", "m", "z_F", "h", "z_G", "r")
GRID = (1.0, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6)
BOOTSTRAP = 500


def _order(records):
    ids, owners = set(), {}
    splits = {"train": [], "val": [], "test": []}
    for i, row in enumerate(records):
        key, family, split = row["case_id"], row["template_family_id"], row["split"]
        if key in ids:
            raise ValueError("Duplicate case_id")
        ids.add(key)
        if owners.setdefault(family, split) != split:
            raise ValueError("Template family crosses splits")
        if split != "eval":
            if split not in splits:
                raise ValueError("Unknown split")
            splits[split].append(i)
    if not all(splits.values()):
        raise ValueError("Readouts require train, val and test")
    order = [
        i for part in splits.values() for i in sorted(part, key=lambda i: records[i]["case_id"])
    ]
    return order, {key: len(part) for key, part in splits.items()}


def _donors(rows, rng):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["split"], row["task"]].append(i)
    donors = np.arange(len(rows))
    for indices in groups.values():
        if len(indices) < 2:
            return None
        cycle = rng.permutation(indices)
        donors[cycle] = np.roll(cycle, 1)
    return donors


def _kernel(raw, n, order, a):
    x = np.asarray(raw)
    if x.ndim != 2 or len(x) != n or not x.shape[1]:
        raise ValueError("Expected aligned nonempty feature matrix")
    x = np.asarray(x[order], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    train = x[:a]
    scale = train.std(axis=0)
    scale[np.ptp(train, axis=0) == 0] = np.inf
    x = (x - train.mean(axis=0)) / scale
    return x.dot(x[:a].T) / x.shape[1]


def _fit(kernel, y, mu, a, b):
    # One train Gram eigensystem for the full grid and all target columns.
    values, u = np.linalg.eigh(kernel[:a])
    values = np.maximum(values, 0)[:, None]
    left = kernel[a:].dot(u)
    right = u.T.dot(y[:a] - mu)
    grid = np.stack([mu + left.dot(right / (values + a * lam)) for lam in GRID])
    loss = np.square(grid[:, : b - a] - y[a:b]).mean(axis=1)
    if not np.isfinite(loss).all() or not np.isfinite(grid).all():
        raise ValueError("Nonfinite readout")
    best = loss.argmin(axis=0)
    cols = np.arange(len(AXES))
    return grid[best, b - a :, cols].T, np.asarray(GRID)[best], loss[best, cols]


def _scores(weights, y, pred, mu):
    denom = weights.dot((y - mu) ** 2)
    err = weights.dot((y - pred) ** 2)
    return {
        "r2": 1 - np.divide(err, denom, out=np.full_like(err, np.nan), where=denom > 0),
        "sign_accuracy": weights.dot(np.sign(y) == np.sign(pred)) / weights.sum(axis=1),
    }


def fit_readouts(features, records, seed=20261216):
    """Return test-only case/model predictions and a JSON-safe aggregate report."""
    order, counts = _order(records)
    rows = [records[i] for i in order]
    a = counts["train"]
    b = a + counts["val"]
    y = np.array([[r["d"], r["f"], r["g"], r["stop_A"], r["stop_B"]] for r in rows], dtype=float)
    y[:, 3:] = y[:, 3:].dot([[0.5, 0.5], [0.5, -0.5]])
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite behavior")
    mu = y[:a].mean(axis=0)
    control, sampling = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    donors = _donors(rows, control)
    kernels = {k: _kernel(features[k], len(records), order, a) for k in POINTS}
    kernels["h+e"] = (kernels["h"] + kernels["e"]) / 2
    if donors is not None:
        kernels["h+e_mispaired"] = (kernels["h"] + kernels["e"][np.ix_(donors, donors[:a])]) / 2

    tasks = np.array([r["task"] for r in rows[b:]])
    families = np.array([r["template_family_id"] for r in rows[b:]])
    weights = _weights(families, sampling, BOOTSTRAP)
    groups = {}
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task
        groups[task] = mask, _weights(families[mask], sampling, BOOTSTRAP)
    summary = {
        "n": counts,
        "seed": seed,
        "lambda_grid": list(GRID),
        "bootstrap": BOOTSTRAP,
        "test_families": len(set(families)),
        "train_mean": dict(zip(AXES, mu.tolist())),
        "control": "within_task_split_cycle" if donors is not None else "unavailable_singleton",
        "models": {},
        "paired_differences": {},
    }
    predictions, samples = [], {}
    for name, kernel in kernels.items():
        pred, strength, mse = _fit(kernel, y, mu, a, b)
        samples[name] = {}
        axes = {}
        summary["models"][name] = {"axes": axes}
        for i, row in enumerate(rows[b:]):
            item = {k: row[k] for k in ("case_id", "template_family_id", "task", "split")}
            item.update(
                model=name,
                observed=dict(zip(AXES, y[b + i].tolist())),
                predicted=dict(zip(AXES, pred[i].tolist())),
            )
            if name == "h+e_mispaired":
                item["donor_id"] = rows[donors[b + i]]["case_id"]
            predictions.append(item)
        for j, axis in enumerate(AXES):
            actual, estimate = y[b:, j], pred[:, j]
            overall = _scores(weights, actual, estimate, mu[j])
            samples[name][axis] = overall
            axes[axis] = {
                "lambda": float(strength[j]),
                "val_mse": float(mse[j]),
                **_metrics(**overall),
                "by_task": {
                    task: {
                        "n": int(mask.sum()),
                        "test_families": len(set(families[mask])),
                        **_metrics(**_scores(w, actual[mask], estimate[mask], mu[j])),
                    }
                    for task, (mask, w) in groups.items()
                },
            }
    for ref in ("h", "h+e_mispaired"):
        if ref in samples:
            summary["paired_differences"]["h+e_minus_" + ref] = {
                axis: _metrics(**{k: v - samples[ref][axis][k] for k, v in scores.items()})
                for axis, scores in samples["h+e"].items()
            }
    return predictions, summary
