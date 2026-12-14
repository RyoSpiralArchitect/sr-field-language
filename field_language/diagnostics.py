"""Offline only. No target, probe prediction or score enters the runtime."""

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .files import CONTRACT

POINTS = ("e", "m", "z_F", "h", "z_G")
REGULARIZATION = tuple(CONTRACT["probe_l2"])


def _check(labels, *columns):
    if any(len(c) != len(labels) for c in columns):
        raise ValueError("Misaligned diagnostic inputs")
    ids = set()
    owners = {}
    for row in labels:
        key, family, split = row["case_id"], row["template_family_id"], row["split"]
        if key in ids or row["target"] not in ("A", "B"):
            raise ValueError("Duplicate case_id or invalid target")
        ids.add(key)
        if split not in ("train", "val", "test", "eval"):
            raise ValueError("Unknown split")
        if owners.setdefault(family, split) != split:
            raise ValueError("Template family crosses splits")


def _weights(families, rng, bootstrap):
    """First row is the point estimate. Redraw whole families, paired across models."""
    unique, inverse = np.unique(families, return_inverse=True)
    n = len(unique)
    base = np.ones((1, len(families)))
    if n < 2 or bootstrap == 0:
        return base
    counts = rng.multinomial(n, np.full(n, 1 / n), size=bootstrap)
    return np.vstack([base, counts[:, inverse]])


def _metrics(**samples):
    report = {"ci95": {}, "valid_resamples": {}}
    for name, values in samples.items():
        report[name] = float(values[0]) if np.isfinite(values[0]) else None
        draws = values[1:][np.isfinite(values[1:])]
        report["valid_resamples"][name] = len(draws)
        report["ci95"][name] = (
            np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) >= 2 else None
        )
    return report


def _surface(texts, n_train):
    # Character counts work without a Japanese word segmenter. Never fit on test text.
    vocabulary = sorted(set("".join(texts[:n_train])))
    negatives = ("ない", "なく", "ません", "ぬ", "ず", "否定")
    rows = []
    for text in texts:
        counts = Counter(text)
        rows.append(
            [len(text), *(text.count(w) for w in negatives), *(counts[c] for c in vocabulary)]
        )
    return np.asarray(rows, dtype=np.float64)


def _standardize(x, n_train):
    train = x[:n_train]
    scale = train.std(axis=0)
    scale[np.ptp(train, axis=0) == 0] = 1
    x = (x - train.mean(axis=0)) / scale
    if x.shape[1] > n_train:
        # With L2 the optimum lies in the span of training rows. This orthogonal
        # change of basis retains every training direction, without a rank cutoff.
        q, _ = np.linalg.qr(x[:n_train].T, mode="reduced")
        x = np.dot(x, q)
    return x


def _loss(logits, y):
    return np.logaddexp(0, logits * (1 - 2 * y))


def _fit(x, train_y, val_y):
    a, b = len(train_y), len(train_y) + len(val_y)
    train = x[:a]
    grid = {}
    best = None
    for strength in REGULARIZATION:

        def objective(theta):
            w = theta[:-1]
            logits = train.dot(w) + theta[-1]
            loss = _loss(logits, train_y).mean() + 0.5 * strength * w.dot(w)
            error = (expit(logits) - train_y) / a
            return loss, np.r_[train.T.dot(error) + strength * w, error.sum()]

        result = minimize(
            objective,
            np.zeros(x.shape[1] + 1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if not result.success:
            raise RuntimeError(f"Probe optimization failed: {result.message}")
        theta = result.x
        loss = float(_loss(x[a:b].dot(theta[:-1]) + theta[-1], val_y).mean())
        if not np.isfinite(loss):
            raise ValueError("Nonfinite probe validation loss")
        grid[str(strength)] = loss
        if best is None or (loss, -strength) < best[:2]:
            best = (loss, -strength, theta)
    _, negative_strength, theta = best
    logits = x[b:].dot(theta[:-1]) + theta[-1]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite probe logits")
    return logits, -negative_strength, grid


def _readability(weights, y, logits):
    correct = (logits > 0) == y
    with np.errstate(invalid="ignore"):
        recall = [weights.dot(correct & (y == c)) / weights.dot(y == c) for c in (0, 1)]
    return {
        "balanced_accuracy": (recall[0] + recall[1]) / 2,
        "log_loss": weights.dot(_loss(logits, y)) / weights.sum(axis=1),
    }


def probes(features, labels, texts, seed=42, bootstrap=500):
    """Fit independent A/B readouts per task. Select on val, report only test."""
    matrices = {k: np.asarray(features[k], dtype=np.float64) for k in POINTS}
    _check(labels, texts, *matrices.values())
    if any(x.ndim != 2 or x.shape[1] == 0 for x in matrices.values()):
        raise ValueError("Expected nonempty feature columns")
    finite = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in matrices.values()])
    # Changing the number of confidence-interval draws must never change a fitted probe.
    controls, resampling = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    summary = {
        "seed": seed,
        "bootstrap": bootstrap,
        "objective": "mean logistic loss + lambda/2 * squared L2, unpenalized intercept",
        "permutation": "train labels only, one shuffle per task shared by all points",
        "surface": "train character counts, text length, counts of ない/なく/ません/ぬ/ず/否定",
        "by_task": {},
    }
    predictions = []
    for task in sorted({r["task"] for r in labels if r["split"] != "eval"}):
        indices = {}
        excluded = {}
        for split in ("train", "val", "test"):
            keys = [i for i, r in enumerate(labels) if r["task"] == task and r["split"] == split]
            indices[split] = [i for i in keys if finite[i] and isinstance(texts[i], str)]
            excluded[split] = len(keys) - len(indices[split])
        train, val, test = indices.values()
        report = summary["by_task"][task] = {
            "n": {s: len(ix) for s, ix in indices.items()},
            "excluded": excluded,
            "models": {},
        }
        if not train or not val or not test or len({labels[i]["target"] for i in train}) < 2:
            report["status"] = "insufficient_data"
            continue
        order = train + val + test
        y = np.array([labels[i]["target"] == "B" for i in order], dtype=float)
        train_y, val_y, test_y = np.split(y, [len(train), len(train) + len(val)])
        permuted = controls.permutation(train_y)
        families = [labels[i]["template_family_id"] for i in test]
        report["test_families"] = len(set(families))
        report["status"] = "ok" if len(set(test_y)) == 2 else "single_class_test"
        weights = _weights(families, resampling, bootstrap)
        surface = _surface([texts[i] for i in order], len(train))
        samples = {}
        for point in (*POINTS, "surface"):
            raw = surface if point == "surface" else matrices[point][order]
            x = _standardize(raw, len(train))
            for name, targets in ((point, train_y), (point + "_permuted", permuted)):
                logits, strength, scores = _fit(x, targets, val_y)
                samples[name] = _readability(weights, test_y, logits)
                report["models"][name] = {
                    "dimension": raw.shape[1],
                    "parameters": raw.shape[1] + 1,
                    "lambda": strength,
                    "val_log_losses": scores,
                    **_metrics(**samples[name]),
                }
                for i, logit in zip(test, logits, strict=True):
                    predictions.append(
                        {
                            **labels[i],
                            "model": name,
                            "prediction": "B" if logit > 0 else "A",
                            "probability_B": float(expit(logit)),
                            "logit_B": float(logit),
                        }
                    )
        report["paired_differences"] = {
            f"{a}_minus_{b}": _metrics(**{k: xs - samples[b][k] for k, xs in samples[a].items()})
            for a, b in (("m", "e"), ("z_F", "m"), ("z_G", "h"), *((p, "surface") for p in POINTS))
        }
    return predictions, summary


def _rank_metrics(weights, error, score):
    """Weighted ROC area and average precision with tied scores grouped together."""
    order = np.argsort(-score)
    last = np.r_[score[order][:-1] != score[order][1:], True]
    w = weights[:, order]
    tp = np.cumsum(w * error[order], axis=1)[:, last]
    fp = np.cumsum(w * ~error[order], axis=1)[:, last]
    # A resample containing only one class has no discrimination estimate.
    pos, neg = tp[:, -1], fp[:, -1]
    valid = (pos > 0) & (neg > 0)
    d_tp = np.diff(tp, axis=1, prepend=0)
    d_fp = np.diff(fp, axis=1, prepend=0)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    with np.errstate(invalid="ignore"):
        auc = ((tp - 0.5 * d_tp) * d_fp).sum(axis=1) / (pos * neg)
        ap = (precision * d_tp).sum(axis=1) / pos
    return {"auroc": np.where(valid, auc, np.nan), "auprc": np.where(valid, ap, np.nan)}


def _behavior(rows, rng, bootstrap):
    observed = [r for r in rows if r["correct"] is not None]
    errors = [r for r in observed if not r["correct"]]
    invalid = sum(r["invalid_format"] for r in observed)
    usable = [r for r in observed if r["score"] is not None and r["entropy"] is not None]
    mistake = np.asarray([not r["correct"] for r in usable], dtype=bool)
    families = [r["template_family_id"] for r in usable]
    error_families = len({f for f, bad in zip(families, mistake) if bad})
    reasons = []
    if len(usable) != len(rows):
        reasons.append("incomplete_observations")
    if mistake.sum() < CONTRACT["minimum_errors"]:
        reasons.append(f"fewer_than_{CONTRACT['minimum_errors']}_errors")
    if error_families < 2:
        reasons.append("fewer_than_two_error_families")
    detection = {"n": len(usable), "errors": int(mistake.sum()), "error_families": error_families}
    if len(set(mistake)) < 2:
        reasons.append("single_class")
        detection.update(score=None, entropy=None, score_minus_entropy=None)
    else:
        weights = _weights(families, rng, bootstrap)
        stats = {}
        for k in ("score", "entropy"):
            stats[k] = _rank_metrics(weights, mistake, np.array([r[k] for r in usable]))
            detection[k] = _metrics(**stats[k])
        detection["score_minus_entropy"] = _metrics(
            **{k: values - stats["entropy"][k] for k, values in stats["score"].items()}
        )
    correct = len(observed) - len(errors)
    return {
        "total": len(rows),
        "missing_output": len(rows) - len(observed),
        "correct": correct,
        "incorrect": len(errors),
        "invalid_format": invalid,
        "wrong_choice": len(errors) - invalid,
        "accuracy": correct / len(observed) if observed else None,
        "families": len({r["template_family_id"] for r in rows}),
        "error_families": len({r["template_family_id"] for r in errors}),
        "status": "held" if reasons else "descriptive",
        "hold_reasons": reasons,
        "detection": detection,
    }


def evaluate(labels, outputs, scores, entropy, seed=42, bootstrap=500):
    """Score unforced answers on eval only. An empty string is invalid, None is missing."""
    scores, entropy = np.asarray(scores, dtype=float), np.asarray(entropy, dtype=float)
    _check(labels, outputs, scores, entropy)
    if scores.ndim != 1 or entropy.ndim != 1:
        raise ValueError("Scores and entropy must be one-dimensional")
    records = []
    for i, label in enumerate(labels):
        if label["split"] != "eval":
            continue
        answer = outputs[i].strip() if outputs[i] is not None else None
        records.append(
            {
                **label,
                "output_text": outputs[i],
                "invalid_format": answer is not None and answer not in ("A", "B"),
                "correct": answer == label["target"] if answer is not None else None,
                "score": float(scores[i]) if np.isfinite(scores[i]) else None,
                "entropy": float(entropy[i]) if np.isfinite(entropy[i]) else None,
            }
        )
    rng = np.random.default_rng(seed)
    summary = _behavior(records, rng, bootstrap)
    summary.update(seed=seed, bootstrap=bootstrap, auprc_definition="average_precision")
    summary["by_task"] = {
        task: _behavior([r for r in records if r["task"] == task], rng, bootstrap)
        for task in sorted({r["task"] for r in records})
    }
    return records, summary
