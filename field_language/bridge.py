"""FP64 alignment and offline pair diagnostics. Rows are observations."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .files import CONTRACT

RIDGES = tuple(sorted(CONTRACT["ridge"]))
GAMMA = CONTRACT["gamma"]
# A resolution convention for FP32 forward passes, not an error bound.
RESOLUTION = 8 * float(np.finfo(np.float32).eps)


def _inputs(e, h, widths=None):
    e, h = np.asarray(e, dtype=np.float64), np.asarray(h, dtype=np.float64)
    if e.ndim != 2 or h.ndim != 2 or not e.size or not h.size or len(e) != len(h):
        raise ValueError("expected paired nonempty matrices (e, h)")
    if widths and widths != (e.shape[1], h.shape[1]):
        raise ValueError("observation widths differ from training")
    if not (np.isfinite(e).all() and np.isfinite(h).all()):
        raise ValueError("nonfinite_observation")
    return e, h


def _product(left, right):
    # Check the FP64 product directly. On Apple Accelerate, even finite
    # matmul results can trigger spurious floating-point status warnings.
    result = np.dot(left, right)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite_product")
    return result


def _mean_energy(x):
    """Mean squared *row norm*, without dividing by feature dimension."""
    return float(np.mean(np.sum(x * x, axis=1)))


def _scores(r, mu_r, chol):
    whitened = np.linalg.solve(chol, (r - mu_r).T)
    scores = np.sum(whitened**2, axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite_score")
    return scores


@dataclass(frozen=True)
class Bridge:
    W: np.ndarray
    U: np.ndarray
    mu_e: np.ndarray
    mu_h: np.ndarray
    mu_r: np.ndarray
    chol: np.ndarray
    report: dict

    @property
    def threshold(self) -> float:
        return self.report["threshold"]

    def transform(self, e, h) -> dict[str, np.ndarray]:
        e, h = _inputs(e, h, (self.mu_e.size, self.mu_h.size))
        m = _product(e - self.mu_e, self.W.T)
        z_f, z_g = _product(m, self.U), _product(h - self.mu_h, self.U)
        r = z_f - z_g
        return dict(e=e, m=m, z_F=z_f, h=h, z_G=z_g, r=r, score=_scores(r, self.mu_r, self.chol))

    def save(self, path) -> None:
        with Path(path).open("wb") as f:
            np.savez(
                f,
                W=self.W,
                U=self.U,
                mu_e=self.mu_e,
                mu_h=self.mu_h,
                mu_r=self.mu_r,
                chol=self.chol,
                report=json.dumps(self.report, allow_nan=False, sort_keys=True),
            )

    @classmethod
    def load(cls, path) -> Bridge:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                **{k: data[k] for k in ("W", "U", "mu_e", "mu_h", "mu_r", "chol")},
                report=json.loads(data["report"].item()),
            )


def fit(
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    calibration: tuple[np.ndarray, np.ndarray],
    rank: int = 64,
) -> Bridge:
    """Use training means throughout. Neither validation nor calibration is refit."""
    e, h = _inputs(*train)
    widths = (e.shape[1], h.shape[1])
    ev, hv = _inputs(*val, widths)
    ec, hc = _inputs(*calibration, widths)
    if not isinstance(rank, int) or not 1 <= rank <= min(*widths, len(e) - 1):
        raise ValueError(f"insufficient_rank: requested {rank} with widths {widths} n={len(e)}")
    if len(ec) < 2:
        raise ValueError("degenerate_calibration: need at least two observations")

    mu_e, mu_h = e.mean(axis=0), h.mean(axis=0)
    x, y = e - mu_e, h - mu_h
    xv, yv = ev - mu_e, hv - mu_h
    gram, cross = _product(x.T, x) / len(x), _product(x.T, y) / len(x)
    candidates = []
    best = float("inf")
    for ridge in RIDGES:
        w = np.linalg.solve(gram + ridge * np.eye(widths[0]), cross).T
        loss = _mean_energy(yv - _product(xv, w.T))
        if not np.isfinite(loss):
            raise ValueError("nonfinite_alignment")
        candidates.append({"ridge": ridge, "validation_mse": loss})
        if loss <= best:  # Increasing grid breaks exact ties toward stronger ridge.
            W, chosen, best = w, ridge, loss

    left, singular, _ = np.linalg.svd(W, full_matrices=False)
    tolerance = float(np.finfo(np.float64).eps * max(W.shape) * singular[0])
    effective_rank = int(np.count_nonzero(singular > tolerance))
    if effective_rank < rank:
        raise ValueError(f"insufficient_rank: requested {rank}, found {effective_rank}")
    U = left[:, :rank].copy()
    shared = _mean_energy(_product(_product(xv, W.T) - yv, U))
    baseline = _mean_energy(_product(yv, U))

    m = _product(ec - mu_e, W.T)
    z_f, z_g = _product(m, U), _product(hc - mu_h, U)
    r = z_f - z_g
    mu_r = r.mean(axis=0)
    covariance = _product((r - mu_r).T, r - mu_r) / (len(r) - 1)
    variance = float(np.trace(covariance) / rank)
    variance_floor = max(1e-18, RESOLUTION**2 * (_mean_energy(z_f) + _mean_energy(z_g)) / rank)
    if not np.isfinite(variance) or variance <= variance_floor:
        raise ValueError("degenerate_calibration: insufficient residual variation")
    eta = 1e-6 * max(variance, 1e-12)
    shrunk = (1 - GAMMA) * covariance + (GAMMA * variance + eta) * np.eye(rank)
    chol = np.linalg.cholesky(shrunk)
    scores = _scores(r, mu_r, chol)
    report = {
        "dtype": "float64",
        "counts": {"train": len(e), "validation": len(ev), "calibration": len(ec)},
        "ridge": chosen,
        "candidates": candidates,
        "validation_mse": best,
        "validation_mean_mse": _mean_energy(yv),
        "validation_shared_mse": shared,
        "validation_mean_shared_mse": baseline,
        "beats_mean": shared < baseline,
        "rank": rank,
        "effective_rank": effective_rank,
        "rank_tolerance": tolerance,
        "singular_values": singular.tolist(),
        "condition_nonzero": float(singular[0] / singular[effective_rank - 1]),
        "gamma": GAMMA,
        "eta": eta,
        "calibration_variance": variance,
        "variance_floor": variance_floor,
        "resolution": RESOLUTION,
        "threshold": float(np.quantile(scores, CONTRACT["percentile"] / 100, method="linear")),
        "pair_norm_floor": {
            name: float(RESOLUTION * np.sqrt(_mean_energy(a)))
            for name, a in (("e", ec), ("m", m), ("h", hc))
        },
    }
    return Bridge(W, U, mu_e, mu_h, mu_r, chol, report)


def _distribution(values):
    if not values:
        return None
    quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    return dict(
        mean=float(np.mean(values)),
        **dict(zip(("min", "q25", "median", "q75", "max"), quantiles.tolist())),
    )


def _summary(rows):
    summary = {"n_pairs": len(rows)}
    for name in ("e", "h", "m"):
        statuses = [row[f"status_{name}"] for row in rows]
        summary[f"degenerate_{name}"] = statuses.count("degenerate_pair_difference")
        summary[f"unassessed_{name}"] = statuses.count("threshold_unset")
        summary[f"delta_{name}_norm"] = _distribution([row[f"delta_{name}_norm"] for row in rows])
    for name in ("h", "m"):
        valid = [row for row in rows if row[f"rho_{name}"] is not None]
        ratios = [row[f"rho_{name}"] for row in valid]
        energy = [row[f"delta_{name}_norm"] ** 2 for row in valid]
        summary[f"rho_{name}"] = _distribution(ratios)
        summary[f"energy_ratio_{name}"] = (
            float(np.average(ratios, weights=energy)) if valid else None
        )
    summary["delta_r_norm"] = _distribution([row["delta_r_norm"] for row in rows])
    return summary


def pair_diagnostics(bridge: Bridge, features: dict, labels: list[dict]) -> tuple[list[dict], dict]:
    """Join labels offline. Signed differences are larger minus smaller case ID."""
    if any(len(features[k]) != len(labels) for k in ("e", "m", "h", "z_F", "z_G", "r")):
        raise ValueError("feature/label count mismatch")
    if len({label["case_id"] for label in labels}) != len(labels):
        raise ValueError("duplicate case_id")
    pairs = defaultdict(list)
    for i, label in enumerate(labels):
        for kind in ("structure", "paraphrase"):
            pairs[kind, label[f"{kind}_pair_id"]].append(i)

    floors = bridge.report.get("pair_norm_floor", {})
    rows, incomplete = [], 0
    groups = defaultdict(list)
    for (kind, pair_id), indices in sorted(pairs.items()):
        if len(indices) == 1:
            incomplete += 1
            continue
        if len(indices) != 2:
            raise ValueError(f"ambiguous pair {pair_id}")
        i, j = sorted(indices, key=lambda idx: labels[idx]["case_id"])
        a, b = labels[i], labels[j]
        if any(a[key] != b[key] for key in ("split", "task", "template_family_id")):
            raise ValueError(f"pair crosses a split, task or family: {pair_id}")
        if (a["target"] != b["target"]) != (kind == "structure"):
            raise ValueError(f"inconsistent targets for {kind} pair {pair_id}")
        delta = {k: features[k][j] - features[k][i] for k in ("e", "m", "h", "z_F", "z_G", "r")}
        row = {
            "kind": kind,
            "pair_id": pair_id,
            "case_ids": [a["case_id"], b["case_id"]],
            "split": a["split"],
            "task": a["task"],
            "template_family_id": a["template_family_id"],
            "delta_r": delta["r"].tolist(),
        }
        for name, vector in delta.items():
            norm = float(np.linalg.norm(vector))
            row[f"delta_{name}_norm"] = norm
        for name in ("e", "h", "m"):
            floor = floors.get(name)
            if floor is None:
                row[f"status_{name}"] = "threshold_unset"
            elif row[f"delta_{name}_norm"] <= floor:
                row[f"status_{name}"] = "degenerate_pair_difference"
            else:
                row[f"status_{name}"] = "ok"
        for name, z in (("h", "z_G"), ("m", "z_F")):
            row[f"rho_{name}"] = (
                (row[f"delta_{z}_norm"] / row[f"delta_{name}_norm"]) ** 2
                if row[f"status_{name}"] == "ok"
                else None
            )
        rows.append(row)
        groups[a["split"], a["task"], kind].append(row)

    return rows, {
        "n_pairs": len(rows),
        "incomplete_pairs": incomplete,
        "groups": [
            dict(split=split, task=task, kind=kind, **_summary(group))
            for (split, task, kind), group in sorted(groups.items())
        ],
    }
