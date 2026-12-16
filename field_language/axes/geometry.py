"""Exploratory offline subspace geometry of structural edits and paraphrases.

Train on uncentered pair differences. Their signs are immaterial. Neither
orthogonality nor held-out energy identifies a semantic or causal mechanism.
"""

from collections import defaultdict

import numpy as np

from ..bridge import RESOLUTION

_KINDS = ("structure", "paraphrase")


def _indices(records):
    groups = defaultdict(list)
    seen, owners = set(), {}
    result = {split: {kind: [] for kind in _KINDS} for split in ("train", "test")}
    for i, row in enumerate(records):
        split = row["split"]
        if split in ("val", "eval"):
            continue
        if split not in result:
            raise ValueError("unknown split")
        if row["case_id"] in seen:
            raise ValueError("duplicate case_id")
        seen.add(row["case_id"])
        family = row["template_family_id"]
        if owners.setdefault(family, split) != split:
            raise ValueError("template family crosses splits")
        for kind in _KINDS:
            groups[kind, row[f"{kind}_pair_id"]].append(i)

    for (kind, _), group in sorted(groups.items()):
        if len(group) != 2:
            raise ValueError(f"expected two members per {kind} pair")
        i, j = sorted(group, key=lambda idx: records[idx]["case_id"])
        a, b = records[i], records[j]
        if any(a[k] != b[k] for k in ("split", "task", "template_family_id")):
            raise ValueError("pair crosses splits, tasks or families")
        result[a["split"]][kind].append((i, j))
    if any(not groups["structure"] for groups in result.values()):
        raise ValueError("need both train and test pairs")
    return result


def _basis(rows, rank, *, residual=False):
    """Do not complete low-rank inputs with arbitrary singular vectors."""
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    # Residuals came from unit vectors, so use their original scale even
    # when subtraction of a shared subspace leaves only round-off.
    tol = np.finfo(float).eps * max(rows.shape) * (1.0 if residual else s[0])
    n = min(rank, int((s > tol).sum()))
    return vt[:n].T


def _energy(delta, bases, rank, floor):
    total = np.sum(delta**2, axis=1)
    keep = total > floor**2
    total = total[keep]
    result = {}
    for name, basis in bases.items():
        stats = dict(
            n_pairs=len(delta), usable=len(total), median=None, mean=None, energy_ratio=None
        )
        if len(total) and basis.shape[1] == rank:
            projected = np.sum(np.dot(delta[keep], basis) ** 2, axis=1)
            fractions = projected / total
            stats.update(
                median=float(np.median(fractions)),
                mean=float(np.mean(fractions)),
                energy_ratio=float(projected.sum() / total.sum()),
            )
        result[name] = stats
    return result


def _space(x, indices, rank, seed):
    dim = x.shape[1]
    if dim < rank:
        raise ValueError("rank exceeds feature dimension")
    train = x[np.ravel(indices["train"]["structure"])]
    floor = RESOLUTION * float(np.sqrt(np.mean(np.sum(train**2, axis=1))))

    def differences(split, kind):
        i, j = np.asarray(indices[split][kind]).T
        d = x[j] - x[i]
        if not np.isfinite(d).all():
            raise ValueError("nonfinite pair difference")
        return d

    bases = {kind: _basis(differences("train", kind), rank) for kind in _KINDS}
    s, p = bases.values()
    angles = overlap = None
    if s.shape[1] == p.shape[1] == rank:
        cosines = np.clip(np.linalg.svd(np.dot(s.T, p), compute_uv=False), 0, 1)
        angles = np.degrees(np.arccos(cosines)).tolist()
        overlap = float(np.mean(cosines**2))
    for first, second in (_KINDS, _KINDS[::-1]):
        a, b = bases[first], bases[second]
        # Preserve the first fit. Project the second fit off its span
        # without mining extra directions from the training data.
        residual = b - np.dot(a, np.dot(a.T, b))
        bases[f"{second}_after_{first}"] = (
            _basis(residual.T, rank, residual=True)
            if a.shape[1] == b.shape[1] == rank
            else np.empty((dim, 0))
        )
    rng = np.random.default_rng([seed, dim, rank])
    bases["random"] = np.linalg.qr(rng.standard_normal((dim, rank)), mode="reduced")[0]
    return dict(
        dimension=dim,
        pair_norm_floor=floor,
        effective_rank={name: basis.shape[1] for name, basis in bases.items()},
        principal_angles_deg=angles,
        overlap=overlap,
        test_energy={
            kind: _energy(differences("test", kind), bases, rank, floor) for kind in _KINDS
        },
    )


def geometry(features, records, rank=8, seed=20261216):
    """Compare two train-fitted spaces, both orders of removal and one Haar control.

    Overlap is the mean squared cosine of principal angles. Report both
    per-pair fractions of squared norm and the ratio of summed energies.
    Test differences at or below RESOLUTION times the training RMS row
    norm and projections below the requested rank yield no estimate.
    """
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    indices = _indices(records)
    spaces = {}
    for name in ("h", "m", "e"):
        x = np.asarray(features[name], dtype=np.float64)
        if x.ndim != 2 or len(x) != len(records):
            raise ValueError("misaligned features")
        spaces[name] = _space(x, indices, rank, seed)
    return dict(
        rank=rank,
        seed=seed,
        n_pairs={k: {kind: len(v[kind]) for kind in _KINDS} for k, v in indices.items()},
        spaces=spaces,
    )
