"""Offline evaluation of the three matched contrasts on the same pilot cases.

Differences are short minus long for paraphrases, target A minus target B
otherwise. Only the offline order contrast uses the target to orient the
content component. EOS margins of zero do not determine greedy termination.
"""

from collections import Counter, defaultdict
import math

import numpy as np
from scipy.special import expit

_SHORT, _LONG = "はどちらですか。", "として当てはまるものを選んでください。"
_CONTINUOUS = ("d", "f", "g", "stop_A", "stop_B", "stop_mean", "end_A", "end_B")
_DECISIONS = ("d", "g", "end_A", "end_B")
_DRAWS = 2000


def _values(row):
    vals = {k: float(row[k]) for k in _CONTINUOUS if k != "stop_mean"}
    if not all(map(math.isfinite, vals.values())):
        raise ValueError("nonfinite axis")
    if row["target"] not in ("A", "B") or row["first_token"] not in ("A", "B", "other"):
        raise ValueError("unknown target or first token")
    if row["outcome"] not in ("correct", "wrong_choice", "invalid_eos", "length"):
        raise ValueError("unknown outcome")
    vals["stop_mean"] = (vals["stop_A"] + vals["stop_B"]) / 2
    for c in "AB":
        margin = vals[f"end_{c}"]
        vals[f"eos_{c}"] = float(margin > 0) if margin else np.nan
        vals[f"p_eos_{c}"] = float(expit(vals[f"stop_{c}"]))
    vals["eos_mean"] = (vals["eos_A"] + vals["eos_B"]) / 2
    vals["d_gold"] = vals["d"] * (1 if row["target"] == "A" else -1)
    vals["choice_aligned"] = float(vals["d_gold"] > 0) if vals["d"] else np.nan
    vals["valid"] = int(row["outcome"] in ("correct", "wrong_choice"))
    vals["correct"] = int(row["outcome"] == "correct")
    vals["ab_start"] = int(row["first_token"] != "other")
    return vals


def _orient(kind, members):
    if len(members) != 2:
        raise ValueError(f"{kind} needs exactly two cases per pair")
    if kind == "paraphrase":
        members = sorted(members, key=lambda r: not r["prompt"].splitlines()[1].endswith(_SHORT))
    else:
        members = sorted(members, key=lambda r: r["target"])
    left, right = members
    if any(left[k] != right[k] for k in ("task", "template_family_id")):
        raise ValueError("pair crossed template families")
    x, y = (r["prompt"].splitlines() for r in members)
    if kind == "paraphrase":
        valid = (
            left["target"] == right["target"]
            and x[0] == y[0]
            and x[2:] == y[2:]
            and x[1].endswith(_SHORT)
            and y[1].endswith(_LONG)
            and x[1].removesuffix(_SHORT) == y[1].removesuffix(_LONG)
        )
    elif kind == "structure":
        valid = (
            left["target"] != right["target"]
            and x[1:] == y[1:]
            and x[0] != y[0]
            and Counter(x[0]) == Counter(y[0])
        )
    else:
        valid = (
            left["target"] != right["target"]
            and x[:2] == y[:2]
            and x[4:] == y[4:]
            and x[2][3:] == y[3][3:]
            and x[3][3:] == y[2][3:]
            and x[2][3:] != y[2][3:]
        )
    if not valid:
        raise ValueError(f"inconsistent {kind} pair")
    return left, right


def _pair(kind, members):
    left, right = _orient(kind, members)
    x, y = _values(left), _values(right)
    both = bool(x["ab_start"] and y["ab_start"])
    same = both and left["first_token"] == right["first_token"]
    row = dict(
        kind=kind,
        task=left["task"],
        template_family_id=left["template_family_id"],
        case_ids=[left["case_id"], right["case_id"]],
        delta={k: x[k] - y[k] for k in _CONTINUOUS},
        flips={k: (x[k] > 0) != (y[k] > 0) if x[k] and y[k] else None for k in _DECISIONS},
        both_AB=both,
        same_AB=same,
        changes_start=x["ab_start"] != y["ab_start"],
        changes_validity=x["valid"] != y["valid"],
    )
    row["same_token_eos_flip"] = row["flips"]["end_" + left["first_token"]] if same else None
    if kind == "order":
        row.update(
            content=(x["d"] - y["d"]) / 2,
            bias=(x["d"] + y["d"]) / 2,
            both_right=x["d"] > 0 > y["d"],
            both_wrong=x["d"] < 0 < y["d"],
            prefers_A_both=min(x["d"], y["d"]) > 0,
            prefers_B_both=max(x["d"], y["d"]) < 0,
        )
    if kind == "paraphrase":
        for name, values in (("short", x), ("long", y)):
            row[name] = {k: v if math.isfinite(v) else None for k, v in values.items()}
    return row


def _effects(rows, seed):
    """Pairwise complete means. Resample whole families within task, shared by all metrics."""
    names = list(rows[0]["short"])
    x, y = (
        np.array([[r[side][k] for k in names] for r in rows], dtype=float)
        for side in ("short", "long")
    )
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(keep, x, 0), np.where(keep, y, 0)
    families = defaultdict(set)
    for r in rows:
        families[r["task"]].add(r["template_family_id"])
    draws = None
    if all(len(fs) > 1 for fs in families.values()):
        rng = np.random.default_rng(seed)
        weights = np.zeros((_DRAWS, len(rows)), dtype=float)
        for task in sorted(families):
            groups = sorted(families[task])
            freqs = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=_DRAWS)
            for i, r in enumerate(rows):
                if r["task"] == task:
                    weights[:, i] = freqs[:, groups.index(r["template_family_id"])]
        denom = np.dot(weights, keep.astype(float))
        draws = np.divide(
            np.dot(weights, x - y), denom, where=denom > 0, out=np.full_like(denom, np.nan)
        )
    effects = {}
    for i, name in enumerate(names):
        n = int(keep[:, i].sum())
        est = dict(n_pairs=n, short=None, long=None, difference=None, ci95=None)
        if n:
            est.update(
                short=float(x[:, i].sum() / n),
                long=float(y[:, i].sum() / n),
                difference=float((x[:, i] - y[:, i]).sum() / n),
            )
        if draws is not None and np.isfinite(draws[:, i]).all():
            est["ci95"] = np.quantile(draws[:, i], [0.025, 0.975]).tolist()
        effects[name] = est
    return effects


def _summary(kind, rows, seed):
    summary = dict(
        n_pairs=len(rows),
        n_families=len({r["template_family_id"] for r in rows}),
        median_abs_delta={
            k: float(np.median([abs(r["delta"][k]) for r in rows])) for k in _CONTINUOUS
        },
        flips={k: sum(r["flips"][k] is True for r in rows) for k in _DECISIONS},
        tie_pairs={k: sum(r["flips"][k] is None for r in rows) for k in _DECISIONS},
    )
    changed = [r for r in rows if r["changes_validity"]]
    matched = [r for r in changed if r["same_AB"]]
    summary.update(
        both_AB=sum(r["both_AB"] for r in rows),
        same_AB=sum(r["same_AB"] for r in rows),
        changes_start=sum(r["changes_start"] for r in rows),
        changes_validity=len(changed),
        validity_same_AB=len(matched),
        validity_same_AB_eos_flip=sum(r["same_token_eos_flip"] is True for r in matched),
        validity_same_AB_eos_tie=sum(r["same_token_eos_flip"] is None for r in matched),
        validity_different_AB=sum(r["both_AB"] and not r["same_AB"] for r in changed),
        validity_start_changed=sum(r["changes_start"] for r in changed),
        validity_neither_AB=sum(not r["both_AB"] and not r["changes_start"] for r in changed),
    )
    if kind == "order":
        for name in ("both_right", "both_wrong", "prefers_A_both", "prefers_B_both"):
            summary[name] = sum(r[name] for r in rows)
        summary.update(
            median_content=float(np.median([r["content"] for r in rows])),
            median_abs_bias=float(np.median([abs(r["bias"]) for r in rows])),
        )
    if kind == "paraphrase":
        summary["effects"] = _effects(rows, seed)
    return summary


def summarize_pairs(records, seed=20261216):
    """Return matched rows and per-task summaries. The three pair sets reuse eval cases."""
    groups = defaultdict(list)
    seen = set()
    for r in records:
        if r["split"] != "eval":
            continue
        if r["case_id"] in seen or len(r["prompt"].splitlines()) != 5:
            raise ValueError("duplicate eval case or malformed prompt")
        seen.add(r["case_id"])
        for kind in ("paraphrase", "structure"):
            groups[kind, r[kind + "_pair_id"]].append(r)
        groups["order", (r["template_family_id"], *r["prompt"].splitlines()[:2])].append(r)
    if not seen:
        raise ValueError("no evaluation cases")
    rows = [_pair(kind, members) for (kind, _), members in sorted(groups.items())]
    summary = {
        "bootstrap": {"seed": seed, "draws": _DRAWS, "cluster": "template_family_id within task"}
    }
    for task in ["all", *sorted({r["task"] for r in rows})]:
        sample = [r for r in rows if task == "all" or r["task"] == task]
        summary[task] = {
            kind: _summary(kind, [r for r in sample if r["kind"] == kind], seed)
            for kind in ("paraphrase", "structure", "order")
        }
    return rows, summary
