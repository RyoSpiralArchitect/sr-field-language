"""Only this stage joins label keys to observations."""

from collections import Counter
import platform
from importlib.metadata import version

import numpy as np

from .bridge import Bridge, pair_diagnostics
from .diagnostics import POINTS, evaluate, probes
from .field import Field, digest
from .files import CONTRACT, check, load_rows, read, rows, sha, sources, write


def _fmt(value):
    return "—" if value is None else f"{value:.3f}"


def report(summary):
    result = summary["behavior"]
    fit = summary["alignment"]
    real = summary["pretrained"]
    title = "Qwen3-1.7B × multilingual-e5-small" if real else "乱数初期化の小型モデル（配線試験）"
    lines = [
        f"# {title} / {summary['profile']} / v0.1a",
        "",
        f"Run `{summary['run_id']}`",
        "",
        "F0 の観測のみ。介入、修復、破壊、保持性能は未測定。",
        "",
    ]
    if summary["profile"] == "smoke":
        lines += [
            "**動作確認用。** 各現象の test と eval は各1群。"
            "校正は48件で比較空間の64次元より小さい。群を越えた有効性は判定しない。",
            "",
        ]
    lines += [
        "## 無介入の回答",
        "",
        "| 評価群 | 正答 / 全件 | 選択誤り | 形式不正 | 誤りのある群 / 群数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for task, stats in [*result["by_task"].items(), ("合計", result)]:
        lines.append(
            f"| {task} | {stats['correct']} / {stats['total']} | {stats['wrong_choice']} "
            f"| {stats['invalid_format']} | {stats['error_families']} / {stats['families']} |"
        )
    lines += [
        "",
        f"誤答検出の判定は `{result['status']}`。" + "、".join(result["hold_reasons"]),
        "",
        "## 通常文での整合",
        "",
        f"λ = {fit['ridge']}、数値ランク {fit['effective_rank']}、比較次元 {fit['rank']}。"
        f"検証時の共有成分の平均二乗誤差は回帰 {_fmt(fit['validation_shared_mse'])}、"
        f"訓練平均 {_fmt(fit['validation_mean_shared_mse'])}。",
        "",
        "## 線形プローブの balanced accuracy（test）",
        "",
        "| 課題 | e | m | z_F | h | z_G | 表層 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, stats in summary["probes"]["by_task"].items():
        cells = [
            _fmt(stats["models"].get(p, {}).get("balanced_accuracy")) for p in (*POINTS, "surface")
        ]
        lines.append("| " + " | ".join([task, *cells]) + " |")
    lines += [
        "",
        "## 差分のエネルギー残存率（eval の中央値）",
        "",
        "| 課題 | 対の種類 | 対数 | ρh | ρm | 退化 e / h / m |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group in summary["pairs"]["groups"]:
        if group["split"] != "eval":
            continue
        h, m = [_fmt((group[k] or {}).get("median")) for k in ("rho_h", "rho_m")]
        lines.append(
            f"| {group['task']} | {group['kind']} | {group['n_pairs']} | {h} | {m} | "
            f"{group['degenerate_e']} / {group['degenerate_h']} / {group['degenerate_m']} |"
        )
    lines += [
        "",
        "残存率は方向の意味や回答での利用を保証しない。正則化の選択、log loss、"
        "ラベル置換対照、区間、分布と総エネルギー比は同じフォルダの summary.json に記録した。",
        "",
    ]
    return "\n".join(lines)


def analyze(root):
    runtime = root / "runtime"
    plan = read(root / "plan.json")
    complete = read(runtime / "complete.json")
    check(runtime, complete["files"])
    info = read(runtime / "manifest.json")
    if (
        sha(root / "plan.json") != info["plan_sha256"]
        or plan["contract"] != CONTRACT
        or plan["sources"] != sources()
        or info["run_id"] != complete["run_id"]
        or digest([info["run_id"], sha(runtime / "bridge.npz")]) != complete["calibration_id"]
    ):
        raise ValueError("run, calibration or source drift")
    check(root / "inputs", plan["inputs"])
    check(root / "offline", plan["sealed"])
    cases = load_rows(root / "inputs/tasks.jsonl")
    measured = load_rows(runtime / "tasks.jsonl")
    keys = load_rows(root / "offline/labels.jsonl")
    index = {row["case_id"]: row for row in keys}
    if len(index) != len(keys) or len(keys) != len(measured):
        raise ValueError("duplicate or missing keys")
    labels, texts, outputs = [], [], []
    for case, row in zip(cases, measured, strict=True):
        view = Field.from_case(case).observe()
        if (
            row["case_id"] != case["case_id"]
            or row["prefix_id"] != view.prefix_id
            or row["state_rev"] != view.state_rev
            or row["calibration_id"] != complete["calibration_id"]
            or row["run_id"] != info["run_id"]
            or row["final_rev"] != Field.replay(row["state"]).state_rev
        ):
            raise ValueError("observation lineage mismatch")
        labels.append(index.pop(case["case_id"]))
        texts.append(view.field_text)
        # An unfinished answer is invalid even if the final prefix looks like a choice.
        outputs.append(row["output_text"] if row["finish_reason"] == "eos" else "")
    with np.load(runtime / "tasks.npz", allow_pickle=False) as arrays:
        features = {k: arrays[k] for k in (*POINTS, "r", "score")}
    bridge = Bridge.load(runtime / "bridge.npz")
    if not np.allclose(features["score"], [r["score_pre"] for r in measured], rtol=1e-8):
        raise ValueError("inconsistent residual scores")
    args = dict(seed=plan["seed"], bootstrap=CONTRACT["bootstrap"])
    evaluation, behavior = evaluate(
        labels, outputs, features["score"], [m["entropy"] for m in measured], **args
    )
    logits = np.load(runtime / "logits.npy", mmap_mode="r", allow_pickle=False)
    choices = info["choice_ids"]
    offsets = {r["case_id"]: i for i, r in enumerate(measured)}
    for row in evaluation:
        i = offsets[row["case_id"]]
        row["finish_reason"] = measured[i]["finish_reason"]
        row["output_text"] = measured[i]["output_text"]
        row["first_token_margin"] = None
        if all(len(v) == 1 for v in choices.values()):
            good = row["target"]
            bad = "B" if good == "A" else "A"
            row["first_token_margin"] = float(logits[i, choices[good][0]]) - float(
                logits[i, choices[bad][0]]
            )
    behavior["finish_reasons"] = dict(Counter(row["finish_reason"] for row in evaluation))
    predictions, readability = probes(features, labels, texts, **args)
    pairs, energy = pair_diagnostics(bridge, features, labels)
    summary = dict(
        run_id=info["run_id"],
        profile=plan["profile"],
        pretrained=info["pretrained"],
        observation_seconds=complete["elapsed_s"],
        analysis_versions=dict(
            python=platform.python_version(), numpy=version("numpy"), scipy=version("scipy")
        ),
        alignment=bridge.report,
        behavior=behavior,
        probes=readability,
        pairs=energy,
    )
    output = root / "analysis"
    output.mkdir()
    rows(output / "evaluation.jsonl", evaluation)
    rows(output / "predictions.jsonl", predictions)
    rows(output / "pairs.jsonl", pairs)
    write(output / "summary.json", summary)
    (output / "report.md").write_text(report(summary))
    return summary
