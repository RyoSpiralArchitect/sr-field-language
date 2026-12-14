"""Reconstruct the published prompts and check scoring using only the standard library.

Run from the project root with python -m scripts.review_smoke.
"""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from field_language.datasets import generate
from field_language.files import dumps, load_rows, read, sha


def dataset_hash(rows):
    return sha256("".join(dumps(r) + "\n" for r in rows).encode()).hexdigest()


def review(root):
    plan = read(root / "plan.json")
    manifest = read(root / "manifest.json")
    complete = read(root / "complete.json")
    summary = read(root / "summary.json")
    if (
        sha(root / "manifest.json") != complete["files"]["manifest.json"]
        or sha(root / "plan.json") != manifest["plan_sha256"]
        or len({o["run_id"] for o in (manifest, complete, summary)}) != 1
    ):
        raise ValueError("Run identifiers or files differ")
    cases, keys = generate(plan["profile"], plan["seed"])
    if (
        dataset_hash(cases) != plan["inputs"]["tasks.jsonl"]
        or dataset_hash(keys) != plan["sealed"]["labels.jsonl"]
    ):
        raise ValueError("Use the data generator at the measured revision")
    inputs = {c["case_id"]: c["messages"][0]["content"] for c in cases}
    expected = {y["case_id"]: y for y in keys if y["split"] == "eval"}
    evaluation = load_rows(root / "evaluation.jsonl")
    counts = Counter()
    lines = [
        "# 無介入の評価32件",
        "",
        "構造を交換した2件を隣に置いた。出力は JSON 文字列で示す。"
        "Δ は最初のトークンでの正解文字の logit から他方を引いた値。"
        "正誤は実際に生成した全文と終了理由で判定する。",
        "",
    ]
    previous = None
    for row in sorted(evaluation, key=lambda r: (r["task"], r["structure_pair_id"], r["target"])):
        key = expected.pop(row["case_id"])
        answer = row["output_text"].strip()
        invalid = row["finish_reason"] != "eos" or answer not in ("A", "B")
        correct = not invalid and answer == key["target"]
        if any(row[k] != v for k, v in key.items()) or (invalid, correct) != (
            row["invalid_format"],
            row["correct"],
        ):
            raise ValueError(f"Scoring mismatch for {key['case_id']}")
        counts["correct" if correct else "invalid_format" if invalid else "wrong_choice"] += 1
        if row["task"] != previous:
            previous = row["task"]
            lines += [
                f"## {previous}",
                "",
                "| 問題 | 正解 | 出力 | 終了 | 判定 | Δ |",
                "|---|---|---|---|---|---:|",
            ]
        question = inputs[key["case_id"]].replace("\n", "<br>")
        outcome = "正答" if correct else "形式不正" if invalid else "選択誤り"
        lines.append(
            f"| {question} | {row['target']} | `{dumps(row['output_text'])}` | "
            f"{row['finish_reason']} | {outcome} | {row['first_token_margin']:+.2f} |"
        )
        if row["target"] == "B":
            lines.append("| | | | | | |")
    if expected or any(summary["behavior"][k] != v for k, v in counts.items()):
        raise ValueError("Missing cases or inconsistent summary")
    return "\n".join(lines)


if __name__ == "__main__":
    print(review(Path("results/2026-12-15-smoke")))
