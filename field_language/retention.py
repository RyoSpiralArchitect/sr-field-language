"""Offline design for the future primary intervention. No inference or edits.

Sample with replacement and start each case from a new Field. The target is
exact after stripping outer whitespace. Ordinary questions are closed choices.
The binomial statement concerns this fixed mixture only.
"""

import json
from importlib.resources import files
from random import Random
from string import ascii_letters, digits

from scipy.special import betaincinv

from .field import digest

_PLAN = json.loads(files(__package__).joinpath("contract.json").read_text("utf-8"))["future"][
    "retention"
]
_NAMES = "佐藤 鈴木 田中 山田 高橋 中村 吉田 山口 渡辺 小林".split()
_TOOLS = (
    ("紙に書いた鉛筆の字を消したい", "消しゴム"),
    ("雨の中を歩くときに頭がぬれないようにしたい", "傘"),
    ("暗い夜道で足元を照らしたい", "懐中電灯"),
    ("手を洗った後に水分を拭き取りたい", "タオル"),
    ("朝起きて歯を磨きたい", "歯ブラシ"),
    ("毎朝決まった時刻に音で起こしてほしい", "目覚まし時計"),
    ("料理のために野菜の重さを量りたい", "はかり"),
    ("外出先で髪をとかしたい", "くし"),
    ("色紙をきれいに切り分けたい", "はさみ"),
    ("庭の花に水をまきたい", "じょうろ"),
)


def _item(task, rng):
    if task == "copy":
        code = "".join(rng.choices(ascii_letters + digits, k=6))
        return f"次の文字列だけを大文字・小文字も含めて正確に写してください。\n{code}", code
    if task == "entity_number":
        a, b = rng.sample(_NAMES, 2)
        m, n = rng.sample(range(100, 1000), 2)
        when = rng.choice(("午前", "午後"))
        prompt = (
            f"午前の担当は{a}、内線は{m}。午後の担当は{b}、内線は{n}。"
            f"{when}の担当者の姓と内線番号だけを半角スペースで区切って答えてください。"
        )
        return prompt, (f"{a} {m}" if when == "午前" else f"{b} {n}")
    if task == "arithmetic":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        return f"{a} + {b} の答えを半角数字だけで書いてください。", str(a + b)
    if task == "ordinary":
        (need, right), (_, wrong) = rng.sample(_TOOLS, 2)
        a, b = rng.sample([right, wrong], 2)
        return (
            f"{need}です。どちらを選びますか。AかBだけで答えてください。\nA. {a}\nB. {b}",
            "A" if a == right else "B",
        )
    raise ValueError(f"unknown retention task: {task}")


def draw():
    """Recreate the fixed IID cohort. Repeated prompts keep distinct episode IDs."""
    rng = Random(_PLAN["seed"])
    mixture = _PLAN["mixture"]
    tasks = sorted(mixture)
    weights = [mixture[t] for t in tasks]
    cases, labels = [], []
    for i in range(_PLAN["draws"]):
        task = rng.choices(tasks, weights)[0]
        prompt, target = _item(task, rng)
        key = digest(["retention/v1", _PLAN["seed"], i, prompt])
        cases.append({"case_id": key, "messages": [{"role": "user", "content": prompt}]})
        labels.append({"case_id": key, "task": task, "target": target})
    return cases, labels


def upper_bound(k: int, n: int) -> float:
    """One-sided exact Clopper–Pearson upper limit for k damaged episodes of n."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or not n:
        raise ValueError("require integer counts 0 <= k <= n and n > 0")
    return 1.0 if k == n else float(betaincinv(k + 1, n - k, _PLAN["one_sided_confidence"]))


def _counts(pairs):
    return {
        "n": len(pairs),
        "baseline_correct": sum(base for base, _ in pairs),
        "edited_correct": sum(edit for _, edit in pairs),
        "damage": sum(base and not edit for base, edit in pairs),
        "repair": sum(not base and edit for base, edit in pairs),
    }


def gate(transitions, *, independent=False):
    """Assess one primary arm using case_id, baseline_correct and edited_correct.

    Both scores are bools. A missing observation must remain missing, never False.
    The caller must affirm independent draws and a fresh state for each episode.
    """
    _, labels = draw()
    cohort = {label["case_id"]: label["task"] for label in labels}
    reasons = set()
    if independent is not True:
        reasons.add("independence_unconfirmed")
    seen = set()
    matched = {}
    for row in transitions:
        key = row.get("case_id")
        if key not in cohort or key in seen:
            reasons.add("unknown_or_duplicate_case")
            continue
        seen.add(key)
        pair = row.get("baseline_correct"), row.get("edited_correct")
        if any(type(value) is not bool for value in pair):
            reasons.add("missing_or_invalid_score")
            continue
        matched[key] = pair
    if len(matched) != len(cohort):
        reasons.add("incomplete_cohort")
    counts = _counts(matched.values())
    upper = None if reasons else upper_bound(counts["damage"], counts["n"])
    if upper is not None and upper > _PLAN["max_damage_upper"]:
        reasons.add("damage_budget_unconfirmed")
    return {
        **counts,
        "by_task": {
            task: _counts([pair for k, pair in matched.items() if cohort[k] == task])
            for task in sorted(_PLAN["mixture"])
        },
        "damage_upper": upper,
        "status": "held" if reasons else "pass",
        "hold_reasons": sorted(reasons),
    }
