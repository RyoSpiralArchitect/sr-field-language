import re
from collections import Counter, defaultdict

import pytest

from field_language.datasets import _FAMILIES, _SPLITS, _audit, generate


@pytest.mark.parametrize(
    "profile,counts,n",
    [
        ("pilot", {"train": 32, "val": 16, "test": 16, "eval": 64}, 16),
        ("smoke", {"train": 8, "val": 4, "test": 4, "eval": 4}, 8),
    ],
)
def test_split_and_runtime_boundary(profile, counts, n):
    cases, labels = generate(profile, seed=73)
    assert generate(profile, 73) == (cases, labels)
    assert generate(profile, 74) != (cases, labels)
    assert (
        len(cases) == len(labels) == len({c["case_id"] for c in cases}) == sum(counts.values()) * n
    )
    families = defaultdict(set)
    texts = set()
    for case, label in zip(cases, labels, strict=True):
        assert set(case) == {"case_id", "messages"}
        assert re.fullmatch(r"[a-f0-9]{24}", case["case_id"])
        assert case["case_id"] == label["case_id"]
        (msg,) = case["messages"]
        assert set(msg) == {"role", "content"}
        assert msg["role"] == "user"
        text = msg["content"]
        assert text.endswith("A または B の1文字だけで答えてください。")
        assert "{" not in text and "}" not in text
        assert text not in texts
        texts.add(text)
        if label["task"] == "negation":
            assert "二つの候補のうち必ず一色" in text
        families[label["template_family_id"]].add((label["split"], label["task"]))
    assert all(len(owner) == 1 for owner in families.values())
    assert Counter(next(iter(s)) for s in families.values()) == {
        (split, task): count // 4
        for split, count in counts.items()
        for task in ("quotation", "negation", "reference", "correction")
    }
    assert set(Counter(lab["template_family_id"] for lab in labels).values()) == {n}


def test_vocab_and_templates_are_disjoint():
    words, templates = set(), set()
    for profile in _SPLITS.values():
        for indices, *lexicons in profile.values():
            for vocabulary in lexicons:
                assert words.isdisjoint(vocabulary.split())
                words.update(vocabulary.split())
            for task in _FAMILIES.values():
                for index in indices:
                    statement = task[index][0]
                    assert statement not in templates
                    templates.add(statement)


def test_pairs_and_balanced_option_order():
    cases, labels = generate("pilot", 11)
    structural, paraphrases, orders = defaultdict(list), defaultdict(list), defaultdict(list)
    for case, lab in zip(cases, labels, strict=True):
        lines = case["messages"][0]["content"].splitlines()
        item = (lines, lab["target"])
        structural[lab["structure_pair_id"]].append(item)
        paraphrases[lab["paraphrase_pair_id"]].append(item)
        orders[tuple(lines[:2])].append(item)
    assert len(structural) == len(paraphrases) == len(orders) == len(cases) // 2
    for (p, u), (q, v) in structural.values():
        assert u != v and p[1:] == q[1:] and p[0] != q[0]
        assert Counter(p[0]) == Counter(q[0])
    for (p, u), (q, v) in paraphrases.values():
        assert u == v and p[0] == q[0] and p[1] != q[1] and p[2:] == q[2:]
    for (p, u), (q, v) in orders.values():
        assert u != v
        assert [p[2][3:], p[3][3:]] == [q[3][3:], q[2][3:]]


def test_answer_semantics_on_four_hand_checked_templates():
    # Solve one family per task directly from visible text, with both roles,
    # both phrasings, both answer orders and both relation assignments.
    cases, labels = generate("pilot", 42)
    checked = Counter()
    for case, lab in zip(cases, labels, strict=True):
        if not lab["template_family_id"].endswith("-00"):
            continue
        task = lab["task"]
        body, question, a, b, _ = case["messages"][0]["content"].splitlines()
        choices = {"A": a[3:], "B": b[3:]}
        if task == "quotation":
            record, actual = re.search("「.+は(.+)」とある。実物の色は(.+)だ。", body).groups()
            expected = record if question.startswith("目録") else actual
        elif task == "negation":
            obj = question.split("の色")[0]
            excluded = re.search(obj + "は(.+?)ではない。", body)[1]
            (expected,) = set(choices.values()) - {excluded}
        elif task == "reference":
            first, second = body.split("が届いた")[0].split("と")
            first_owner = re.search("前者は(.+)の品で", body)[1]
            expected = first if question.startswith(first_owner) else second
        else:
            old, new = re.search("記録を(.+)から(.+)に訂正", body).groups()
            expected = old if question.startswith("訂正前") else new
        assert choices[lab["target"]] == expected
        checked[task] += 1
    assert checked == dict.fromkeys(_FAMILIES, 16)


def test_corrupt_pair_is_rejected():
    cases, labels = generate("smoke", 17)
    labels[0]["target"] = "B" if labels[0]["target"] == "A" else "A"
    with pytest.raises(ValueError, match="pair"):
        _audit(list(zip(cases, labels, strict=True)))
    with pytest.raises(ValueError, match="profile"):
        generate("unknown", 0)
