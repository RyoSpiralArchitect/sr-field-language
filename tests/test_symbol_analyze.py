import pytest
from field_language.position.prepare import generate as named
from field_language.symbol.prepare import generate
from field_language.symbol.analyze import match, summarize


def fake(cohort):
    cases, labels = cohort()
    rows = []
    for case, label in zip(cases, labels, strict=True):
        none = label["mention_order"] == "none"
        lower_first = label["display"] != label["alphabet"]
        sign = 1 if none else -1
        kwargs = {}
        for i in [1, 2]:
            stop = none and (lower_first == (i == 1))
            kwargs.update(
                {
                    f"immediate_{i}": stop,
                    f"stop_{i}": 1.0 if stop else -1.0,
                    f"p_eos_{i}": 0.7 if stop else 0.3,
                    f"end_{i}": 1.0 if stop else -1.0,
                }
            )
        rows.append(
            dict(
                **label,
                prompt=case["messages"][0]["content"],
                d=sign,
                d_gold=sign,
                q=0.8,
                g=2.0,
                first_token=label["target"],
                first_ABCD=label["target"],
                continuation="letter" if none else "option",
                outcome="correct" if none else "invalid_eos",
                **kwargs,
            )
        )
    return rows


def test_matched_controls_and_recovery():
    new, base = fake(generate), fake(named)
    groups = match(new, base[::-1])
    summary = summarize(groups)
    assert summary["effects"]["all"]["AB"]["forced"]["row"]["immediate"]["none"] == 1.0
    shifts = summary["behavior"]["all"]["CD"]["transitions"]["forward"]
    assert shifts["gained_correct"] == shifts["gained_valid"] == shifts["changed_preference"] == 512
    assert shifts["lost_correct"] == 0


def test_no_mispaired_key_or_changed_wording():
    new, base = fake(generate), fake(named)
    for k in ("target", "prompt", "mention_order"):
        with pytest.raises(ValueError, match="unmatched"):
            match(new, [dict(base[0], **{k: "changed"}), *base[1:]])
    with pytest.raises(ValueError, match="unbalanced"):
        match(new, base[:-1])
