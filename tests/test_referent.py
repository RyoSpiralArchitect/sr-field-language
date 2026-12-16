import pytest

from field_language.position.prepare import generate as named
from field_language.position.observe import visible_letters
from field_language.referent.analyze import match
from field_language.referent.design import INSTRUCTION
from field_language.referent.prepare import generate
from field_language.symbol.analyze import match as match_named
from field_language.symbol.prepare import generate as generic


def records(cohort):
    cases, keys = cohort()
    return [
        dict(**key, prompt=c["messages"][0]["content"]) for c, key in zip(cases, keys, strict=True)
    ]


def test_new_cue_only_replaces_the_fifth_line_and_preserves_every_control_once():
    cases, keys = generate()
    assert len(cases) == len(keys) == 1024
    for case, key in zip(cases, keys, strict=True):
        assert visible_letters(case) == key["alphabet"]
        assert case["messages"][0]["content"].splitlines()[-1] == INSTRUCTION
    prior = match_named(records(generic), records(named))
    current = records(generate)
    groups = match(current, prior[::-1])
    assert len({r["case_id"] for g in groups for r in g.values()}) == 4096
    for name in ("target", "prompt", "forward_id", "generic_id"):
        with pytest.raises(ValueError):
            match([dict(current[0], **{name: "changed"}), *current[1:]], prior)
    with pytest.raises(ValueError):
        match(current, prior[:-1])
    prior[0]["reverse"]["prompt"] += " "
    with pytest.raises(ValueError):
        match(current, prior)
