import numpy as np
import pytest
from scipy.special import softmax

from field_language.axes.analyze import case_axes, contrast, outcome, aggregate


def test_mass_and_greedy_are_distinct_and_stable():
    x = np.array([1000.0, 1000.0, 1000.25, -900.0])
    f, g, token = contrast(x, [0, 1])
    assert f > 0 > g and token == 2
    assert f == pytest.approx(np.log(2) - 0.25)
    assert x[0] == 1000.0
    for ids in ([0, 0], [], [-1], [0, 1, 2, 3], [4]):
        with pytest.raises(ValueError):
            contrast(x, ids)
    with pytest.raises(ValueError):
        contrast([np.nan, 1], [0])


def test_completion_and_strict_validity_are_distinct():
    assert outcome({"output_text": "A  ", "finish_reason": "eos"}, "B") == "wrong_choice"
    assert outcome({"output_text": "A", "finish_reason": "length"}, "A") == "length"
    assert outcome({"output_text": "A.", "finish_reason": "eos"}, "A") == "invalid_eos"


def test_joint_event_and_reversal():
    first = np.array([4.0, 3.0, 0.0, 0.0, 0.0])
    second = np.array([[0.0, 0.0, 0.0, 0.0, 10.0], [0.0, 0.0, 4.0, 3.0, 0.0]])
    info = {"choice_ids": {"A": [0], "B": [1]}, "eos_token_ids": [2, 3]}
    label = {"target": "B", "split": "eval", "task": "negation"}
    case = {"messages": [{"content": "問"}]}
    trace = {"output_text": "A ", "generated_ids": [0, 4], "finish_reason": "eos", "prefix_id": "p"}
    obs = {
        "A": dict(trace),
        "B": {"output_text": "B", "generated_ids": [1], "finish_reason": "eos"},
    }
    r = case_axes(info, label, case, trace, obs, first, second)
    assert r["d"] > 0 > r["d_completed"]
    assert r["p_joint"] == pytest.approx(
        softmax(first)[:2] @ softmax(second, axis=1)[:, 2:4].sum(axis=1)
    )
    assert r["p_joint_gold"] == r["p_joint_B"]
    assert r["p_joint"] < r["q"]
    stats = aggregate([r])["all"]
    assert stats["completed_preference_flips"] == stats["valid_without_immediate"] == 1
    assert stats["natural_immediate"] == 0 and stats["forced_patterns"] == {"B": 1}
    obs["B"]["generated_ids"] = [0]
    with pytest.raises(ValueError, match="branch mismatch"):
        case_axes(info, label, case, trace, obs, first, second)
