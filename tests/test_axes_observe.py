import numpy as np
import pytest
import torch
from field_language.field import Field
from field_language.models import FrozenModels
from field_language.axes.observe import branch, LIMIT


def test_forced_cache_is_independent_and_first_logits_are_guarded():
    torch.set_num_threads(1)
    model = FrozenModels("tiny", "cpu", 1234)
    view = Field.from_case(
        {"case_id": "abc", "messages": [{"role": "user", "content": "箱は？"}]}
    ).observe()
    natural = model.snapshot(view)
    first = natural.generated_ids[0]
    forced, second = branch(model, view, first, natural.logits)
    assert forced["generated_ids"] == natural.generated_ids
    assert forced["finish_reason"] == natural.finish_reason
    assert forced["output_text"] == natural.output
    assert int(second.argmax()) == natural.generated_ids[1]
    for key, ids in model.manifest()["choice_ids"].items():
        other, _ = branch(model, view, ids[0], natural.logits)
        assert other["output_text"].startswith(key)
        assert 1 <= len(other["generated_ids"]) <= LIMIT
    again, logits = branch(model, view, first, natural.logits)
    assert again == forced
    np.testing.assert_array_equal(logits, second)
    with pytest.raises(ValueError, match="first logits"):
        branch(model, view, first, natural.logits + 1.0)
