import numpy as np
import pytest
import torch
from field_language.field import BudgetExceeded, Field
from field_language.models import FrozenModels, last_position, masked_mean, SUFFIX


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return FrozenModels("tiny", "cpu", 1234)


def test_mask():
    mask = torch.tensor([[0, 1, 1, 0]])
    assert last_position(mask) == 2
    with pytest.raises(ValueError):
        last_position(torch.zeros_like(mask))
    x = torch.tensor([[[42.0, 42.0], [2.0, 1.0], [1.0, 3.0], [42.0, 42.0]]])
    torch.testing.assert_close(masked_mean(x, mask), torch.tensor([[0.6, 0.8]]))


def test_observation_is_read_only_and_captures_the_right_block(model):
    view = Field.from_case(
        {"case_id": "x", "messages": [{"role": "user", "content": "空は？"}]}
    ).observe()
    samples = model.manifest()["samples"]
    assert all(s["suffix"].endswith(SUFFIX) and len(s["tail_ids"]) == 16 for s in samples.values())
    assert model.block is model.generator.model.layers[17]
    _, batch = model.prompt(view.messages)
    with torch.inference_mode():
        ordinary = model.generator(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            output_hidden_states=True,
            use_cache=True,
            logits_to_keep=1,
        )
    # Transformers can keep its own output-capture hooks installed.
    before = dict(model.block._forward_hooks)
    s = model.snapshot(view)
    assert dict(model.block._forward_hooks) == before
    assert s.position == batch.input_ids.shape[1] - 1
    np.testing.assert_array_equal(s.h, ordinary.hidden_states[18][0, -1].numpy())
    np.testing.assert_array_equal(s.logits, ordinary.logits[0, -1].numpy())
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert not any(p.requires_grad for p in model.generator.parameters())
    again = model.snapshot(view)
    assert again.generated_ids == s.generated_ids
    np.testing.assert_array_equal(again.h, s.h)
    np.testing.assert_array_equal(again.logits, s.logits)
    assert np.isclose(np.linalg.norm(model.encode(view.field_text)), 1)


def test_rejects_silent_truncation(model):
    with pytest.raises(BudgetExceeded, match="encoder"):
        model.encode("問" * 480)
    with pytest.raises(BudgetExceeded, match="generator"):
        model.prompt([{"role": "user", "content": "問" * 2048}])
