import pytest
import torch

from field_language.analysis import analyze
from field_language.files import load_rows, prepare, read
from field_language.runtime import observe


def test_sealed_run(tmp_path):
    torch.set_num_threads(1)
    run = tmp_path / "trial"
    prepare(run)
    with pytest.raises(FileExistsError):
        prepare(run)
    sealed = run / "offline"
    sealed.rename(tmp_path / "isolated")
    observe(run, "tiny", "cpu")
    runtime = run / "runtime"
    tasks = load_rows(runtime / "tasks.jsonl")
    assert len(tasks) == 160
    assert all(m["slot_count"] == 2 and m["edit_norm"] == 0 for m in tasks)
    assert all(
        {"target", "split", "task", "correct", "template_family_id"}.isdisjoint(m) for m in tasks
    )
    assert read(runtime / "manifest.json")["pretrained"] is False
    with pytest.raises(FileExistsError):
        observe(run, "tiny", "cpu")
    (tmp_path / "isolated").rename(sealed)
    result = analyze(run)
    assert result["alignment"]["rank"] == 64
    assert result["behavior"]["total"] == 32
    assert result["pairs"]["n_pairs"] == 160
    assert len(load_rows(run / "analysis/predictions.jsonl")) == 384
    with (runtime / "tasks.jsonl").open("a") as out:
        out.write("\n")
    with pytest.raises(ValueError, match="artifact changed"):
        analyze(run)


def test_input_drift_stops_before_model_load(tmp_path):
    run = tmp_path / "trial"
    prepare(run)
    (run / "inputs/tasks.jsonl").write_text("")
    with pytest.raises(ValueError, match="artifact changed"):
        observe(run, "hf", "cpu")
    assert not (run / "runtime").exists()
