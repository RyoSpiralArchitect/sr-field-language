import json

import numpy as np
import pytest

from field_language.axes.geometry import geometry


def _design(phrasing=(0.5, np.sqrt(0.75), 0.0)):
    rows, vectors = [], []
    for split in ("train", "test"):
        for i in (0, 1):
            for j in (0, 1):
                rows.append(
                    dict(
                        split=split,
                        case_id=f"{split}-{i}-{j}",
                        template_family_id=split,
                        task="example",
                        structure_pair_id=f"{split}-s-{j}",
                        paraphrase_pair_id=f"{split}-p-{i}",
                    )
                )
                vectors.append(np.array([i, 0.0, 0.0]) + j * np.array(phrasing))
    return {k: np.array(vectors) for k in ("h", "e", "m")}, rows


def test_uncentered_subspaces_and_both_orders():
    x, rows = _design()
    report = geometry(x, rows, rank=1)
    json.dumps(report, allow_nan=False)
    assert report["n_pairs"]["train"] == {"structure": 2, "paraphrase": 2}
    for space in report["spaces"].values():
        assert space["principal_angles_deg"] == pytest.approx([60.0])
        assert space["overlap"] == pytest.approx(0.25)
        assert set(space["effective_rank"].values()) == {1}
        for kind, other in (("structure", "paraphrase"), ("paraphrase", "structure")):
            energy = space["test_energy"][kind]
            assert energy[kind]["median"] == pytest.approx(1)
            assert energy[other]["mean"] == pytest.approx(0.25)
            assert energy[f"{kind}_after_{other}"]["energy_ratio"] == pytest.approx(0.75)
            assert energy[f"{other}_after_{kind}"]["median"] == pytest.approx(0)
            assert 0 < energy["random"]["median"] < 1
    assert report == geometry(x, rows, rank=1)


def test_test_pairs_never_refit_bases_and_validation_and_eval_are_unused():
    x, rows = _design()
    for split in ("val", "eval"):
        rows.append({"split": split})
        x = {k: np.vstack([v, [np.nan] * 3]) for k, v in x.items()}
    # Rotate only held-out structural differences into the third dimension.
    x["h"][4:8] = x["h"][4:8, [2, 1, 0]]
    spaces = geometry(x, rows, rank=1)["spaces"]
    assert spaces["h"]["principal_angles_deg"] == pytest.approx([60])
    assert spaces["h"]["test_energy"]["structure"]["structure"]["mean"] == pytest.approx(0)
    assert spaces["e"]["test_energy"]["structure"]["structure"]["mean"] == pytest.approx(1)


def test_collapse_and_unresolved_energy_are_explicit():
    x, rows = _design((1, 0, 0))
    x["e"][4:] = 0
    x["h"][:4] = 0
    report = geometry(x, rows, rank=1)
    json.dumps(report, allow_nan=False)
    spaces = report["spaces"]
    assert spaces["m"]["effective_rank"]["paraphrase_after_structure"] == 0
    assert spaces["m"]["test_energy"]["structure"]["structure_after_paraphrase"]["mean"] is None
    assert spaces["h"]["overlap"] is None
    assert spaces["e"]["test_energy"]["structure"]["structure"]["usable"] == 0
    assert spaces["e"]["test_energy"]["structure"]["random"]["median"] is None


def test_split_pair_and_alignment_guards():
    x, rows = _design()
    with pytest.raises(ValueError, match="misaligned"):
        geometry({**x, "h": x["h"][:-1]}, rows, 1)
    with pytest.raises(ValueError, match="two members"):
        geometry(x, rows[:-1], 1)
    rows[-1]["template_family_id"] = "train"
    with pytest.raises(ValueError, match="family crosses"):
        geometry(x, rows, 1)
