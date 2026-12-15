import json

import numpy as np
import pytest

from field_language.axes.readout import BOOTSTRAP, POINTS, fit_readouts


def _data():
    rows = [
        dict(
            case_id=f"{split}.{task}.{i}",
            split=split,
            template_family_id=f"{split}.{task}.{i // 2}",
            task=task,
            target="A",
            d=x,
            f=-x,
            g=0.0,
            stop_A=4 * x,
            stop_B=2 * x,
        )
        for split in ("train", "val", "test", "eval")
        for task in ("negation", "quotation")
        for i, x in enumerate((-2.0, 2.0, -1.0, 1.0))
    ]
    signal = np.array([r["d"] for r in rows])[:, None]
    features = {k: signal.copy() for k in POINTS}
    features["h"][:] = 0
    features["m"] = np.repeat(signal, 32, axis=1)
    return features, rows


def test_readouts_axes_controls_and_paired_uncertainty():
    features, rows = _data()
    predictions, report = fit_readouts(features, rows)
    json.dumps([predictions, report], allow_nan=False)
    assert len(predictions) == 8 * 8
    assert report["n"] == {"train": 8, "val": 8, "test": 8}
    assert report["test_families"] == 4
    assert report["models"]["h"]["axes"]["d"]["lambda"] == 1
    assert report["models"]["h"]["axes"]["d"]["r2"] == 0
    axes = report["models"]["m"]["axes"]
    for name in ("d", "f", "stop_mean", "stop_diff"):
        assert axes[name]["r2"] > 0.999
        assert axes[name]["sign_accuracy"] == 1
        assert axes[name]["by_task"]["negation"]["ci95"]["sign_accuracy"] == [1, 1]
    assert axes["g"]["r2"] is None  # test equals training mean
    assert axes["g"]["ci95"]["r2"] is None
    paired = report["paired_differences"]["h+e_minus_h"]["d"]
    assert paired["valid_resamples"]["r2"] == BOOTSTRAP
    assert paired["ci95"]["r2"][0] > 0.999
    by_id = {r["case_id"]: r for r in rows}
    for p in predictions:
        assert p["split"] == "test"
        x = by_id[p["case_id"]]["d"]
        assert p["observed"] == dict(d=x, f=-x, g=0, stop_mean=3 * x, stop_diff=x)
        if p["model"] == "h+e_mispaired":
            assert p["case_id"] != p["donor_id"]
            assert by_id[p["donor_id"]]["task"] == p["task"]
            assert by_id[p["donor_id"]]["split"] == "test"


def test_readouts_ignore_gold_and_eval_and_never_fit_test():
    features, rows = _data()
    predictions, report = fit_readouts(features, rows)
    for row in rows:
        del row["target"]
        if row["split"] == "eval":
            del row["stop_A"]
    for x in features.values():
        x[-8:] = np.nan
    assert fit_readouts(features, rows) == (predictions, report)
    for row in rows:
        if row["split"] == "test":
            row["d"] += 100
    altered, after = fit_readouts(features, rows)
    assert [p["predicted"] for p in predictions] == [p["predicted"] for p in altered]
    # Held-out R² is relative to train, even for shifted test slices.
    assert after["models"]["h"]["axes"]["d"]["by_task"]["negation"]["r2"] == 0
    assert after["models"]["m"]["axes"]["d"]["r2"] < 0.01


def test_readouts_reject_cross_split_families_and_bad_alignment():
    features, rows = _data()
    with pytest.raises(ValueError, match="aligned"):
        fit_readouts(dict(features, h=features["h"][:-1]), rows)
    rows[0]["template_family_id"] = rows[-1]["template_family_id"]
    with pytest.raises(ValueError, match="family"):
        fit_readouts(features, rows)


def test_singleton_control_and_family_uncertainty_unavailable():
    features, rows = _data()
    rows[0]["task"] = "singleton"
    for r in rows:
        if r["split"] == "test":
            r["template_family_id"] = "one"
    _, report = fit_readouts(features, rows)
    assert report["control"] == "unavailable_singleton"
    assert "h+e_mispaired" not in report["models"]
    assert report["models"]["e"]["axes"]["d"]["ci95"]["r2"] is None
