import json

import numpy as np
import pytest

from field_language.diagnostics import POINTS, _rank_metrics, _weights, evaluate, probes


def _cases(splits):
    return [
        dict(
            case_id=str(i),
            task="correction",
            split=split,
            template_family_id=f"{split}-{i // 4}",
            target="AB"[i % 2],
        )
        for i, split in enumerate(splits)
    ]


def _probe_data():
    labels = _cases(["train"] * 16 + ["val"] * 4 + ["test"] * 8 + ["eval"] * 4)
    signal = np.tile([[-1.0], [1.0]], (16, 1))
    features = {k: np.repeat(signal, d, axis=1) for d, k in enumerate(POINTS, 1)}
    features["m"] = np.repeat(signal, 24, axis=1)  # more columns than train rows
    features["h"][:] = 0.0
    return features, labels, ["同じ文"] * 32


def test_probes_controls_ties_and_test_only_predictions():
    features, labels, texts = _probe_data()
    predictions, report = probes(features, labels, texts, bootstrap=30)
    json.dumps([predictions, report], allow_nan=False)
    task = report["by_task"]["correction"]
    assert task["n"] == {"train": 16, "val": 4, "test": 8}
    assert task["test_families"] == 2
    models = task["models"]
    assert len(predictions) == len(models) * 8
    assert {p["split"] for p in predictions} == {"test"}
    assert models["e"]["balanced_accuracy"] == 1
    assert models["m"]["ci95"]["balanced_accuracy"] == [1, 1]
    assert models["m"]["parameters"] == 25
    assert models["h"]["lambda"] == 1  # validation tie
    assert models["h"]["log_loss"] == pytest.approx(np.log(2))
    assert models["surface"]["balanced_accuracy"] == 0.5
    assert all(f"{name}_permuted" in models for name in POINTS)
    assert task["paired_differences"]["m_minus_e"]["ci95"]["balanced_accuracy"] == [0, 0]


def test_no_test_or_eval_leakage_into_fit_or_selection():
    features, labels, texts = _probe_data()
    original, before = probes(features, labels, texts)
    # Change some test rows and the entire eval set. An untouched test row
    # must keep the same logits, regardless of scaling and lambda selection.
    for x in features.values():
        x[-6:] = 1e3
    for row in labels[-6:]:
        row["target"] = "A"
    texts[-6:] = ["学習にない語彙"] * 6
    modified, after = probes(features, labels, texts)
    for k, a in before["by_task"]["correction"]["models"].items():
        b = after["by_task"]["correction"]["models"][k]
        assert a["val_log_losses"] == b["val_log_losses"]
        assert a["dimension"] == b["dimension"]
    assert [r for r in original if r["case_id"] == "20"] == [
        r for r in modified if r["case_id"] == "20"
    ]


def test_bootstrap_budget_does_not_change_later_permutation_controls():
    features, labels, texts = _probe_data()
    other = [
        dict(
            row,
            case_id="other-" + row["case_id"],
            task="negation",
            template_family_id="other-" + row["template_family_id"],
        )
        for row in labels
    ]
    joined = {k: np.tile(matrix, (2, 1)) for k, matrix in features.items()}
    without, _ = probes(joined, labels + other, texts * 2, bootstrap=0)
    with_ci, _ = probes(joined, labels + other, texts * 2, bootstrap=50)
    assert without == with_ci


def test_family_leakage_and_common_eligibility():
    features, labels, texts = _probe_data()
    features["h"][20:24] = np.nan
    predictions, report = probes(features, labels, texts)
    task = report["by_task"]["correction"]
    assert task["excluded"]["test"] == 4 and task["test_families"] == 1
    assert task["models"]["m"]["ci95"]["log_loss"] is None
    assert all(int(p["case_id"]) >= 24 for p in predictions)
    labels[0]["template_family_id"] = labels[-1]["template_family_id"]
    with pytest.raises(ValueError, match="family"):
        probes(features, labels, texts)


def test_weights_ties_and_one_class_resamples():
    weights = _weights(["a", "b", "a", "b"], np.random.default_rng(42), 100)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 2])
    rank = _rank_metrics(weights, np.array([True, False, True, False]), np.array([2, 2, 1, 0]))
    # Tied high pair contributes half credit. AP = (1/2 + 2/3) / 2.
    assert rank["auroc"][0] == pytest.approx(0.625)
    assert rank["auprc"][0] == pytest.approx(7 / 12)
    assert np.isnan(rank["auroc"]).any()


def test_exact_scoring_and_detection_use_eval_only():
    labels = _cases(["test"] * 4 + ["eval"] * 8)
    outputs = ["A"] * 4 + [" A\n", "B", "A.", "", "B", " A", "A", "B"]
    scores = [0] * 4 + [0, 0, 1, 1, 1, 1, 0, 0]
    records, report = evaluate(labels, outputs, scores, [0.2] * 12)
    assert len(records) == report["total"] == 8
    assert report["correct"] == report["incorrect"] == 4
    assert report["wrong_choice"] == report["invalid_format"] == 2
    assert report["error_families"] == 2
    assert report["detection"]["score"]["auroc"] == 1
    assert report["detection"]["score_minus_entropy"]["auprc"] == 0.5
    assert report["by_task"]["correction"]["status"] == "held"
    assert report["hold_reasons"] == ["fewer_than_30_errors"]


def test_missing_output_and_nonfinite_scores_are_explicit():
    labels = _cases(["eval"] * 4)
    records, report = evaluate(labels, ["A", "B", None, "A"], [1, 1, 2, np.nan], [1] * 4)
    json.dumps([records, report], allow_nan=False)
    assert report["missing_output"] == 1
    assert report["accuracy"] == pytest.approx(2 / 3)
    assert report["detection"]["n"] == 2
    assert report["detection"]["score"] is None
    assert "incomplete_observations" in report["hold_reasons"]
    assert "single_class" in report["hold_reasons"]


def test_thirty_error_boundary_and_paired_bootstrap():
    labels = _cases(["eval"] * 60)
    scores = np.random.default_rng(9).normal(size=60)
    _, report = evaluate(labels, ["B"] * 60, scores, scores)
    assert report["status"] == "descriptive"
    assert report["detection"]["score_minus_entropy"]["ci95"]["auroc"] == [0, 0]
    _, report = evaluate([], [], [], [])
    assert report["status"] == "held" and report["accuracy"] is None
