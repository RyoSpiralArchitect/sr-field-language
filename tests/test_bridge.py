import json

import numpy as np
import pytest

from field_language.bridge import Bridge, fit, pair_diagnostics


@pytest.fixture
def samples():
    rng = np.random.default_rng(13)
    truth = rng.normal(size=(4, 7))

    def make(n):
        e = rng.normal(size=(n, 4)) + 2
        h = e @ truth + rng.normal(scale=0.1, size=(n, 7)) - 3
        return e.astype("float32"), h.astype("float32")

    return make(50), make(11), make(22)


def test_ridge_objective_and_left_singular_space(samples):
    bridge = fit(*samples, rank=2)
    e, h = (a.astype(float) for a in samples[0])
    np.testing.assert_allclose(bridge.mu_e, e.mean(axis=0))
    np.testing.assert_allclose(bridge.mu_h, h.mean(axis=0))
    assert bridge.W.dtype == np.float64
    # Independent augmented least squares check of *mean* squared error scaling.
    x = np.vstack([e - e.mean(axis=0), np.sqrt(len(e) * bridge.report["ridge"]) * np.eye(4)])
    y = np.vstack([h - h.mean(axis=0), np.zeros((4, 7))])
    w = np.linalg.lstsq(x, y, rcond=None)[0].T
    np.testing.assert_allclose(bridge.W, w)
    _, eigenvectors = np.linalg.eigh(w @ w.T)
    expected = eigenvectors[:, -2:]
    np.testing.assert_allclose(bridge.U @ bridge.U.T, expected @ expected.T)
    np.testing.assert_allclose(bridge.U.T @ bridge.U, np.eye(2), atol=1e-12)
    assert bridge.report["beats_mean"]
    assert bridge.report["effective_rank"] == 4
    assert bridge.report["validation_mse"] == min(
        c["validation_mse"] for c in bridge.report["candidates"]
    )


def test_tie_break_and_rank_one_scores(samples):
    e, h = (a.astype(float) for a in samples[0])
    val = e.mean(axis=0, keepdims=True), h.mean(axis=0, keepdims=True)
    bridge = fit((e, h), val, samples[2], rank=1)
    assert bridge.report["ridge"] == 0.1
    assert not bridge.report["beats_mean"]
    assert bridge.transform(*val)["score"].shape == (1,)


def test_calibrated_score_and_serialization(samples, tmp_path):
    bridge = fit(*samples, rank=3)
    path = tmp_path / "bridge.npz"
    bridge.save(path)
    restored = Bridge.load(path)
    assert bridge.report == restored.report
    obs = restored.transform(*samples[2])
    r = (obs["m"] - obs["h"] + bridge.mu_h) @ bridge.U
    np.testing.assert_allclose(obs["r"], r, atol=1e-12)
    centered = r - r.mean(axis=0)
    cov = np.cov(r.T)
    variance = np.trace(cov) / 3
    shrunk = 0.9 * cov + (0.1 * variance + 1e-6 * max(variance, 1e-12)) * np.eye(3)
    expected = np.einsum("ij,jk,ik->i", centered, np.linalg.inv(shrunk), centered)
    np.testing.assert_allclose(obs["score"], expected)
    assert restored.threshold == pytest.approx(np.percentile(expected, 95))
    # Calibration must not affect W.
    ec, hc = samples[2]
    other = fit(*samples[:2], (ec, 10 * hc), rank=3)
    np.testing.assert_array_equal(other.W, bridge.W)


def test_invalid_data_and_no_silent_rank_downgrade(samples):
    e, h = samples[0]
    with pytest.raises(ValueError, match="insufficient_rank"):
        fit(*samples)
    with pytest.raises(ValueError, match="insufficient_rank"):
        fit((e, np.ones_like(h)), *samples[1:], rank=2)
    with pytest.raises(ValueError, match="degenerate_calibration"):
        fit(*samples[:2], (np.ones_like(e), np.ones_like(h)), rank=2)
    with pytest.raises(ValueError, match="nonfinite"):
        fit(*samples[:2], (e * np.nan, h), rank=2)
    with pytest.raises(ValueError, match="widths"):
        fit(*samples[:2], (e[:, :-1], h), rank=2)
    with pytest.raises(ValueError, match="paired"):
        fit(*samples[:2], (e, h[:-1]), rank=2)


def _labels():
    return [
        dict(
            case_id=str(i),
            split="test",
            task="quotation",
            template_family_id="f",
            target="AB"[i % 2],
            structure_pair_id=f"s{i // 2}",
            paraphrase_pair_id=f"p{i % 2}",
        )
        for i in range(4)
    ]


def test_pair_energy_and_direction(samples):
    bridge = fit(*samples, rank=2)
    e, h = (x[:4] for x in samples[1])
    features = bridge.transform(e, h)
    rows, summary = pair_diagnostics(bridge, features, _labels())
    json.dumps([rows, summary], allow_nan=False)
    assert len(rows) == 4
    for row in rows:
        i, j = map(int, row["case_ids"])
        dm = bridge.W @ (e[j].astype(float) - e[i])
        dh = h[j].astype(float) - h[i]
        for name, delta in (("h", dh), ("m", dm)):
            ratio = np.linalg.norm(bridge.U.T @ delta) ** 2 / np.linalg.norm(delta) ** 2
            assert row[f"rho_{name}"] == pytest.approx(ratio)
        np.testing.assert_allclose(row["delta_r"], bridge.U.T @ (dm - dh))
    for group in summary["groups"]:
        subset = [r for r in rows if r["kind"] == group["kind"]]
        assert group["energy_ratio_m"] == pytest.approx(
            sum(r["delta_z_F_norm"] ** 2 for r in subset)
            / sum(r["delta_m_norm"] ** 2 for r in subset)
        )


def test_pair_degeneracy_is_explicit_and_independent(samples):
    bridge = fit(*samples, rank=2)
    e, h = samples[1]
    features = bridge.transform(e[[0, 0]], h[:2])
    rows, summary = pair_diagnostics(bridge, features, _labels()[:2])
    assert summary["incomplete_pairs"] == 2
    assert summary["groups"][0]["energy_ratio_m"] is None
    assert rows[0]["rho_m"] is None and rows[0]["rho_h"] is not None
    assert rows[0]["status_m"] == rows[0]["status_e"] == "degenerate_pair_difference"
    labels = _labels()[:2]
    labels[0]["split"] = "train"
    with pytest.raises(ValueError, match="crosses"):
        pair_diagnostics(bridge, features, labels)


def test_nonzero_below_resolution_and_unset_floor(samples):
    bridge = fit(*samples, rank=2)
    e, h = samples[1]
    close = h[[0, 0]].astype(float)
    close[1, 0] += bridge.report["pair_norm_floor"]["h"] / 2
    features = bridge.transform(e[:2], close)
    del bridge.report["pair_norm_floor"]["m"]
    rows, summary = pair_diagnostics(bridge, features, _labels()[:2])
    assert rows[0]["delta_h_norm"] > 0 and rows[0]["rho_h"] is None
    assert rows[0]["status_m"] == "threshold_unset" and rows[0]["rho_m"] is None
    group = summary["groups"][0]
    assert group["degenerate_h"] == group["unassessed_m"] == 1
    assert group["degenerate_m"] == 0
