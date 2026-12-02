"""Multi-fidelity models on a synthetic problem with a known answer; log parsing; the published numbers."""
import json

import numpy as np
import pytest

from turboai_mf import RESULTS
from turboai_mf.campaign import solver_seconds
from turboai_mf.models import METHODS, MultiFidelity


def _inputs(n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = np.array([1.2e5, 380.0, 0.70, -10.0]), np.array([1.8e5, 460.0, 1.05, 10.0])
    return lo + (hi - lo) * rng.random((n, 4))


def _fine(X):
    return np.sin(6.0 * X[:, 2]) + 0.03 * X[:, 3]


def _coarse(X):
    return 0.8 * _fine(X) + 0.1                     # exactly linear in the fine value


def test_linear_cokriging_recovers_the_scaling_and_beats_fine_only():
    pytest.importorskip("turboai")
    Xh, Xt = _inputs(6, 1), _inputs(200, 2)
    yt = _fine(Xt)
    err = {}
    for m in ("hf_only", "ar1"):
        model = MultiFidelity(_coarse, m).fit(Xh, _fine(Xh))
        err[m] = np.abs(model.predict(Xt) - yt).mean()
        if m == "ar1":
            assert model.rho == pytest.approx(1.25, rel=1e-6)
    assert err["ar1"] < 0.1 * err["hf_only"]


def test_coarse_only_ignores_the_fine_runs():
    X = _inputs(5, 3)
    model = MultiFidelity(_coarse, "lf_only").fit(X, np.zeros(5))
    assert np.allclose(model.predict(X), _coarse(X))


def test_unknown_method():
    assert "nargp" in METHODS
    with pytest.raises(ValueError):
        MultiFidelity(_coarse, "kriging")


def test_solver_time_sums_the_last_entry_of_each_log(tmp_path):
    (tmp_path / "log.solver.stage1").write_text("ExecutionTime = 1.5 s  ClockTime = 2 s\n"
                                                "ExecutionTime = 80.25 s  ClockTime = 81 s\n")
    (tmp_path / "log.solver").write_text("ExecutionTime = 300 s  ClockTime = 301 s\n")
    assert solver_seconds(tmp_path) == pytest.approx(380.25)


@pytest.mark.skipif(not (RESULTS / "learning_curve.json").exists(), reason="results not present")
def test_published_learning_curve():
    r = json.loads((RESULTS / "learning_curve.json").read_text())
    assert r["n_hf_train"] == 32 and r["n_hf_test"] == 24
    assert set(r["curves"]) == {"surrogate", "correction"}
    for curves in r["curves"]["surrogate"].values():
        assert set(curves) == set(METHODS)
        assert all(row["median"] >= 0 for rows in curves.values() for row in rows)
    assert all(row["cost"] >= row["n"] for k, rows in r["cost_study"].items() for row in rows)
