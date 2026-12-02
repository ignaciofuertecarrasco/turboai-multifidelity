"""Single- and multi-fidelity Gaussian-process surrogates, and the learning curve against the number of fine runs.

Data: low fidelity (LF) = coarse-mesh runs (data/bc_v1.npz, from turboai-surrogates: 128 training points and 24
test points); high fidelity (HF) = fine-mesh runs at 32 of the training points and at the 24 test points
(data/bc_v1_fine.npz, from ``turboai_mf.campaign``).

Two ways of using the coarse runs, evaluated separately:

* **surrogate mode** (the main one): the coarse information is a GP of the 128 coarse *training* runs only, so the
  model answers anywhere without new runs; the coarse runs at the test points are never used;
* **correction mode**: a coarse run is made at the point of interest and corrected towards the fine mesh with the
  model learnt from the fine runs (cheaper than a fine run, but not instant).

``cost_study`` repeats the surrogate-mode comparison with 16 to 128 coarse runs and expresses the cost of every model
in fine-run equivalents, counting the coarse runs at their measured cost (results/cost.json).

Models, for each output (loss, exit angle, mass flow):

* ``lf_only``  the GP of the coarse runs, used as it is (no fine run at all);
* ``hf_only``  a GP trained on the fine runs only;
* ``delta``    the coarse GP plus a GP of the difference fine - coarse ("delta learning");
* ``ar1``      linear auto-regressive co-kriging (Kennedy and O'Hagan, 2000): fine = rho * coarse + delta(x), with
               rho fitted by least squares and a GP on delta;
* ``nargp``    nonlinear auto-regressive GP (Perdikaris et al., 2017): a GP of the fine value whose inputs are the
               flow inputs plus the coarse prediction, so the coarse-to-fine relation may change across the space.

The learning curve trains each model on n fine runs drawn at random from the 32 (30 draws per n) and measures the
mean absolute error on the 24 fine test runs.

    bash scripts/run.sh python -m turboai_mf.models
"""
from __future__ import annotations

import json

import numpy as np

from turboai_mf import DATA, RESULTS

OUTPUTS = ["zeta", "alpha2_deg", "mdot_per_m"]
SCALE = {"zeta": 100.0, "alpha2_deg": 1.0, "mdot_per_m": 1.0}          # loss reported in percentage points
UNITS = {"zeta": "pp", "alpha2_deg": "deg", "mdot_per_m": "kg/(s m)"}
N_HF = [4, 6, 8, 12, 16, 24, 32]
N_DRAWS = 30
METHODS = ["lf_only", "hf_only", "delta", "ar1", "nargp"]


def load():
    return (np.load(DATA / "bc_v1.npz", allow_pickle=True),
            np.load(DATA / "bc_v1_fine.npz", allow_pickle=True))


def column(d, name):
    return d["Y"][:, list(d["Y_names"]).index(name)]


class MultiFidelity:
    """One of the models of the module docstring, for one output. ``predict_lf`` is the coarse model."""

    def __init__(self, predict_lf, method):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        self.predict_lf, self.method = predict_lf, method

    def fit(self, X, y):
        from turboai.ml.surrogates import ScalarGP, features
        m = self.method
        if m == "lf_only":
            return self
        if m == "hf_only":
            self.gp = ScalarGP().fit(X, y)
            return self
        mu = self.predict_lf(X)
        if m == "nargp":
            self.gp = ScalarGP("raw").fit(np.c_[features(X), mu], y)
            return self
        self.rho = 1.0
        if m == "ar1":
            self.rho = float(np.linalg.lstsq(np.c_[mu, np.ones_like(mu)], y, rcond=None)[0][0])
        self.gp = ScalarGP().fit(X, y - self.rho * mu)
        return self

    def predict(self, X):
        from turboai.ml.surrogates import features
        m = self.method
        if m == "hf_only":
            return self.gp.predict(X, return_std=False)
        mu = self.predict_lf(X)
        if m == "lf_only":
            return mu
        if m == "nargp":
            return self.gp.predict(np.c_[features(X), mu], return_std=False)
        return self.rho * mu + self.gp.predict(X, return_std=False)


def coarse_model(lf, name, n_lf=None):
    """Surrogate mode: a GP of the coarse runs of the training set only (the first ``n_lf`` of the Sobol sequence).

    The coarse runs at the test points are *not* used: a surrogate is meant to answer anywhere without new runs.
    """
    from turboai.ml.surrogates import ScalarGP
    tr = np.flatnonzero(lf["split"] == "train")[:n_lf]
    gp = ScalarGP().fit(lf["X"][tr], column(lf, name)[tr])
    return lambda X: gp.predict(X, return_std=False)


def coarse_runs(lf, name):
    """Correction mode: the coarse CFD value itself, looked up at the query point (a coarse run made there)."""
    table = {tuple(np.round(x, 6)): y for x, y in zip(lf["X"], column(lf, name))}
    return lambda X: np.array([table[tuple(np.round(x, 6))] for x in np.atleast_2d(X)])


def _cost_ratio():
    f = RESULTS / "cost.json"
    return json.loads(f.read_text())["ratio"] if f.exists() else 7.7


def fidelity_gap(lf, hf):
    """Fine minus coarse CFD at the common points: how wrong is the cheap model?"""
    lf_ids = [str(i) for i in lf["ids"]]
    idx = [lf_ids.index(str(i)) for i in hf["ids"]]
    out = {}
    for k in OUTPUTS:
        h, c = column(hf, k), column(lf, k)[idx]
        d = (h - c) * SCALE[k]
        out[k] = dict(mean=float(d.mean()), std=float(d.std()), max_abs=float(np.abs(d).max()),
                      corr=float(np.corrcoef(h, c)[0, 1]))
    return out


def _curve(predict_lf, method, Xh, yh, Xt, yt, scale, rng, n_values=N_HF):
    """Median and interquartile range of the test error over random choices of the fine runs."""
    rows = []
    for n in n_values:
        draws = 1 if (n == len(Xh) or method == "lf_only") else N_DRAWS
        errs = []
        for _ in range(draws):
            sel = rng.choice(len(Xh), n, replace=False)
            model = MultiFidelity(predict_lf, method).fit(Xh[sel], yh[sel])
            errs.append(float(np.abs(model.predict(Xt) - yt).mean() * scale))
        rows.append(dict(n=n, median=float(np.median(errs)), q25=float(np.percentile(errs, 25)),
                         q75=float(np.percentile(errs, 75))))
    return rows


def learning_curve(seed=0):
    """Both modes, every output and method; plus the cost study of the loss model. -> results/learning_curve.json"""
    lf, hf = load()
    rng = np.random.default_rng(seed)
    tr, te = hf["split"] == "train", hf["split"] == "test"
    Xh, Xt = hf["X"][tr], hf["X"][te]
    curves = {"surrogate": {}, "correction": {}}
    final = {}
    for k in OUTPUTS:
        yh, yt = column(hf, k)[tr], column(hf, k)[te]
        for mode, predict_lf in (("surrogate", coarse_model(lf, k)), ("correction", coarse_runs(lf, k))):
            curves[mode][k] = {}
            for m in METHODS:
                if mode == "correction" and m == "nargp":
                    continue                        # NARGP needs a smooth coarse model, not raw run values
                curves[mode][k][m] = _curve(predict_lf, m, Xh, yh, Xt, yt, SCALE[k], rng)
                print(f"{mode:10s} {k:11s} {m:8s}",
                      " ".join(f"{r['n']}:{r['median']:.4f}" for r in curves[mode][k][m]), flush=True)
        # predictions of the surrogate-mode models trained on all 32 fine runs, for the parity plot
        predict_lf = coarse_model(lf, k)
        final[k] = {m: (MultiFidelity(predict_lf, m).fit(Xh, yh).predict(Xt) * SCALE[k]).tolist() for m in METHODS}
        final[k]["true"] = (yt * SCALE[k]).tolist()
    out = dict(n_lf=int((lf["split"] == "train").sum()), n_hf_train=int(tr.sum()), n_hf_test=int(te.sum()),
               n_draws=N_DRAWS, cost_ratio=_cost_ratio(), fidelity_gap=fidelity_gap(lf, hf), units=UNITS,
               curves=curves, cost_study=cost_study(lf, hf, rng), test_predictions=final)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "learning_curve.json").write_text(json.dumps(out, indent=1))
    return out


def cost_study(lf, hf, rng, n_lf_values=(16, 32, 64, 128), methods=("ar1", "delta")):
    """Loss error against the total solver cost, counting the coarse runs: cost = n_fine + n_coarse / ratio
    (in fine-run equivalents). Surrogate mode."""
    ratio = _cost_ratio()
    tr, te = hf["split"] == "train", hf["split"] == "test"
    Xh, Xt = hf["X"][tr], hf["X"][te]
    yh, yt = column(hf, "zeta")[tr], column(hf, "zeta")[te]
    out = {"hf_only": [dict(r, cost=float(r["n"])) for r in
                       _curve(coarse_model(lf, "zeta"), "hf_only", Xh, yh, Xt, yt, 100.0, rng)]}
    for n_lf in n_lf_values:
        predict_lf = coarse_model(lf, "zeta", n_lf)
        for m in methods:
            out[f"{m}_lf{n_lf}"] = [dict(r, n_lf=n_lf, cost=float(r["n"] + n_lf / ratio)) for r in
                                    _curve(predict_lf, m, Xh, yh, Xt, yt, 100.0, rng)]
            print(f"cost study {m:5s} n_lf={n_lf:3d}",
                  " ".join(f"{r['n']}:{r['median']:.4f}" for r in out[f"{m}_lf{n_lf}"]), flush=True)
    return out


if __name__ == "__main__":
    learning_curve()
