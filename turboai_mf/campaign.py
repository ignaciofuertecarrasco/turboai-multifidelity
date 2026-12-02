"""High-fidelity runs: the fine TurboAI mesh at a subset of the operating points of the coarse-mesh data set.

The low-fidelity data are the 152 coarse-mesh runs of turboai-surrogates (data set bc_v1). The high-fidelity runs
use the same inputs on the fine mesh (about 2.6 times more cells) with more iterations:

* the first 32 points of the Sobol training sequence (a balanced subset of the input space), and
* the 24 test points.

Because the high-fidelity points are a subset of the low-fidelity ones, every high-fidelity value has a matching
low-fidelity value, which keeps the multi-fidelity models simple.

    bash scripts/run.sh python -m turboai_mf.campaign run --workers 10
    bash scripts/run.sh python -m turboai_mf.campaign collect

Runs are resumable; collect writes data/bc_v1_fine.npz and the solver time per case of both meshes
(results/cost.json).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from turboai_mf import DATA

N_TRAIN_HF = 32
ITERS_HF = 4000
NAME = "bc_v1_fine"


def rows():
    from turboai.dataset.phase1_campaign import dataset_dir
    plan = json.loads((dataset_dir("bc_v1") / "plan.json").read_text())
    train = [r for r in plan if r["split"] == "train"][:N_TRAIN_HF]
    test = [r for r in plan if r["split"] == "test"]
    return train + test


def run(workers=10):
    from turboai.dataset.phase1_campaign import base_mesh, dataset_dir, run_one
    d = dataset_dir(NAME)
    d.mkdir(parents=True, exist_ok=True)
    todo = rows()
    (d / "plan.json").write_text(json.dumps(todo, indent=1))
    base = base_mesh("fine")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, r, str(d), str(base), ITERS_HF) for r in todo]
        for k, f in enumerate(as_completed(futures), 1):
            cid, status, dt = f.result()
            print(f"[{k:3d}/{len(todo)}] {cid} {status} ({dt:.0f} s)  {(time.time() - t0) / 60:.1f} min", flush=True)


def solver_seconds(case):
    """CPU time of the solver for one case (one core): the last ExecutionTime of each solver log, summed."""
    total = 0.0
    for log in sorted(case.glob("log.solver*")):
        times = re.findall(r"ExecutionTime = ([0-9.eE+-]+) s", log.read_text(errors="ignore"))
        total += float(times[-1]) if times else 0.0
    return total


def cost():
    """Mean solver time per case of the coarse (bc_v1) and fine campaigns -> results/cost.json."""
    from turboai.dataset.phase1_campaign import dataset_dir
    from turboai_mf import RESULTS
    out = {}
    for level, name in (("coarse", "bc_v1"), ("fine", NAME)):
        t = [solver_seconds(c) for c in sorted((dataset_dir(name) / "cases").iterdir())
             if (c / "results" / "scalars.json").exists()]
        out[level] = dict(cases=len(t), mean_s=float(np.mean(t)), median_s=float(np.median(t)))
    out["ratio"] = out["fine"]["mean_s"] / out["coarse"]["mean_s"]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cost.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def collect():
    from turboai.dataset.phase1_campaign import dataset_dir, wall_curves
    d = dataset_dir(NAME)
    keys = ["P0", "T0", "M2is", "alpha_in_deg"]
    out = ["zeta", "alpha2_deg", "mdot_per_m", "zweifel"]
    xs = np.linspace(0.0, 1.0, 120)
    X, Y, SS, PS, ids, split = [], [], [], [], [], []
    for r in json.loads((d / "plan.json").read_text()):
        res = d / "cases" / r["id"] / "results"
        if not (res / "scalars.json").exists():
            continue
        s = json.loads((res / "scalars.json").read_text())
        ss, ps = wall_curves(res, xs)
        X.append([r[k] for k in keys]), Y.append([s[k] for k in out]), SS.append(ss), PS.append(ps)
        ids.append(r["id"]), split.append(r["split"])
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"{NAME}.npz", X=np.array(X), X_names=np.array(keys), Y=np.array(Y),
                        Y_names=np.array(out), Mis_SS=np.array(SS), Mis_PS=np.array(PS), x_stations=xs,
                        ids=np.array(ids), split=np.array(split))
    print(f"{len(ids)} high-fidelity cases -> {DATA / (NAME + '.npz')}")
    cost()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["run", "collect", "cost"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    {"run": lambda: run(a.workers), "collect": collect, "cost": cost}[a.cmd]()
