"""Preliminary experiments reported in the Part 1 and Part 2 project reports.

Usage: python3 progress_experiments.py [certificate|pilot|tradeoff|all]
They use the benchmark and settings of run_experiments.py on fresh instances (seeds 100+ and 200+), so they do
not reuse the instances of the final experiments. Results go to code/results/progress_<name>.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_experiments import (ALPHA, MODEL, N, RESULTS, mse, select_zoning, setup, train,  # noqa: E402
                             ward)
from agri_benchmark import covariate_distances  # noqa: E402


def job_certificate(args):
    """Part 1: meta-gradient dissimilarity of farm pairs against covariate and geographic distance."""
    seed, = args
    region, (tr, _, _) = setup(seed, 32)
    rng = np.random.default_rng(seed + 55)
    big = [region.sample(np.arange(N), 4000, rng) for _ in range(3)]
    points = {"init": MODEL.init(np.random.default_rng(seed + 66)),
              "trained": train(region, np.zeros(N, int), tr, seed).mean(0)}
    cov_d = covariate_distances(region.cov)
    geo_d = np.linalg.norm(region.pos[:, None] - region.pos[None], axis=2)
    iu = np.triu_indices(N, 1)
    out = {"seed": seed, "cov": cov_d[iu].tolist(), "geo": geo_d[iu].tolist()}
    for name, w in points.items():
        g = MODEL.meta_grad(np.tile(w, (N, 1)), *big, ALPHA)
        out[name] = np.linalg.norm(g[:, None] - g[None], axis=2)[iu].tolist()
    return out


def job_pilot(args):
    """Part 1: does sharing an initialization inside covariate zones help? m = 32, ten Ward zones."""
    seed, = args
    region, (tr, _, te) = setup(seed, 32)
    one = np.zeros(N, int)
    runs = {"local": train(region, np.arange(N), tr, seed),
            "fedavg": train(region, one, tr, seed, alpha=0.0),
            "global": train(region, one, tr, seed),
            "global_server": train(region, one, tr, seed, centralized=True),
            "ward10": train(region, ward(region, 10), tr, seed)}
    out = {"seed": seed}
    for name, X in runs.items():
        e = mse(X, tr, te)
        out[name] = {"mean": float(e.mean()), "p90": float(np.quantile(e, 0.9))}
    return out


def job_tradeoff(args):
    """Part 2: number of zones against error for little and much local data; merge rule with eta from validation."""
    m, M, seed = args
    region, (tr, val, te) = setup(seed, m)
    if M == "merge":
        _, eta, zones, X = select_zoning(region, tr, val, seed)
        return {"m": m, "M": "merge", "seed": seed, "zones": int(len(np.unique(zones))), "eta": float(eta),
                "mse": float(mse(X, tr, te).mean())}
    X = train(region, ward(region, M), tr, seed)
    return {"m": m, "M": M, "seed": seed, "mse": float(mse(X, tr, te).mean())}


EXPERIMENTS = {
    "certificate": (job_certificate, [(s,) for s in (100, 101, 102)]),
    "pilot": (job_pilot, [(s,) for s in (100, 101, 102)]),
    "tradeoff": (job_tradeoff, [(m, M, s) for m in (8, 128) for M in (1, 2, 4, 8, 16, 32, 100, "merge")
                                for s in (200, 201, 202)]),
}


def run(name):
    job, tasks = EXPERIMENTS[name]
    with Pool(min(12, len(tasks))) as pool:
        res = pool.map(job, tasks)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"progress_{name}.json").write_text(json.dumps(res))
    print(f"{name}: {len(res)} records written", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (EXPERIMENTS if which == "all" else [which]):
        run(name)
