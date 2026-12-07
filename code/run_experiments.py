"""Experiments of Section VI on the synthetic agro-climatic benchmark.

Usage: python3 run_experiments.py [main|roughsoil|sweep|floor|coldstart|network|all]
Results are written to code/results/<name>.json; make_figures.py turns them into the paper's figures and tables.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).parent))
from agri_benchmark import (MLP, NOISE, Region, covariate_distances, greedy_zoning, heterogeneity,
                            per_pushpull, personalized_mse)

N, ALPHA, BETA, K, HIDDEN = 100, 0.1, 0.05, 2500, 16
ETAS = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
RESULTS = Path(__file__).parent / "results"
MODEL = MLP(HIDDEN)


def setup(seed, m, n_total=N, **region_kw):
    rng = np.random.default_rng(seed)
    region = Region(n_total, rng, **region_kw)
    idx = np.arange(N)
    return region, (region.sample(idx, m, rng), region.sample(idx, 50, rng), region.sample(idx, 400, rng))


def ward(region, M):
    if M == 1:
        return np.zeros(region.n, int)
    z = (region.cov - region.cov.mean(0)) / region.cov.std(0)
    return fcluster(linkage(z, "ward"), M, "maxclust") - 1


def train(region, zones, data, seed, alpha=ALPHA, **kw):
    return per_pushpull(region, zones, data, MODEL, np.random.default_rng(10_000 + seed), alpha=alpha,
                        beta=BETA, K=K, **kw)


def mse(X, train_set, eval_set):
    return personalized_mse(MODEL, X, train_set, eval_set, ALPHA)


def select_zoning(region, tr, val, seed):
    """Covariate zoning (Proposition 1) with eta chosen on validation seasons."""
    dist = covariate_distances(region.cov)
    best = None
    for eta in ETAS:
        zones = greedy_zoning(dist, eta)
        X = train(region, zones, tr, seed)
        score = mse(X, tr, val).mean()
        if best is None or score < best[0]:
            best = (score, eta, zones, X)
    return best


# ----------------------------------------------------------------------------- experiments

def job_main(args):
    m, seed = args
    region, (tr, val, te) = setup(seed, m)
    out = {"m": m, "seed": seed}
    _, eta, zones, X = select_zoning(region, tr, val, seed)
    M = len(np.unique(zones))
    sizes = np.bincount(zones)
    rng = np.random.default_rng(seed)
    random_zones = np.repeat(np.arange(M), sizes)[rng.permutation(N)]
    geo_zones = KMeans(M, n_init=10, random_state=seed).fit_predict(region.pos) if M > 1 else np.zeros(N, int)
    runs = {
        "local": train(region, np.arange(N), tr, seed),
        "fedavg": train(region, np.zeros(N, int), tr, seed, alpha=0.0),
        "global": train(region, np.zeros(N, int), tr, seed),
        "random": train(region, random_zones, tr, seed),
        "geographic": train(region, geo_zones, tr, seed),
        "covariate": X,
        "covariate_server": train(region, zones, tr, seed, centralized=True),
    }
    for name, Xf in runs.items():
        e = mse(Xf, tr, te)
        out[name] = {"mean": float(e.mean()), "p90": float(np.quantile(e, 0.9))}
    out["zones"], out["eta"] = int(M), float(eta)
    return out


def job_roughsoil(args):
    """Main comparison at m = 32 when soil varies at field scale, so geography is a poor proxy for covariates."""
    seed, = args
    region, (tr, val, te) = setup(seed, 32, soil_bumps=150, soil_width=0.002)
    _, eta, zones, X = select_zoning(region, tr, val, seed)
    M = len(np.unique(zones))
    geo = KMeans(M, n_init=10, random_state=seed).fit_predict(region.pos) if M > 1 else np.zeros(N, int)
    out = {"seed": seed, "zones": int(M)}
    for name, Xf in {"local": train(region, np.arange(N), tr, seed), "global": train(region, np.zeros(N, int), tr, seed),
                     "geographic": train(region, geo, tr, seed), "covariate": X}.items():
        e = mse(Xf, tr, te)
        out[name] = {"mean": float(e.mean()), "p90": float(np.quantile(e, 0.9))}
    return out


def job_sweep(args):
    m, M, seed = args
    region, (tr, val, te) = setup(seed, m)
    X = train(region, ward(region, M), tr, seed)
    return {"m": m, "M": M, "seed": seed, "mse": float(mse(X, tr, te).mean())}


def job_floor(args):
    """Per-zone mean of ||grad F_i(x_i)||^2 (large-batch estimate) against the covariate heterogeneity H_M^2."""
    M, seed = args
    region, (tr, _, _) = setup(seed, 512)
    zones = ward(region, M)
    X = train(region, zones, tr, seed)
    rng = np.random.default_rng(seed + 77)
    big = [region.sample(np.arange(N), 4000, rng) for _ in range(3)]
    g = MODEL.meta_grad(X, *big, ALPHA)
    gn = np.sum(g ** 2, 1)
    dist = covariate_distances(region.cov)
    rows = []
    for z in np.unique(zones):
        mem = np.flatnonzero(zones == z)
        rows.append({"M": M, "seed": seed, "size": int(len(mem)), "H2": float(heterogeneity(dist, mem)),
                     "gap": float(gn[mem].mean())})
    return rows


def job_coldstart(args):
    seed, = args
    n_new = 30
    rng = np.random.default_rng(seed)
    full = Region(N + n_new, rng)
    region = full.subset(np.arange(N))
    tr = full.sample(np.arange(N), 32, rng)
    val = full.sample(np.arange(N), 50, rng)
    new = np.arange(N, N + n_new)
    adapt, test = full.sample(new, 5, rng), full.sample(new, 400, rng)
    _, eta, zones, X = select_zoning(region, tr, val, seed)
    Xg = train(region, np.zeros(N, int), tr, seed)
    zone_models = {z: X[zones == z].mean(0) for z in np.unique(zones)}
    # Keep the distance metric fixed when a new farm arrives.
    z_all = (full.cov - region.cov.mean(0)) / region.cov.std(0)
    out = {"seed": seed, "zones": int(len(zone_models))}

    def evaluate(inits):
        return float(personalized_mse(MODEL, inits, adapt, test, ALPHA).mean())

    cov_choice, geo_choice = [], []
    for i in new:
        dbar = {z: np.linalg.norm(z_all[np.flatnonzero(zones == z)] - z_all[i], axis=1).mean() for z in zone_models}
        cov_choice.append(zone_models[min(dbar, key=dbar.get)])
        nearest = np.argmin(np.linalg.norm(region.pos - full.pos[i], axis=1))
        geo_choice.append(zone_models[zones[nearest]])
    out["global"] = evaluate(np.tile(Xg.mean(0), (n_new, 1)))
    out["covariate"] = evaluate(np.array(cov_choice))
    out["nearest_farm"] = evaluate(np.array(geo_choice))
    per_zone = np.stack([personalized_mse(MODEL, np.tile(w, (n_new, 1)), adapt, test, ALPHA)
                         for w in zone_models.values()])
    out["oracle"] = float(per_zone.min(0).mean())
    return out


def job_network(args):
    topology, seed = args
    region, (tr, _, te) = setup(seed, 32)
    zones = np.zeros(N, int)
    kw = {}
    if topology == "server":
        kw["centralized"] = True
    elif topology == "hubs_capped":
        kw["net_kwargs"] = {"topology": "hubs", "hub_cap": 1.0}
    else:
        kw["net_kwargs"] = {"topology": topology}
    _, hist = train(region, zones, tr, seed, record_every=250, evaluate=lambda X: float(mse(X, tr, te).mean()), **kw)
    return {"topology": topology, "seed": seed, "curve": hist}


EXPERIMENTS = {
    "main": (job_main, [(m, s) for m in (8, 32, 128) for s in range(5)]),
    "roughsoil": (job_roughsoil, [(s,) for s in range(5)]),
    "sweep": (job_sweep, [(m, M, s) for m in (8, 32, 128) for M in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 50, 100)
                          for s in range(5)]),
    "floor": (job_floor, [(M, s) for M in (1, 2, 4, 8, 16, 32) for s in range(3)]),
    "coldstart": (job_coldstart, [(s,) for s in range(5)]),
    "network": (job_network, [(t, s) for t in ("server", "radio", "fixed", "hubs", "hubs_capped") for s in range(3)]),
}


def run(name):
    job, tasks = EXPERIMENTS[name]
    with Pool(min(12, len(tasks))) as pool:
        res = pool.map(job, tasks)
    if name == "floor":
        res = [row for rows in res for row in rows]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"{name}: {len(res)} records written")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (EXPERIMENTS if which == "all" else [which]):
        run(name)
