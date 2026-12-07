"""Effective zone size n_eff of Per-PushPull: numerical study for Section V-E of the paper.

Usage:
    python3 neff_study.py families      # Table: noise-averaging efficiency n_eff^avg / n per graph family
    python3 neff_study.py simulate      # Table: n_eff measured from stochastic push-pull vs. predicted from omega

Conventions follow the paper: A[i, j] = 1 means agent i receives from agent j at that step.
R_k is row stochastic (receiver-side weights), C_k is column stochastic (sender-side weights).
"""
import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"


def save(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1))


# ----------------------------------------------------------------------------- weights and graphs

def weights(A):
    """Equal-split weights: R_k averages over in-neighbors and self, C_k splits over out-neighbors and self."""
    n = A.shape[0]
    As = A + np.eye(n)
    return As / As.sum(1, keepdims=True), As / As.sum(0, keepdims=True)


def capped_pull(A, h, cap):
    """Row-stochastic R in which every receiver of hub h puts weight `cap` on the hub's message."""
    n = A.shape[0]
    R = np.zeros((n, n))
    for i in range(n):
        others = [j for j in range(n) if A[i, j] and j != h] + [i]
        if A[i, h] and i != h:
            R[i, h] = cap
            R[i, others] += (1 - cap) / len(others)
        else:
            R[i, others] += 1 / len(others)
    return R


def erdos_renyi(n, p, rng, ring=False):
    A = (rng.random((n, n)) < p).astype(float)
    np.fill_diagonal(A, 0)
    if ring:
        A[(np.arange(n) + 1) % n, np.arange(n)] = 1
    return A


def hub_graph(n, h):
    """Directed ring plus agent h broadcasting to everyone."""
    A = np.zeros((n, n))
    A[:, h] = 1
    A[(np.arange(n) + 1) % n, np.arange(n)] = 1
    np.fill_diagonal(A, 0)
    return A


def families(n, T, rng):
    """Graph sequences (lists of (R_k, C_k)) used in the paper's table."""
    p = min(1.0, 2 * np.log(n) / n)
    pos = rng.random((n, 2))
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)

    def radius_graph(k):
        r = rng.uniform(0.15, 0.6, n)                    # each agent draws its own transmit radius
        A = (dist <= r[None, :]).astype(float)
        np.fill_diagonal(A, 0)
        if k % 4 == 0:
            A[(np.arange(n) + 1) % n, np.arange(n)] = 1
        return A

    G_static = erdos_renyi(n, p, rng, ring=True)
    G1, G2 = erdos_renyi(n, p, rng, ring=True), erdos_renyi(n, p, rng, ring=True)
    segments = {d: [erdos_renyi(n, p, rng, ring=True) for _ in range(T // d + 1)] for d in (10, 100)}
    seqs = {
        "fixed ER graph": [G_static] * T,
        "i.i.d. ER each step": [erdos_renyi(n, p, rng, ring=(k % 4 == 0)) for k in range(T)],
        "i.i.d. broadcast radius": [radius_graph(k) for k in range(T)],
        "two ER graphs alternating": [G1 if k % 2 == 0 else G2 for k in range(T)],
        "ER, switch every 10 steps": [segments[10][k // 10] for k in range(T)],
        "ER, switch every 100 steps": [segments[100][k // 100] for k in range(T)],
        "two hubs alternating": [hub_graph(n, k % 2) for k in range(T)],
        "hub rotating over all agents": [hub_graph(n, k % n) for k in range(T)],
    }
    out = {name: [weights(A) for A in As] for name, As in seqs.items()}
    hubs = [hub_graph(n, k % 2) for k in range(T)]
    out["two hubs alternating, pull weight on hub capped at 1/n"] = [
        (capped_pull(A, k % 2, 1.0 / n), weights(A)[1]) for k, A in enumerate(hubs)]
    return out


# ----------------------------------------------------------------------------- noise weights

def noise_weights(seq, K):
    """Return pi_s, v_s, a_s = pi_s^T v_s and omega_s for s < K (Proposition on the structure of omega).

    Psi is computed by the backward recursion Psi_s = C_s^T Psi_{s+1} + (pi_s - a_s 1), started at zero far in
    the future; omega_s = pi_s + (C_s - I)^T Psi_{s+1}. The sequence must extend well beyond K.
    """
    T, n = len(seq), seq[0][0].shape[0]
    one = np.ones(n)
    v = [one / n]
    for _, C in seq:
        v.append(C @ v[-1])
    pi = [None] * (T + 1)
    pi[T] = one / n
    for k in reversed(range(T)):
        pi[k] = seq[k][0].T @ pi[k + 1]
    a = np.array([pi[k] @ v[k] for k in range(T)])
    Psi = np.zeros(n)
    omega = [None] * T
    for s in reversed(range(T)):
        C = seq[s][1]
        omega[s] = pi[s] + (C - np.eye(n)).T @ Psi
        Psi = C.T @ Psi + (pi[s] - a[s] * one)
    return pi[:K], v[:K], a[:K], omega[:K]


def efficiency(seq, K):
    """n_eff^avg = mean (n a_s)^2 / mean ||omega_s||^2 and nbar_eff = (n min a)^2 / mean ||omega_s||^2."""
    n = seq[0][0].shape[0]
    _, _, a, om = noise_weights(seq, K)
    om2 = np.array([w @ w for w in om])
    return np.mean((n * a) ** 2) / np.mean(om2), (n * a.min()) ** 2 / np.mean(om2)


# ----------------------------------------------------------------------------- push-pull simulation

def simulate(seq, btil_target, burn=3000, K=30000, d=20, sigma=1.0, seed=0):
    """Compare a steady-state MSE diagnostic on a noisy quadratic with the graph weight statistic.

    btil_target fixes the mean drift stepsize beta * n * mean(a_k) on the measurement window.
    The MSE diagnostic uses the first-order centralized quadratic normalization.
    """
    rng = np.random.default_rng(seed)
    n = seq[0][0].shape[0]
    pi, _, a, om = noise_weights(seq, burn + K)
    beta = btil_target / (n * a[burn:].mean())
    b = rng.normal(size=(n, d))
    xstar = b.mean(0)
    X = np.zeros((n, d))
    G = X - b + sigma * rng.normal(size=(n, d))
    Y = G.copy()
    err = 0.0
    for k in range(burn + K):
        if k >= burn:
            err += np.sum((X.T @ pi[k] - xstar) ** 2)
        R, C = seq[k]
        X = R @ (X - beta * Y)
        G_new = X - b + sigma * rng.normal(size=(n, d))
        Y = C @ Y + G_new - G
        G = G_new
    btil = beta * n * a[burn:].mean()
    om2 = np.array([w @ w for w in om[burn:]])
    return btil * d * sigma ** 2 / (2 * err / K), np.mean((n * a[burn:]) ** 2) / np.mean(om2)


# ----------------------------------------------------------------------------- tables

def table_families(sizes=(8, 16, 32, 64), K=400, tail=2500):
    rows = {}
    for n in sizes:
        for name, seq in families(n, K + tail, np.random.default_rng(n)).items():
            rows.setdefault(name, []).append(efficiency(seq, K)[0] / n)
    save("neff_families", {"sizes": list(sizes), "rows": rows})
    print("n_eff^avg / n for n = " + ", ".join(map(str, sizes)))
    for name, vals in rows.items():
        print(f"{name:55s} " + " ".join(f"{v:6.3f}" for v in vals))


def table_simulation(sizes=(8, 16, 32, 64)):
    out = []
    print("measured n_eff (push-pull) / predicted n_eff^avg, effective stepsize 0.05")
    for n in sizes:
        rng = np.random.default_rng(100 + n)
        T = 3000 + 30000 + 2500
        p = min(1.0, 2 * np.log(n) / n)
        cases = {
            "fixed ER graph": [weights(erdos_renyi(n, p, np.random.default_rng(7), ring=True))] * T,
            "i.i.d. ER each step": [weights(erdos_renyi(n, p, rng, ring=(k % 4 == 0))) for k in range(T)],
            "two hubs alternating": [weights(hub_graph(n, k % 2)) for k in range(T)],
        }
        for name, seq in cases.items():
            m, pr = simulate(seq, 0.05)
            out.append({"n": n, "case": name, "btil": 0.05, "measured": m, "predicted": pr})
            print(f"n={n:3d} {name:22s} measured {m:7.2f}  predicted {pr:7.2f}")
    print("two hubs alternating, smaller effective stepsizes")
    for n in (16, 32):
        T = 3000 + 80000 + 2500
        seq = [weights(hub_graph(n, k % 2)) for k in range(T)]
        for bt in (0.0125, 0.003):
            m, pr = simulate(seq, bt, K=80000)
            out.append({"n": n, "case": "two hubs alternating", "btil": bt, "measured": m, "predicted": pr})
            print(f"n={n:3d} btil={bt:6.4f} measured {m:7.2f}  predicted {pr:7.2f}")
    save("neff_simulate", out)


def erdos_renyi_ring(n, p, rng):
    """Model of the random-digraph corollary: Bernoulli(p) edges plus a directed ring at every step."""
    A = erdos_renyi(n, p, rng)
    A[(np.arange(n) + 1) % n, np.arange(n)] = 1
    return A


def balance_bound(seq):
    """Evaluate the infinite-horizon formula using maxima observed on this finite sequence."""
    n = seq[0][0].shape[0]
    J, one = np.ones((n, n)) / n, np.ones(n)
    sigma = max(max(np.linalg.norm(R - J, 2), np.linalg.norm(C - J, 2)) for R, C in seq)
    eps_R = max(np.linalg.norm(R.T @ one - one) for R, _ in seq) / np.sqrt(n)
    eps_C = max(np.linalg.norm(C @ one - one) for _, C in seq) / np.sqrt(n)
    if sigma >= 1:
        return sigma, eps_R, float("nan")
    A = 1 / (1 - sigma)
    nu = 1 + (A * eps_C) ** 2
    delta = A * A * eps_R * eps_C
    E = A * eps_R * (1 + (1 + sigma) * A * nu)
    return sigma, eps_R, (1 - delta) ** 2 / (1 + E) ** 2 if delta < 1 else float("nan")


def table_balance(sizes=(64, 128), probs=(0.15, 0.3, 0.6), K=300, tail=400):
    print("random digraphs (Bernoulli edges + ring): sigma, eps_R, plug-in diagnostic, estimated nbar_eff/n")
    for n in sizes:
        for p in probs:
            seq = [weights(erdos_renyi_ring(n, p, np.random.default_rng(int(1000 * p) + n + k)))
                   for k in range(K + tail)]
            _, _, a, om = noise_weights(seq, K)
            nbar = (n * a.min()) ** 2 / np.mean([w @ w for w in om])
            sigma, eps_R, b = balance_bound(seq)
            print(f"n={n:4d} p={p:4.2f} np/ln n={n * p / np.log(n):6.2f} sigma={sigma:5.3f} "
                  f"eps_R={eps_R:5.3f} diagnostic={b:6.3f} estimated={nbar / n:6.3f}")


def sparse_stats(n, p, K=200, tail=300, seed=0):
    """Streaming version of noise_weights for large n: matrices are regenerated from per-step seeds.

    Returns (sigma, eps_R, eps_C, min degree / m, nbar_eff / n), where sigma is the largest
    max(||R_k - J||, ||C_k - J||) over all K + tail steps.
    """
    T = K + tail
    one, J = np.ones(n), np.ones((n, n)) / n
    m = (n - 2) * p

    def step(k):
        A = erdos_renyi_ring(n, p, np.random.default_rng([seed, n, k]))
        return A, weights(A)

    v = [one / n]
    sigma, eps_R, eps_C, min_deg = 0.0, 0.0, 0.0, np.inf
    for k in range(T):
        A, (R, C) = step(k)
        v.append(C @ v[-1])
        eps_R = max(eps_R, np.linalg.norm(R.T @ one - one) / np.sqrt(n))
        eps_C = max(eps_C, np.linalg.norm(C @ one - one) / np.sqrt(n))
        min_deg = min(min_deg, A.sum(1).min() - 1, A.sum(0).min() - 1)   # Bernoulli edges only
        sigma = max(sigma, np.linalg.norm(R - J, 2), np.linalg.norm(C - J, 2))
    pi, Psi = one / n, np.zeros(n)
    a, om2 = np.zeros(K), np.zeros(K)
    for s in reversed(range(T)):
        _, (R, C) = step(s)
        pi = R.T @ pi
        a_s = pi @ v[s]
        if s < K:
            w = pi + (C - np.eye(n)).T @ Psi
            a[s], om2[s] = a_s, w @ w
        Psi = C.T @ Psi + (pi - a_s * one)
    return sigma, eps_R, eps_C, min_deg / m, (n * a.min()) ** 2 / om2.mean() / n


def table_sparse(sizes=(64, 128, 256, 512), consts=(2.0, 5.0)):
    out = []
    print("sparse regime m = (n-2)p = c ln n: sigma, eps_R and 1 - nbar/n, each also scaled by sqrt(m)")
    for c in consts:
        for n in sizes:
            p = c * np.log(n) / (n - 2)
            m = c * np.log(n)
            sig, eR, eC, md, nb = sparse_stats(n, p)
            out.append({"c": c, "n": n, "m": m, "sigma": sig, "eps_R": eR, "eps_C": eC, "nbar": nb})
            print(f"c={c:3.1f} n={n:4d} m={m:5.1f} sigma={sig:5.3f} (x sqrt m: {sig * np.sqrt(m):5.2f}) "
                  f"eps_R={eR:5.3f} (x sqrt m: {eR * np.sqrt(m):5.2f}) eps_C={eC:5.3f} "
                  f"min deg/m={md:4.2f} nbar/n={nb:5.3f} (1-nbar/n) x sqrt m: {(1 - nb) * np.sqrt(m):5.2f}")
    save("neff_sparse", out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "families"
    {"families": table_families, "simulate": table_simulation, "balance": table_balance,
     "sparse": table_sparse}[which]()
