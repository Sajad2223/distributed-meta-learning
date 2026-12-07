"""Synthetic agro-climatic benchmark for zonal Per-PushPull (Section VI of the paper).

Farms sit in a square region. Each farm has public site covariates (latitude, soil available water
capacity, precipitation normal). A season's yield depends on weather and management through a response
whose coefficients vary smoothly with the covariates. A
farm-specific management habit that the covariates do not capture adds residual heterogeneity.
Each farm personalizes a small tanh network after one gradient step on its few local seasons.

All computations are vectorized over farms; the zonal algorithm runs every zone at once with
block-structured mixing matrices.
"""
import numpy as np

N_FEATURES = 5          # temperature anomaly, rain anomaly, heat-stress days, planting date, nitrogen rate
NOISE = 0.3             # standard deviation of the yield noise


# ----------------------------------------------------------------------------- farms and data

class Region:
    """Farm positions, public covariates, and the hidden management habit of each farm."""

    def __init__(self, n, rng, soil_bumps=6, soil_width=0.04):
        """soil_width is the squared length scale of the soil field; a small value gives field-scale variability."""
        self.n = n
        self.pos = rng.random((n, 2))
        centers, amps = rng.random((soil_bumps, 2)), rng.uniform(-1, 1, soil_bumps)
        awc = sum(a * np.exp(-np.sum((self.pos - c) ** 2, 1) / soil_width) for a, c in zip(amps, centers))
        awc = (awc - awc.min()) / (awc.max() - awc.min())
        rain = np.clip(0.75 * self.pos[:, 0] + 0.25 * rng.random(n), 0, 1)
        self.cov = np.stack([self.pos[:, 1], awc, rain], 1)          # latitude, soil water, rain normal
        self.habit = rng.normal(0.0, 0.6, n)                          # mean nitrogen rate, not observed

    def subset(self, idx):
        """The same region restricted to the farms in `idx`."""
        sub = object.__new__(Region)
        sub.n, sub.pos, sub.cov, sub.habit = len(idx), self.pos[idx], self.cov[idx], self.habit[idx]
        return sub

    def sample(self, idx, size, rng):
        """Draw `size` seasons for each farm in `idx`; returns X (len(idx), size, 5) and Y (len(idx), size)."""
        k = len(idx)
        t = rng.normal(size=(k, size))
        r = rng.normal(size=(k, size))
        h = 0.6 * t + 0.8 * rng.normal(size=(k, size))
        d = rng.normal(size=(k, size))
        nit = self.habit[idx, None] + 0.5 * rng.normal(size=(k, size))
        X = np.stack([t, r, h, d, nit], 2)
        lat, awc, rain = (self.cov[idx, j][:, None] for j in range(3))
        Y = (0.5 * awc + (1.0 - 2.0 * lat) * t + 1.2 * (1 - awc) * (1 - 0.5 * rain) * np.tanh(r)
             - (0.4 + 0.8 * (1 - awc)) * np.maximum(h, 0) ** 2 / 2 + (-0.3 - 0.4 * lat) * d
             + 0.6 * np.tanh(nit) + NOISE * rng.normal(size=(k, size)))
        return X, Y


# ----------------------------------------------------------------------------- model

class MLP:
    """One-hidden-layer tanh network, parameters stacked row-wise for all farms."""

    def __init__(self, hidden=16):
        self.H = hidden
        self.P = N_FEATURES * hidden + 2 * hidden + 1

    def init(self, rng):
        H = self.H
        w = np.zeros(self.P)
        w[:N_FEATURES * H] = rng.normal(0, 1 / np.sqrt(N_FEATURES), N_FEATURES * H)
        w[N_FEATURES * H + H:N_FEATURES * H + 2 * H] = rng.normal(0, 1 / np.sqrt(H), H)
        return w

    def _unpack(self, w):
        H, d = self.H, N_FEATURES
        return (w[:, :d * H].reshape(-1, H, d), w[:, d * H:d * H + H],
                w[:, d * H + H:d * H + 2 * H], w[:, -1])

    def predict(self, w, X):
        W1, b1, W2, b2 = self._unpack(w)
        A = np.tanh(np.einsum('nhd,nbd->nbh', W1, X) + b1[:, None, :])
        return np.einsum('nbh,nh->nb', A, W2) + b2[:, None]

    def loss(self, w, X, Y):
        return 0.5 * np.mean((self.predict(w, X) - Y) ** 2, axis=1)

    def grad(self, w, X, Y):
        W1, b1, W2, b2 = self._unpack(w)
        A = np.tanh(np.einsum('nhd,nbd->nbh', W1, X) + b1[:, None, :])
        err = (np.einsum('nbh,nh->nb', A, W2) + b2[:, None] - Y) / X.shape[1]
        gZ = err[:, :, None] * W2[:, None, :] * (1 - A ** 2)
        return np.concatenate([np.einsum('nbh,nbd->nhd', gZ, X).reshape(len(w), -1), gZ.sum(1),
                               np.einsum('nb,nbh->nh', err, A), err.sum(1)[:, None]], 1)

    def meta_grad(self, w, b1, b2, b3, alpha, eps=1e-5):
        """Hessian-free Per-FedAvg oracle: (I - alpha H(w; D'')) grad f(w - alpha grad f(w; D); D')."""
        g2 = self.grad(w - alpha * self.grad(w, *b1), *b2)
        if alpha == 0:
            return g2
        hv = (self.grad(w + eps * g2, *b3) - self.grad(w - eps * g2, *b3)) / (2 * eps)
        return g2 - alpha * hv


# ----------------------------------------------------------------------------- network

def equal_split(A):
    """Row-stochastic pull weights and column-stochastic push weights from a 0/1 adjacency (A[i,j]: j -> i)."""
    As = A + np.eye(len(A))
    return As / As.sum(1, keepdims=True), As / As.sum(0, keepdims=True)


class Network:
    """Directed time-varying radio links restricted to zones, plus a sparse scheduled backbone.

    Each step every farm draws a transmit radius, so links are one-way, and each link is up with probability
    `p_up`. Every `Q` steps a directed ring through each zone (for example, a cooperative's cellular uplink)
    guarantees Q-joint strong connectivity inside every zone. topology="fixed" freezes one draw of
    the radio links (with the ring); topology="hubs" replaces the radio links by a broadcast hub per zone whose
    role alternates between two farms (Example 1).
    """

    def __init__(self, region, zones, rng, r_lo=0.08, r_hi=0.25, p_up=0.8, Q=4, topology="radio", hub_cap=None):
        self.n, self.Q, self.p_up, self.topology, self.hub_cap = region.n, Q, p_up, topology, hub_cap
        self.r = (r_lo, r_hi)
        self.dist = np.linalg.norm(region.pos[:, None] - region.pos[None], axis=2)
        self.same = zones[:, None] == zones[None, :]
        self.rings = []
        for z in np.unique(zones):
            members = rng.permutation(np.flatnonzero(zones == z))
            if len(members) > 1:
                self.rings.append(members)
        self.zones = zones

    def step(self, k, rng):
        n = self.n
        if self.topology == "hubs":
            A = np.zeros((n, n))
            hubs = []
            for ring in self.rings:
                h = ring[k % 2]
                A[np.ix_(ring, [h])] = 1
                A[ring[(np.arange(len(ring)) + 1) % len(ring)], ring] = 1
                hubs.append((ring, h))
            np.fill_diagonal(A, 0)
            R, C = equal_split(A)
            if self.hub_cap is not None:
                for ring, h in hubs:
                    for i in ring:
                        if i != h and A[i, h]:
                            others = [j for j in np.flatnonzero(A[i]) if j != h] + [i]
                            R[i] = 0
                            R[i, h] = self.hub_cap / len(ring)
                            R[i, others] += (1 - R[i, h]) / len(others)
            return R, C
        if self.topology == "fixed":
            if not hasattr(self, "_fixed"):
                radius = rng.uniform(*self.r, n)
                A = ((self.dist <= radius[None, :]) & self.same).astype(float)
                for ring in self.rings:
                    A[ring[(np.arange(len(ring)) + 1) % len(ring)], ring] = 1
                np.fill_diagonal(A, 0)
                self._fixed = equal_split(A)
            return self._fixed
        radius = rng.uniform(*self.r, n)
        A = ((self.dist <= radius[None, :]) & (rng.random((n, n)) < self.p_up) & self.same).astype(float)
        if k % self.Q == 0:
            for ring in self.rings:
                A[ring[(np.arange(len(ring)) + 1) % len(ring)], ring] = 1
        np.fill_diagonal(A, 0)
        return equal_split(A)


# ----------------------------------------------------------------------------- training

def per_pushpull(region, zones, train, model, rng, alpha=0.1, beta=0.05, K=3000, batch=10,
                 centralized=False, net_kwargs=None, record_every=0, evaluate=None):
    """Run Per-PushPull in every zone simultaneously. Returns the final local copies X (n, P).

    centralized=True replaces the network by exact averaging inside each zone (Per-FedAvg with a server
    per zone, full participation, one local step). alpha=0 gives push-pull SGD (FedAvg-style training).
    """
    n = region.n
    Xtr, Ytr = train
    m = Xtr.shape[1]
    net = None if centralized else Network(region, zones, rng, **(net_kwargs or {}))
    if centralized:
        Z = (zones[:, None] == zones[None, :]).astype(float)
        Javg = Z / Z.sum(1, keepdims=True)
    X = np.tile(model.init(rng), (n, 1))
    rows = np.arange(n)[:, None]

    def batches():
        out = []
        for _ in range(3):
            idx = rng.integers(0, m, size=(n, batch))
            out.append((Xtr[rows, idx], Ytr[rows, idx]))
        return out

    G = model.meta_grad(X, *batches(), alpha)
    Y = G.copy()
    history = []
    for k in range(K):
        if centralized:
            X = Javg @ (X - beta * G)
            G = model.meta_grad(X, *batches(), alpha)
        else:
            R, C = net.step(k, rng)
            X = R @ (X - beta * Y)
            G_new = model.meta_grad(X, *batches(), alpha)
            Y = C @ Y + G_new - G
            G = G_new
        if record_every and (k + 1) % record_every == 0 and evaluate is not None:
            history.append((k + 1, evaluate(X)))
    return (X, history) if record_every else X


def personalized_mse(model, X, train, test, alpha, adapt_size=None):
    """Mean squared error on fresh test seasons after one local gradient step on the farm's own seasons."""
    Xtr, Ytr = train
    if adapt_size is not None:
        Xtr, Ytr = Xtr[:, :adapt_size], Ytr[:, :adapt_size]
    theta = X - alpha * model.grad(X, Xtr, Ytr)
    return 2 * model.loss(theta, *test)


# ----------------------------------------------------------------------------- zoning

def covariate_distances(cov):
    z = (cov - cov.mean(0)) / cov.std(0)
    return np.linalg.norm(z[:, None] - z[None], axis=2)


def heterogeneity(dist, members):
    """H~_M^2 = mean_i (mean_j delta_ij)^2 over the zone, in standardized covariate units."""
    sub = dist[np.ix_(members, members)]
    return np.mean(sub.mean(1) ** 2)


def greedy_zoning(dist, eta):
    """Greedily merge the pair giving the largest decrease in the zoning criterion."""
    zones = [[i] for i in range(len(dist))]
    cost = lambda mem: np.sqrt(len(mem)) + eta * len(mem) * heterogeneity(dist, mem)
    costs = [cost(z) for z in zones]
    while len(zones) > 1:
        best, pair = 0.0, None
        for a in range(len(zones)):
            for b in range(a + 1, len(zones)):
                merged = zones[a] + zones[b]
                change = cost(merged) - costs[a] - costs[b]
                if change < best:
                    best, pair = change, (a, b)
        if pair is None:
            break
        a, b = pair
        zones[a] = zones[a] + zones[b]
        costs[a] = cost(zones[a])
        del zones[b], costs[b]
    labels = np.empty(len(dist), int)
    for z, mem in enumerate(zones):
        labels[mem] = z
    return labels
