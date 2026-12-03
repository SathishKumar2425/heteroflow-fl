"""Partition construction: IID, label/service/time Dirichlet skew, device-only LPT, joint optimizer."""
import numpy as np
import pandas as pd

EPS = 1e-12


def _jsd(p, q):
    """Jensen-Shannon divergence, base 2 (range [0, 1])."""
    p = p / max(p.sum(), EPS)
    q = q / max(q.sum(), EPS)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def axis_tables(df, silo, K):
    """Contingency tables (K x categories) for class, service, period."""
    out = {}
    for axis, col in (("class", "label"), ("service", "service"), ("time", "period")):
        codes, cats = pd.factorize(df[col], sort=True)
        T = np.zeros((K, len(cats)))
        np.add.at(T, (silo, codes), 1)
        out[axis] = T
    return out


def heterogeneity(tables):
    """H_a = (1/K) sum_k JSD[p(k,a) || p(a)] for each axis (Eq. 1)."""
    H = {}
    for a, T in tables.items():
        g = T.sum(0)
        H[a] = float(np.mean([_jsd(T[k], g) for k in range(T.shape[0])]))
    return H


def quantity_cv(sizes):
    sizes = np.asarray(sizes, dtype=float)
    return float(sizes.std() / sizes.mean())


def objective(tables, cv_penalty):
    H = heterogeneity(tables)
    sizes = tables["class"].sum(1)
    return H["class"] + H["service"] + H["time"] - cv_penalty * quantity_cv(sizes), H


def feasible(sizes, min_rows, max_ratio):
    return sizes.min() >= min_rows and sizes.max() / max(sizes.min(), 1) <= max_ratio


# ---------------------------------------------------------------- baselines
def iid_partition(n, K, rng):
    perm = rng.permutation(n)
    silo = np.empty(n, dtype=np.int64)
    for k, chunk in enumerate(np.array_split(perm, K)):
        silo[chunk] = k
    return silo


def dirichlet_equal_partition(groups, K, alpha, rng):
    """Skew the distribution of `groups` across K clients while keeping client sizes equal."""
    codes, cats = pd.factorize(groups, sort=True)
    P = rng.dirichlet(alpha * np.ones(K), size=len(cats))
    n = len(codes)
    cap = np.array([len(c) for c in np.array_split(np.arange(n), K)])
    silo = np.empty(n, dtype=np.int64)
    u = rng.random(n)
    for i in rng.permutation(n):
        w = P[codes[i]] * (cap > 0) + EPS * (cap > 0)
        c = np.cumsum(w)
        k = int(np.searchsorted(c, u[i] * c[-1]))
        k = min(k, K - 1)
        silo[i] = k
        cap[k] -= 1
    return silo


def device_tables(df, K_dummy=None):
    dcodes, devs = pd.factorize(df["device"], sort=True)
    D = len(devs)
    tabs = {}
    for axis, col in (("class", "label"), ("service", "service"), ("time", "period")):
        codes, cats = pd.factorize(df[col], sort=True)
        T = np.zeros((D, len(cats)))
        np.add.at(T, (dcodes, codes), 1)
        tabs[axis] = T
    return dcodes, devs, tabs


def lpt_device_assignment(sizes, K):
    """Longest-processing-time balancing: biggest device first onto the smallest silo."""
    assign = np.zeros(len(sizes), dtype=np.int64)
    load = np.zeros(K)
    for d in np.argsort(-sizes, kind="stable"):
        k = int(np.argmin(load))
        assign[d] = k
        load[k] += sizes[d]
    return assign


def device_only_partition(df, K):
    dcodes, devs, tabs = device_tables(df)
    sizes = tabs["class"].sum(1)
    assign = lpt_device_assignment(sizes, K)
    return assign[dcodes], assign


def joint_partition(df, cfg, seed):
    """Device-exclusive optimizer over class/service/time JSD with quantity penalty (Eq. 2).

    Starts from the device-only LPT map and proposes seeded single-device moves and
    two-device swaps; a proposal is accepted only if feasible and J strictly improves.
    """
    K = cfg.n_silos
    rng = np.random.default_rng(seed)
    dcodes, devs, dt = device_tables(df)
    D = len(devs)
    dsize = dt["class"].sum(1)
    assign = lpt_device_assignment(dsize, K)
    init_assign = assign.copy()
    axes = ("class", "service", "time")
    S = {a: np.zeros((K, dt[a].shape[1])) for a in axes}
    for a in axes:
        np.add.at(S[a], assign, dt[a])
    cur_J, _ = objective(S, cfg.cv_penalty)
    p_size = dsize / dsize.sum()
    accepted = 0
    for step in range(cfg.opt_steps):
        d = int(rng.choice(D, p=p_size)) if rng.random() < 0.5 else int(rng.integers(D))
        k_to = int(rng.integers(K))
        k_from = int(assign[d])
        if k_to == k_from:
            continue
        e = -1
        if rng.random() < 0.5:   # swap with a device currently in k_to
            for _ in range(50):
                c = int(rng.integers(D))
                if assign[c] == k_to:
                    e = c
                    break
        for a in axes:
            S[a][k_from] -= dt[a][d]
            S[a][k_to] += dt[a][d]
            if e >= 0:
                S[a][k_to] -= dt[a][e]
                S[a][k_from] += dt[a][e]
        sizes = S["class"].sum(1)
        ok = feasible(sizes, cfg.min_silo_rows, cfg.max_size_ratio)
        new_J = objective(S, cfg.cv_penalty)[0] if ok else -np.inf
        if ok and new_J > cur_J + 1e-12:
            cur_J = new_J
            assign[d] = k_to
            if e >= 0:
                assign[e] = k_from
            accepted += 1
        else:
            for a in axes:
                S[a][k_from] += dt[a][d]
                S[a][k_to] -= dt[a][d]
                if e >= 0:
                    S[a][k_to] += dt[a][e]
                    S[a][k_from] -= dt[a][e]
    info = {"objective": float(cur_J), "accepted_moves": accepted,
            "changed_device_frac": float(np.mean(assign != init_assign)),
            "changed_row_frac": float(np.mean(assign[dcodes] != init_assign[dcodes]))}
    return assign[dcodes], assign, init_assign[dcodes], info


# ---------------------------------------------------------------- splits
def closed_set_split(df, silo, K):
    """Per silo-class group: chronological 70/15/15. Returns array of 0=train,1=val,2=test."""
    split = np.zeros(len(df), dtype=np.int8)
    t_rank = df["t_rank"].to_numpy()
    lab = pd.factorize(df["label"], sort=True)[0]
    key = silo.astype(np.int64) * 1000 + lab
    order = np.lexsort((t_rank, key))
    ks = key[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    for g in np.split(order, bounds):
        n = len(g)
        if n == 1:
            ntr, nva = 1, 0
        elif n == 2:
            ntr, nva = 1, 0
        else:
            ntr = int(np.clip(round(0.70 * n), 1, n - 2))
            nva = int(np.clip(round(0.15 * n), 1, n - ntr - 1))
        split[g[ntr:ntr + nva]] = 1
        split[g[ntr + nva:]] = 2
    return split


def strict_future_split(df, silo, K):
    """Per silo sort by time; global 70/15/15 cuts (unseen classes allowed in test)."""
    split = np.zeros(len(df), dtype=np.int8)
    t_rank = df["t_rank"].to_numpy()
    for k in range(K):
        idx = np.flatnonzero(silo == k)
        idx = idx[np.argsort(t_rank[idx], kind="stable")]
        n = len(idx)
        a, b = int(round(0.70 * n)), int(round(0.85 * n))
        split[idx[a:b]] = 1
        split[idx[b:]] = 2
    return split
