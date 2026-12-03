"""Preprocessing, FedAvg / FedProx / centralized / local-only training."""
import numpy as np
from sklearn.metrics import f1_score
from .model import MLP


class Preproc:
    """Median imputation + standardisation, fit on training rows only (clipped to +-10 sd)."""

    def fit(self, X):
        X = np.where(np.isfinite(X), X, np.nan)
        self.med = np.nan_to_num(np.nanmedian(X, axis=0))
        Xi = np.where(np.isnan(X), self.med, X)
        self.mu = Xi.mean(0)
        self.sd = Xi.std(0)
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def transform(self, X):
        X = np.where(np.isfinite(X), X, np.nan)
        Xi = np.where(np.isnan(X), self.med, X)
        return np.clip((Xi - self.mu) / self.sd, -10, 10)


def class_weights(y, n_classes):
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    present = cnt > 0
    w[present] = 1.0 / cnt[present]
    w[present] /= w[present].mean()
    return w


def macro_f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


def _init(n_in, cfg, n_out, seed):
    return MLP(n_in, cfg.hidden, n_out, np.random.default_rng(seed))


def train_federated(clients, val, n_out, cw, cfg, seed, mu=0.0):
    """clients: list of (X, y). val: (X, y). Returns best-on-validation global weights."""
    rng = np.random.default_rng(seed + 1)
    glob = _init(clients[0][0].shape[1], cfg, n_out, seed)
    best_w, best_f = glob.get(), -1.0
    sizes = np.array([len(c[1]) for c in clients], dtype=float)
    wts = sizes / sizes.sum()
    local = _init(clients[0][0].shape[1], cfg, n_out, seed)
    for r in range(cfg.rounds):
        ref = glob.get()
        agg = {k: np.zeros_like(v) for k, v in ref.items()}
        for (X, y), wk in zip(clients, wts):
            if len(y) == 0:
                continue
            local.set(ref)
            local.local_train(X, y, cw, cfg.local_epochs, cfg.batch_size, cfg.lr, rng,
                              prox_mu=mu, ref=ref)
            for k in agg:
                agg[k] += wk * local.p[k]
        glob.set(agg)
        f = macro_f1(val[1], glob.proba(val[0]).argmax(1))
        if f > best_f:
            best_f, best_w = f, glob.get()
    glob.set(best_w)
    return glob


def train_centralized(X, y, val, n_out, cw, cfg, seed):
    return train_federated([(X, y)], val, n_out, cw, cfg, seed)
