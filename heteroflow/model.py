"""Numpy MLP (39 -> 96 ReLU -> softmax) with class-weighted CE, Adam, optional FedProx term."""
import numpy as np


class MLP:
    def __init__(self, n_in, n_hidden, n_out, rng):
        self.p = {
            "W1": rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden)),
            "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, n_out)),
            "b2": np.zeros(n_out),
        }

    def get(self):
        return {k: v.copy() for k, v in self.p.items()}

    def set(self, w):
        self.p = {k: v.copy() for k, v in w.items()}

    def logits(self, X):
        h = np.maximum(X @ self.p["W1"] + self.p["b1"], 0)
        return h @ self.p["W2"] + self.p["b2"]

    def proba(self, X, bs=8192):
        out = []
        for i in range(0, len(X), bs):
            z = self.logits(X[i:i + bs])
            z -= z.max(1, keepdims=True)
            e = np.exp(z)
            out.append(e / e.sum(1, keepdims=True))
        return np.vstack(out)

    def local_train(self, X, y, cw, epochs, bs, lr, rng, prox_mu=0.0, ref=None):
        """Adam (state reset every call). cw: per-class weights. Returns self."""
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        t = 0
        n = len(X)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                xb, yb = X[b], y[b]
                h = np.maximum(xb @ self.p["W1"] + self.p["b1"], 0)
                z = h @ self.p["W2"] + self.p["b2"]
                z -= z.max(1, keepdims=True)
                pr = np.exp(z)
                pr /= pr.sum(1, keepdims=True)
                sw = cw[yb]
                dz = pr
                dz[np.arange(len(b)), yb] -= 1.0
                dz *= (sw / len(b))[:, None]          # weighted mean CE
                g = {"W2": h.T @ dz, "b2": dz.sum(0)}
                dh = dz @ self.p["W2"].T
                dh[h <= 0] = 0
                g["W1"] = xb.T @ dh
                g["b1"] = dh.sum(0)
                if prox_mu > 0:
                    for k in g:
                        g[k] = g[k] + prox_mu * (self.p[k] - ref[k])
                t += 1
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v2[k] / (1 - 0.999 ** t)
                    self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return self
