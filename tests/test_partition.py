import numpy as np, pandas as pd
from heteroflow.config import Config
from heteroflow import partition as P


def toy(n=6000, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "label": r.choice(list("abcd"), n), "service": r.choice(["x", "y", "z"], n),
        "device": r.integers(0, 200, n).astype(str), "period": r.integers(0, 5, n),
        "t_rank": r.permutation(n)})


def test_jsd_bounds():
    assert P._jsd(np.array([1., 0]), np.array([0, 1.])) == 1.0 or abs(P._jsd(np.array([1., 0]), np.array([0, 1.])) - 1) < 1e-9
    assert P._jsd(np.ones(3), np.ones(3)) < 1e-12


def test_joint_exclusive_feasible_and_improves():
    df = toy(); cfg = Config(opt_steps=1500, min_silo_rows=500)
    silo, assign, init_rows, info = P.joint_partition(df, cfg, 1)
    assert (pd.Series(silo).groupby(df["device"].values).nunique() == 1).all()
    sizes = np.bincount(silo, minlength=4)
    assert P.feasible(sizes, cfg.min_silo_rows, cfg.max_size_ratio)
    dev, _ = P.device_only_partition(df, 4)
    J0 = P.objective(P.axis_tables(df, dev, 4), cfg.cv_penalty)[0]
    assert info["objective"] >= J0


def test_closed_split_coverage():
    df = toy(); silo = np.random.default_rng(0).integers(0, 4, len(df))
    sp = P.closed_set_split(df, silo, 4)
    assert set(df.label[sp == 2]) <= set(df.label[sp == 0])
