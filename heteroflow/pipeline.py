"""End-to-end experiment: audit, partitions, gates, closed-set and strict-future runs."""
import hashlib, json, os, platform, sys, time
import numpy as np
import pandas as pd
from . import partition as P
from .data import load_and_prepare
from .fed import Preproc, class_weights, train_federated, train_centralized, macro_f1
from .metrics import closed_metrics, macro_auroc_ovr, ci95, paired_tests
from sklearn.metrics import balanced_accuracy_score

SCENARIOS = ["IID", "Label", "Service", "Temporal", "Device", "Joint"]


def build_partitions(df, cfg, seed):
    K, n = cfg.n_silos, len(df)
    rng = np.random.default_rng(seed)
    parts = {}
    parts["IID"] = P.iid_partition(n, K, rng)
    parts["Label"] = P.dirichlet_equal_partition(df["label"].to_numpy(), K, cfg.dirichlet_alpha_label, rng)
    parts["Service"] = P.dirichlet_equal_partition(df["service"].to_numpy(), K, cfg.dirichlet_alpha_service, rng)
    parts["Temporal"] = P.dirichlet_equal_partition(df["period"].to_numpy(), K, cfg.dirichlet_alpha_time, rng)
    parts["Device"], dev_assign = P.device_only_partition(df, K)
    joint, jassign, dev_init_rows, info = P.joint_partition(df, cfg, seed)
    parts["Joint"] = joint
    return parts, info


def partition_audit(df, parts, info, cfg):
    K = cfg.n_silos
    out = {}
    for name, silo in parts.items():
        tabs = P.axis_tables(df, silo, K)
        H = P.heterogeneity(tabs)
        sizes = tabs["class"].sum(1).astype(int)
        out[name] = {"H_class": H["class"], "H_service": H["service"], "H_time": H["time"],
                     "sizes": sizes.tolist(), "ratio": float(sizes.max() / max(sizes.min(), 1)),
                     "cv": P.quantity_cv(sizes)}
    dev_ok = df.groupby("device")  # exclusivity checked below per scenario
    for name in ("Device", "Joint"):
        nun = pd.Series(parts[name]).groupby(df["device"].to_numpy()).nunique()
        out[name]["device_exclusivity"] = float((nun == 1).mean())
    out["Joint"]["max_axis_jsd_gap_vs_device"] = max(
        abs(out["Joint"][k] - out["Device"][k]) for k in ("H_class", "H_service", "H_time"))
    out["Joint"].update(info)
    return out


def evaluate_gates(df, audit, parts_audit, split_closed, silo_joint, n_seeds, cfg, labels):
    tr = set(df["label"][split_closed == 0])
    te = set(df["label"][split_closed == 2])
    sizes = np.array(parts_audit["Joint"]["sizes"])
    return {
        "time": bool(audit["rows_analyzed"] > 0),   # only rows with parsed, non-missing timestamps are kept
        "service": audit["unknown_service_rate"] <= 0.30,
        "device": parts_audit["Joint"]["device_exclusivity"] == 1.0,
        "coverage": te.issubset(tr),
        "weights": all(class_weights(pd.factorize(df["label"][split_closed == 0], sort=True)[0], len(labels))[:len(tr)] > 0),
        "distinct": bool(parts_audit["Joint"]["max_axis_jsd_gap_vs_device"] > cfg.distinct_threshold
                         and parts_audit["Joint"]["changed_device_frac"] > 0),
        "min_size": bool(sizes.min() >= cfg.min_silo_rows),
        "size_ratio": bool(sizes.max() / sizes.min() <= cfg.max_size_ratio),
        "uncertainty": n_seeds >= 5,
    }


def _prep(X, y, split, silo, K, pre_fit_mask):
    pre = Preproc().fit(X[pre_fit_mask])
    return pre.transform(X)


def run_closed(df, X, y, nc, parts, cfg, seed, silo_joint, log):
    """All closed-set scenarios for one seed. Returns dict name -> metrics."""
    K = cfg.n_silos
    res = {}
    splits = {name: P.closed_set_split(df, silo, K) for name, silo in parts.items()}
    cache = {}
    for name in SCENARIOS:
        silo, sp = parts[name], splits[name]
        pre = Preproc().fit(X[sp == 0])
        Z = pre.transform(X)
        cw = class_weights(y[sp == 0], nc)
        cl = [(Z[(silo == k) & (sp == 0)], y[(silo == k) & (sp == 0)]) for k in range(K)]
        val = (Z[sp == 1], y[sp == 1])
        te = sp == 2
        t0 = time.time()
        algos = ["FedAvg"] + (["FedProx"] if name == "Joint" else [])
        for algo in algos:
            g = train_federated(cl, val, nc, cw, cfg, seed, mu=cfg.mu if algo == "FedProx" else 0.0)
            res[f"{name}-{algo}"] = closed_metrics(y[te], g.proba(Z[te]), silo_joint[te])
        if name == "Joint":
            # centralized: pooled joint training rows, same budget (rounds = epochs)
            Xc = np.vstack([c[0] for c in cl]); yc = np.concatenate([c[1] for c in cl])
            g = train_centralized(Xc, yc, val, nc, cw, cfg, seed)
            res["Centralized"] = closed_metrics(y[te], g.proba(Z[te]), silo_joint[te])
            # local-only: each silo trains alone, evaluated on its own test flows
            proba = np.zeros((te.sum(), nc))
            tidx = np.flatnonzero(te)
            for k in range(K):
                vm = (silo == k) & (sp == 1)
                gk = train_centralized(cl[k][0], cl[k][1], (Z[vm], y[vm]) if vm.sum() else val,
                                       nc, cw, cfg, seed + 100 + k)
                m = silo[tidx] == k
                proba[m] = gk.proba(Z[tidx[m]])
            res["Local-only"] = closed_metrics(y[te], proba, silo_joint[te])
            maj = np.bincount(y[sp == 0], minlength=nc).argmax()
            pm = np.zeros((te.sum(), nc)); pm[:, maj] = 1
            res["Majority"] = closed_metrics(y[te], pm, silo_joint[te])
        log(f"  seed {seed} {name}: {time.time()-t0:.1f}s  "
            + " ".join(f"{a}={res[f'{name}-{a}']['macro_f1']:.4f}" for a in algos))
    return res, int(len(splits["Joint"]))


def run_strict_future(df, X, y, nc, silo, cfg, seed, silo_joint, log):
    K = cfg.n_silos
    sp = P.strict_future_split(df, silo, K)
    tr = sp == 0
    known = np.unique(y[tr])
    remap = -np.ones(nc, dtype=int); remap[known] = np.arange(len(known))
    pre = Preproc().fit(X[tr]); Z = pre.transform(X)
    ytr = remap[y]
    cw = class_weights(ytr[tr], len(known))
    cl = [(Z[(silo == k) & tr], ytr[(silo == k) & tr]) for k in range(K)]
    vm = (sp == 1) & (ytr >= 0)
    g = train_federated(cl, (Z[vm], ytr[vm]), len(known), cw, cfg, seed)
    te = sp == 2
    proba = g.proba(Z[te])
    is_unk = ytr[te] < 0
    score = 1.0 - proba.max(1)
    from sklearn.metrics import roc_auc_score
    auroc = float(roc_auc_score(is_unk, score)) if 0 < is_unk.sum() < len(is_unk) else float("nan")
    kn = ~is_unk
    pk = proba[kn].argmax(1)
    out = {"unknown_auroc": auroc,
           "known_macro_f1": float(macro_f1(ytr[te][kn], pk)),
           "known_balanced_acc": float(balanced_accuracy_score(ytr[te][kn], pk)),
           "unknown_fraction": float(is_unk.mean()),
           "unseen_classes": sorted(set(np.unique(y[te]).tolist()) - set(known.tolist()))}
    log(f"  seed {seed} strict-future: AUROC={auroc:.4f} knownF1={out['known_macro_f1']:.4f} unk={out['unknown_fraction']:.3f}")
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_all(cfg, log=print):
    os.makedirs(cfg.out_dir, exist_ok=True)
    t0 = time.time()
    df, X, feat_names, audit = load_and_prepare(cfg, log)
    labels = sorted(df["label"].unique())
    y = pd.Categorical(df["label"], categories=labels).codes.astype(np.int64)
    nc = len(labels)
    log(f"analysed rows={len(df)} classes={nc} features={len(feat_names)} devices={audit['n_devices']}")
    K = cfg.n_silos
    per_seed, part_audits, gates_all, strict = {}, {}, {}, {}
    for seed in cfg.seeds:
        cache = os.path.join(cfg.out_dir, f"seed_{seed}.json")
        if os.path.exists(cache):   # resume support: per-seed results are cached
            c = json.load(open(cache))
            per_seed[seed], part_audits[seed], gates_all[seed], strict[seed] = (
                c["closed"], c["partition"], c["gates"], c["strict"])
            log(f"seed {seed}: loaded cached results")
            continue
        log(f"seed {seed}: building partitions")
        parts, info = build_partitions(df, cfg, seed)
        pa = partition_audit(df, parts, info, cfg)
        silo_joint = parts["Joint"]
        res, _ = run_closed(df, X, y, nc, parts, cfg, seed, silo_joint, log)
        split_closed = P.closed_set_split(df, silo_joint, K)
        gates = evaluate_gates(df, audit, pa, split_closed, silo_joint, len(cfg.seeds), cfg, labels)
        st_ = run_strict_future(df, X, y, nc, silo_joint, cfg, seed, silo_joint, log)
        per_seed[seed], part_audits[seed], gates_all[seed], strict[seed] = res, pa, gates, st_
        with open(cache, "w") as f:
            json.dump({"closed": res, "partition": pa, "gates": gates, "strict": st_}, f,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
        if seed == cfg.seeds[0]:
            man = df[["src_row", "label", "service", "device", "t"]].copy()
            for n_, s_ in parts.items():
                man[f"silo_{n_}"] = s_
            man["closed_split_joint"] = np.array(["train", "val", "test"])[split_closed]
            man.to_csv(os.path.join(cfg.out_dir, f"manifest_seed{seed}.csv.gz"), index=False)
    for g_ in gates_all.values():   # seed-count gate depends on the full run, not a cached partial run
        g_["uncertainty"] = len(cfg.seeds) >= 5
    # aggregate
    names = list(per_seed[cfg.seeds[0]].keys())
    summary = {}
    for n_ in names:
        summary[n_] = {}
        for m in ("macro_f1", "balanced_acc", "accuracy", "macro_auroc", "worst_silo_f1"):
            vals = [per_seed[s][n_][m] for s in cfg.seeds]
            mean, sd, lo, hi = ci95(vals)
            summary[n_][m] = {"mean": mean, "sd": sd, "ci95": [lo, hi], "per_seed": vals}
    pairs = {
        "IID-FedAvg vs Joint-FedAvg": paired_tests([per_seed[s]["IID-FedAvg"]["macro_f1"] for s in cfg.seeds],
                                                   [per_seed[s]["Joint-FedAvg"]["macro_f1"] for s in cfg.seeds]),
        "Joint-FedProx vs Joint-FedAvg": paired_tests([per_seed[s]["Joint-FedProx"]["macro_f1"] for s in cfg.seeds],
                                                      [per_seed[s]["Joint-FedAvg"]["macro_f1"] for s in cfg.seeds]),
        "Joint-FedAvg vs Device-FedAvg": paired_tests([per_seed[s]["Joint-FedAvg"]["macro_f1"] for s in cfg.seeds],
                                                      [per_seed[s]["Device-FedAvg"]["macro_f1"] for s in cfg.seeds]),
    }
    jsd = {}
    for sc in SCENARIOS:
        jsd[sc] = {}
        for k in ("H_class", "H_service", "H_time", "cv", "ratio"):
            mean, sd, lo, hi = ci95([part_audits[s][sc][k] for s in cfg.seeds])
            jsd[sc][k] = {"mean": mean, "ci95": [lo, hi]}
        jsd[sc]["sizes_seed%d" % cfg.seeds[0]] = part_audits[cfg.seeds[0]][sc]["sizes"]
    st = {}
    for m in ("unknown_auroc", "known_macro_f1", "known_balanced_acc", "unknown_fraction"):
        mean, sd, lo, hi = ci95([strict[s][m] for s in cfg.seeds])
        st[m] = {"mean": mean, "sd": sd, "ci95": [lo, hi]}
    st["unseen_classes_per_seed"] = {s: [labels[i] for i in strict[s]["unseen_classes"]] for s in cfg.seeds}
    out = {
        "config": cfg.to_dict(), "data_audit": audit, "labels": labels, "features": feat_names,
        "partition_audit_per_seed": part_audits, "jsd_summary": jsd, "gates_per_seed": gates_all,
        "closed_set_summary": summary, "closed_set_per_seed": per_seed, "paired_tests": pairs,
        "strict_future_summary": st, "strict_future_per_seed": strict,
        "metadata": {"python": sys.version, "platform": platform.platform(),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "csv_sha256": sha256_file(cfg.csv_path), "runtime_sec": time.time() - t0},
    }
    with open(os.path.join(cfg.out_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out
