"""Dataset loading, uniform sampling, time/service/device inference, feature selection."""
import re
import numpy as np
import pandas as pd

TIME_RE = re.compile(r"^\s*(\d{4})\s+(\d{2}):(\d{2}):(\d{2})\.(\d+)\s*$")
NON_FEATURES = {
    "frame.time", "ip.src_host", "ip.dst_host", "Attack_label", "Attack_type",
    "tcp.dstport", "tcp.srcport", "udp.port",   # endpoint / service metadata
}
SERVICES = ["MQTT", "HTTP", "HTTPS", "DNS", "Modbus", "ICMP", "TCP-other", "UDP-other", "unknown"]


def parse_time(s: pd.Series):
    """Parse frame.time strictly. Returns (seconds_of_day float array with NaN for invalid, valid mask).

    NOTE: In the public Edge-IIoTset CSVs the 'Mon DD,' part of frame.time was lost by a
    comma split, leaving only ' YYYY HH:MM:SS.fffffffff '. The only authentic temporal
    signal is therefore the time of day (the year is constant). No timestamp is synthesised:
    rows that do not match the pattern are marked invalid and excluded.
    """
    m = s.fillna("").str.extract(TIME_RE)
    valid = m[0].notna()
    t = (m[1].astype(float) * 3600 + m[2].astype(float) * 60 + m[3].astype(float)
         + ("0." + m[4].fillna("0")).astype(float))
    return t.where(valid).to_numpy(), valid.to_numpy()


def _num(s: pd.Series) -> pd.Series:
    def conv(x):
        if x is None or x != x:
            return np.nan
        try:
            return float(x)
        except ValueError:
            try:
                return float(int(x, 16)) if len(x) <= 18 else np.nan
            except (ValueError, OverflowError):
                return np.nan
    return s.map(conv)


def infer_service(df: pd.DataFrame) -> np.ndarray:
    dport = pd.to_numeric(df["tcp.dstport"], errors="coerce").fillna(0).to_numpy()
    uport = pd.to_numeric(df["udp.port"], errors="coerce").fillna(0).to_numpy()
    icmp = pd.to_numeric(df["icmp.checksum"], errors="coerce").fillna(0).to_numpy() != 0
    out = np.full(len(df), "unknown", dtype=object)
    out[uport > 0] = "UDP-other"
    out[dport > 0] = "TCP-other"
    for ports, name in (((80, 8080), "HTTP"), ((443,), "HTTPS"), ((53,), "DNS"),
                        ((502,), "Modbus"), ((1883, 8883), "MQTT")):
        out[np.isin(dport, ports) | np.isin(uport, ports)] = name
    out[icmp] = "ICMP"
    return out


def load_and_prepare(cfg, log=print):
    """Returns (frame, feature_matrix, feature_names, audit_dict).

    frame columns: src_row, label, t (seconds of day), service, device, t_rank
    Only rows with an authentic timestamp are returned.
    """
    raw = pd.read_csv(cfg.csv_path, dtype=str, low_memory=False)
    n_scanned = len(raw)
    rng = np.random.default_rng(cfg.sampling_seed)
    idx = np.sort(rng.choice(n_scanned, size=min(cfg.sample_size, n_scanned), replace=False))
    df = raw.iloc[idx].copy()
    del raw
    df["src_row"] = idx
    audit = {"rows_scanned": int(n_scanned), "rows_sampled": int(len(df))}
    # rare labels
    vc = df["Attack_type"].value_counts()
    rare = vc[vc < cfg.min_class_samples].index.tolist()
    audit["rare_classes_removed"] = {k: int(vc[k]) for k in rare}
    df = df[~df["Attack_type"].isin(rare)]
    # authentic time
    t, valid = parse_time(df["frame.time"])
    inv = df.loc[~valid, "Attack_type"].value_counts()
    tot = df["Attack_type"].value_counts()
    audit["time_excluded_by_class"] = {k: int(v) for k, v in inv.items()}
    audit["classes_fully_invalid_time"] = [k for k in inv.index if inv[k] == tot[k]]
    audit["time_excluded_total"] = int((~valid).sum())
    df = df[valid].copy()
    df["t"] = t[valid]
    df["service"] = infer_service(df)
    audit["service_counts"] = {k: int(v) for k, v in df["service"].value_counts().items()}
    audit["unknown_service_rate"] = float((df["service"] == "unknown").mean())
    df["device"] = df["ip.src_host"].fillna("NA")
    # classes that disappeared entirely get dropped from the label set
    df["label"] = df["Attack_type"]
    # features: numeric, non-constant, parseable
    feats = {}
    for c in df.columns:
        if c in NON_FEATURES or c in ("src_row", "t", "service", "device", "label"):
            continue
        v = _num(df[c])
        nonnull = df[c].notna().sum()
        if nonnull == 0 or v.notna().sum() < 0.95 * nonnull:
            continue
        v = v.replace([np.inf, -np.inf], np.nan)
        if v.nunique(dropna=True) < 2:
            continue
        feats[c] = v.to_numpy(dtype=np.float64)
    names = sorted(feats)
    X = np.column_stack([feats[c] for c in names])
    audit["n_features"] = len(names)
    # time-ordered rank (stable) and period bins
    order = np.argsort(df["t"].to_numpy(), kind="stable")
    rank = np.empty(len(df), dtype=np.int64)
    rank[order] = np.arange(len(df))
    df["t_rank"] = rank
    df["period"] = np.minimum((rank * cfg.n_time_bins) // len(df), cfg.n_time_bins - 1)
    df = df.reset_index(drop=True)
    keep = ["src_row", "label", "t", "t_rank", "period", "service", "device"]
    audit["rows_analyzed"] = int(len(df))
    audit["classes"] = {k: int(v) for k, v in df["label"].value_counts().items()}
    audit["n_classes"] = int(df["label"].nunique())
    audit["n_devices"] = int(df["device"].nunique())
    return df[keep], X, names, audit
