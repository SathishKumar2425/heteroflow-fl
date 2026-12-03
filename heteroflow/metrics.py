"""Metrics, uncertainty (Eq. 4) and paired tests."""
import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score
from .fed import macro_f1


def macro_auroc_ovr(y, proba):
    aucs = []
    for c in np.unique(y):
        pos = (y == c)
        if pos.all() or (~pos).all():
            continue
        aucs.append(roc_auc_score(pos, proba[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def closed_metrics(y, proba, silo_of_test):
    pred = proba.argmax(1)
    worst = []
    for k in np.unique(silo_of_test):
        m = silo_of_test == k
        worst.append(macro_f1(y[m], pred[m]))
    return {
        "macro_f1": float(macro_f1(y, pred)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_auroc": macro_auroc_ovr(y, proba),
        "worst_silo_f1": float(min(worst)),
    }


def ci95(vals):
    v = np.asarray(vals, dtype=float)
    s = len(v)
    m = v.mean()
    sd = v.std(ddof=1) if s > 1 else 0.0
    h = 1.96 * sd / np.sqrt(s)
    return float(m), float(sd), float(m - h), float(m + h)


def paired_tests(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    out = {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1))}
    if len(d) > 1 and d.std(ddof=1) > 0:
        t, p = stats.ttest_rel(a, b)
        out.update(t=float(t), p_two_sided=float(p))
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
        except ValueError:
            out["wilcoxon_p"] = None
    return out
