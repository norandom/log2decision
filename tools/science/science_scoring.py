"""Score vectors and evaluate held-out predictions."""

from __future__ import annotations

import hashlib
import numpy as np

if __package__:
    from .science_data import fit_logreg
else:
    from science_data import fit_logreg


# --------------------------------------------------------------------------------------
# Scores from vectors, the way the tool will use them
# --------------------------------------------------------------------------------------

def l2n(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.maximum(norm, 1e-12)).astype(np.float32)


def knn_ratio(store: np.ndarray, store_bad: np.ndarray, query: np.ndarray, k: int,
              reach: float | None = None, min_support: int = 3):
    """Task 2.8: the share of bad labels among the k nearest stored vectors (unit vectors,
    squared L2 distance = 2 - 2 cos). With `reach`, only neighbours within that squared
    distance count and a query with fewer than `min_support` of them abstains (NaN)."""
    ratios = np.empty(len(query), dtype=np.float64)
    abstained = np.zeros(len(query), dtype=bool)
    bad = store_bad.astype(np.float64)
    for start in range(0, len(query), 1024):
        sim = query[start:start + 1024] @ store.T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        rows = np.arange(len(top))[:, None]
        if reach is None:
            ratios[start:start + len(top)] = bad[top].mean(axis=1)
            continue
        valid = (2.0 - 2.0 * sim[rows, top]) <= reach
        found = valid.sum(axis=1)
        share = (bad[top] * valid).sum(axis=1) / np.maximum(found, 1)
        out = found < min_support
        ratios[start:start + len(top)] = np.where(out, np.nan, share)
        abstained[start:start + len(top)] = out
    return ratios, abstained


def group_hash_fold(group: str, folds: int = 5) -> int:
    return int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "little") % folds


def linear_head(store: np.ndarray, store_bad: np.ndarray, store_groups: list[str], query: np.ndarray):
    """Task 2.10 / design `LinearHead`: logistic regression on the unit vectors; the penalty
    is chosen from 0.01, 0.1, 1, 10, 100 by 5-fold grouped cross-validation on log loss
    over the fitting side, folds from a hash of the group key."""
    from sklearn.metrics import log_loss

    folds = np.array([group_hash_fold(g) for g in store_groups])
    x = store.astype(np.float64)
    losses = {}
    for l2 in (0.01, 0.1, 1.0, 10.0, 100.0):
        parts = []
        for fold in range(5):
            fit, test = folds != fold, folds == fold
            if test.sum() == 0 or len(set(store_bad[fit])) < 2:
                continue
            p = fit_logreg(x[fit], store_bad[fit], l2).predict_proba(x[test])[:, 1]
            parts.append(log_loss(store_bad[test], p, labels=[False, True]) * test.sum())
        losses[l2] = float(sum(parts) / len(x))
    chosen = min(losses, key=lambda l2: (losses[l2], l2))
    model = fit_logreg(x, store_bad, chosen)
    return model.predict_proba(query.astype(np.float64))[:, 1], {"penalty": chosen, "cv_log_loss": losses}


# --------------------------------------------------------------------------------------
# Metrics (requirements 9.1, 9.2, 9.8). The only place held-out labels are read.
# --------------------------------------------------------------------------------------

def metrics(score: np.ndarray, bad: np.ndarray, groups: list[str], mixed: set[str],
            abstained: np.ndarray | None = None) -> dict:
    """`cross_endpoint`: the held-out logs of paths that hold both labels, pooled.
    `overall`: all held-out logs. `single_label`: the logs of single-label paths, reported
    separately with the share of them inside a review budget equal to the number of bad
    held-out logs. Abstained logs are left out and counted."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    groups = np.array(groups)
    in_mixed = np.isin(groups, sorted(mixed))
    if abstained is None:
        abstained = np.zeros(len(score), dtype=bool)

    def block(mask):
        use = mask & ~abstained
        out = {"logs": int(mask.sum()), "bad": int(bad[mask].sum()),
               "abstained": int((mask & abstained).sum())}
        if 0 < bad[use].sum() < use.sum():
            out["roc_auc"] = float(roc_auc_score(bad[use], score[use]))
            out["average_precision"] = float(average_precision_score(bad[use], score[use]))
        return out

    result = {"cross_endpoint": block(in_mixed), "overall": block(np.ones(len(score), dtype=bool)),
              "per_group": {g: block(groups == g) for g in sorted(set(groups[in_mixed]))}}
    single = ~in_mixed
    budget = int(bad.sum())
    filled = np.where(abstained, -np.inf, score)
    order = np.argsort(-filled, kind="stable")
    in_budget = np.zeros(len(score), dtype=bool)
    in_budget[order[:budget]] = True
    result["single_label"] = {
        "logs": int(single.sum()), "bad": int(bad[single].sum()),
        "good": int((~bad[single]).sum()), "abstained": int((single & abstained).sum()),
        "review_budget": budget,
        "bad_share_in_budget": float(in_budget[single & bad].mean()) if (single & bad).any() else None,
        "good_share_in_budget": float(in_budget[single & ~bad].mean()) if (single & ~bad).any() else None,
    }
    return result
