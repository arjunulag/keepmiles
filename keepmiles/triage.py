"""Pick which segments to upload under a budget, and score how well that worked."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from keepmiles.segments import FEATURES

BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.20]


def recall_at_budget(scores, labels, budget, rng=None):
    """Share of labelled segments caught when you keep the top `budget` fraction.

    Ties are broken at random, which matters a lot for features with many
    identical values (for example a segment with no lane change at all).
    """
    labels = np.asarray(labels)
    n_keep = max(1, int(round(budget * len(labels))))
    if labels.sum() == 0:
        return float("nan")
    jitter = (rng or np.random.default_rng(0)).random(len(labels))
    order = np.lexsort((jitter, -np.asarray(scores, dtype=float)))
    kept = order[:n_keep]
    return float(labels[kept].sum() / labels.sum())


def precision_at_budget(scores, labels, budget, rng=None):
    """Share of what you keep that turns out to hold a near miss."""
    labels = np.asarray(labels)
    n_keep = max(1, int(round(budget * len(labels))))
    jitter = (rng or np.random.default_rng(0)).random(len(labels))
    order = np.lexsort((jitter, -np.asarray(scores, dtype=float)))
    kept = order[:n_keep]
    return float(labels[kept].sum() / n_keep)


def random_recall(labels, budget, seeds=200):
    """What uniform sampling gets, averaged over seeds."""
    vals = [recall_at_budget(np.zeros(len(labels)), labels, budget,
                             np.random.default_rng(s)) for s in range(seeds)]
    return float(np.mean(vals))


def time_split(seg, train_frac=0.6):
    """Split by time: the earliest `train_frac` of segments train, the rest test.

    The I-80 extract is one long recording window plus a short one later, so a
    split by window would leave a tiny test set. Splitting by start time keeps
    training and testing on different traffic, which is the point.
    """
    order = seg.sort_values("start_time")
    cut = int(round(train_frac * len(order)))
    boundary = order["start_time"].iloc[cut]
    train = order[order["start_time"] < boundary]
    test = order[order["start_time"] >= boundary]
    return train, test


def fit_model(train):
    scaler = StandardScaler().fit(train[FEATURES])
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(scaler.transform(train[FEATURES]), train["near_miss"])
    return scaler, model


def model_scores(scaler, model, frame):
    return model.predict_proba(scaler.transform(frame[FEATURES]))[:, 1]


def curves(test, scaler=None, model=None):
    """Recall and precision at each budget, for every signal, the model and random."""
    labels = test["near_miss"].to_numpy()
    prevalence = float(labels.mean())
    rows = []
    for name in FEATURES:
        for b in BUDGETS:
            rows.append({"method": name, "budget": b,
                         "recall": recall_at_budget(test[name], labels, b),
                         "precision": precision_at_budget(test[name], labels, b)})
    for b in BUDGETS:
        rows.append({"method": "random", "budget": b,
                     "recall": random_recall(labels, b),
                     "precision": prevalence})
    if model is not None:
        s = model_scores(scaler, model, test)
        for b in BUDGETS:
            rows.append({"method": "all 8 signals (logistic)", "budget": b,
                         "recall": recall_at_budget(s, labels, b),
                         "precision": precision_at_budget(s, labels, b)})
    return pd.DataFrame(rows)


def by_class(test, scores, budget):
    """Recall split by vehicle class, using one global ranking and one budget."""
    labels = test["near_miss"].to_numpy()
    n_keep = max(1, int(round(budget * len(labels))))
    jitter = np.random.default_rng(0).random(len(labels))
    order = np.lexsort((jitter, -np.asarray(scores, dtype=float)))
    keep = np.zeros(len(labels), dtype=bool)
    keep[order[:n_keep]] = True
    out = []
    for cls, g in test.assign(_keep=keep).groupby("v_class"):
        pos = g["near_miss"].sum()
        out.append({
            "v_class": int(cls),
            "segments": int(len(g)),
            "near_miss": int(pos),
            "caught": int(g.loc[g["near_miss"] == 1, "_keep"].sum()),
            "recall": float(g.loc[g["near_miss"] == 1, "_keep"].sum() / pos) if pos else float("nan"),
            "share_of_kept": float(g["_keep"].sum() / n_keep),
        })
    return pd.DataFrame(out)


def wilson(k, n, z=1.96):
    """Wilson 95% interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(centre - half), float(centre + half))
