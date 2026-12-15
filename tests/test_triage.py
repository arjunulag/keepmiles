import numpy as np
import pandas as pd

from keepmiles.triage import random_recall, recall_at_budget, wilson, by_class


def test_perfect_score_catches_everything_in_budget():
    labels = np.array([0] * 90 + [1] * 10)
    scores = labels.astype(float)
    assert recall_at_budget(scores, labels, 0.10) == 1.0


def test_useless_score_lands_near_the_budget():
    labels = np.array([0] * 900 + [1] * 100)
    assert abs(random_recall(labels, 0.10) - 0.10) < 0.03


def test_constant_score_is_broken_without_tie_breaking():
    labels = np.array([1] * 10 + [0] * 90)
    scores = np.ones(100)
    r = [recall_at_budget(scores, labels, 0.10, np.random.default_rng(s)) for s in range(50)]
    assert 0.0 < np.mean(r) < 0.5          # random among ties, not "all of them"


def test_wilson_interval_brackets_the_point_estimate():
    lo, hi = wilson(20, 100)
    assert lo < 0.20 < hi and 0.0 < lo and hi < 1.0


def test_by_class_recall_and_share():
    test = pd.DataFrame({
        "v_class": [2, 2, 3, 3],
        "near_miss": [1, 0, 1, 0],
    })
    scores = np.array([1.0, 0.9, 0.1, 0.0])
    out = by_class(test, scores, 0.5).set_index("v_class")
    assert out.loc[2, "recall"] == 1.0     # the car near-miss is kept
    assert out.loc[3, "recall"] == 0.0     # the truck near-miss is not
    assert out.loc[2, "share_of_kept"] == 1.0


def test_time_split_is_ordered_and_disjoint():
    from keepmiles.triage import time_split
    seg = pd.DataFrame({"start_time": [5, 1, 4, 2, 3, 6, 7, 8, 9, 10],
                        "near_miss": [0] * 10})
    train, test = time_split(seg, 0.6)
    assert len(train) == 6 and len(test) == 4
    assert train["start_time"].max() < test["start_time"].min()


def test_precision_at_budget():
    from keepmiles.triage import precision_at_budget
    labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.arange(10)[::-1].astype(float)
    assert precision_at_budget(scores, labels, 0.2) == 1.0
    assert precision_at_budget(scores, labels, 0.5) == 0.4
