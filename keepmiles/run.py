"""Run the whole thing: raw rows in, numbers in results/ out."""
import json
import os

import numpy as np
import pandas as pd

from keepmiles.segments import CLASS_NAMES, FEATURES, build_segments, load_raw
from keepmiles.triage import (BUDGETS, by_class, curves, fit_model, model_scores,
                              random_recall, recall_at_budget, time_split, wilson)

RESULTS = "results"
HEADLINE_BUDGET = 0.05


def main():
    os.makedirs(RESULTS, exist_ok=True)
    raw = load_raw()
    seg = build_segments(raw)
    seg.to_csv(os.path.join(RESULTS, "segments.csv"), index=False)

    train, test = time_split(seg)
    scaler, model = fit_model(train)
    scores = model_scores(scaler, model, test)
    curve = curves(test, scaler, model)
    curve.to_csv(os.path.join(RESULTS, "budget_curves.csv"), index=False)

    labels = test["near_miss"].to_numpy()
    head = curve[curve["budget"] == HEADLINE_BUDGET].set_index("method")
    at_headline = head["recall"]
    prec_headline = head["precision"]
    best_single = at_headline.drop(["random", "all 8 signals (logistic)"]).idxmax()

    cls_model = by_class(test, scores, HEADLINE_BUDGET)
    cls_single = by_class(test, test[best_single], HEADLINE_BUDGET)
    cls_model.to_csv(os.path.join(RESULTS, "by_class_model.csv"), index=False)
    cls_single.to_csv(os.path.join(RESULTS, "by_class_%s.csv" % best_single), index=False)

    def ci(method):
        r = at_headline[method]
        pos = int(labels.sum())
        return list(wilson(int(round(r * pos)), pos))

    metrics = {
        "data": {
            "source": "NGSIM I-80 vehicle trajectories, US DOT open data, dataset 8ect-6jqj",
            "rows": int(len(raw)),
            "vehicles": int(seg["track"].nunique()),
            "segments": int(len(seg)),
            "segment_seconds": 10,
            "recording_windows": int(seg["window"].nunique()),
            "driving_hours": round(len(seg) * 10 / 3600, 2),
        },
        "label": {
            "rule": "run of at least 0.5 s with time-to-collision under 1.5 s to the tracked lead vehicle",
            "near_miss_segments": int(seg["near_miss"].sum()),
            "prevalence": round(float(seg["near_miss"].mean()), 4),
        },
        "split": {
            "train_segments": int(len(train)),
            "test_segments": int(len(test)),
            "train_near_miss": int(train["near_miss"].sum()),
            "test_near_miss": int(test["near_miss"].sum()),
            "note": "time split: the earliest 60% of segments train, the latest 40% test",
        },
        "headline_budget": HEADLINE_BUDGET,
        "recall_at_headline_budget": {
            "random": round(float(at_headline["random"]), 4),
            "best_single_signal": {
                "name": best_single,
                "recall": round(float(at_headline[best_single]), 4),
                "ci95": [round(x, 4) for x in ci(best_single)],
            },
            "all_signals_model": {
                "recall": round(float(at_headline["all 8 signals (logistic)"]), 4),
                "ci95": [round(x, 4) for x in ci("all 8 signals (logistic)")],
            },
        },
        "precision_at_headline_budget": {
            "prevalence": round(float(prec_headline["random"]), 4),
            "best_single_signal": round(float(prec_headline[best_single]), 4),
            "all_signals_model": round(float(prec_headline["all 8 signals (logistic)"]), 4),
        },
        "by_class_model": _class_block(cls_model),
        "by_class_best_single": _class_block(cls_single),
        "model_coefficients": dict(zip(FEATURES, [round(float(c), 3) for c in model.coef_[0]])),
    }
    with open(os.path.join(RESULTS, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    _write_summary(metrics, curve, cls_model, cls_single, best_single)
    print(json.dumps(metrics["recall_at_headline_budget"], indent=2))
    print(cls_model)


def _class_block(frame):
    out = {}
    for _, r in frame.iterrows():
        name = CLASS_NAMES.get(int(r["v_class"]), str(int(r["v_class"])))
        lo, hi = wilson(int(r["caught"]), int(r["near_miss"]))
        out[name] = {
            "segments": int(r["segments"]),
            "near_miss": int(r["near_miss"]),
            "caught": int(r["caught"]),
            "recall": round(float(r["recall"]), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "share_of_kept": round(float(r["share_of_kept"]), 4),
        }
    return out


def _write_summary(m, curve, cls_model, cls_single, best_single):
    pct = lambda x: "%.1f%%" % (100 * x)
    lines = [
        "# Results",
        "",
        "All numbers below come from `keepmiles/run.py` on the data in `data/raw/`.",
        "",
        "## Data",
        "",
        "- %s rows of 10 Hz trajectory data, %s vehicles, %s ten-second segments (%s hours of driving)."
        % (f"{m['data']['rows']:,}", f"{m['data']['vehicles']:,}",
           f"{m['data']['segments']:,}", m["data"]["driving_hours"]),
        "- Label: a %s. %s segments (%s of all segments)."
        % (m["label"]["rule"], m["label"]["near_miss_segments"], pct(m["label"]["prevalence"])),
        "- Split by time: the earliest 60%% of segments train (%s segments), the latest 40%% test (%s segments, %s near-miss)."
        % (m["split"]["train_segments"], m["split"]["test_segments"], m["split"]["test_near_miss"]),
        "",
        "## Recall at a %s upload budget (test window)" % pct(m["headline_budget"]),
        "",
        "| Selector | Near-miss segments caught |",
        "|---|---|",
        "| Uniform sampling | %s |" % pct(m["recall_at_headline_budget"]["random"]),
        "| Best single signal (`%s`) | %s (95%% CI %s to %s) |"
        % (best_single, pct(m["recall_at_headline_budget"]["best_single_signal"]["recall"]),
           pct(m["recall_at_headline_budget"]["best_single_signal"]["ci95"][0]),
           pct(m["recall_at_headline_budget"]["best_single_signal"]["ci95"][1])),
        "| All 8 signals, logistic regression | %s (95%% CI %s to %s) |"
        % (pct(m["recall_at_headline_budget"]["all_signals_model"]["recall"]),
           pct(m["recall_at_headline_budget"]["all_signals_model"]["ci95"][0]),
           pct(m["recall_at_headline_budget"]["all_signals_model"]["ci95"][1])),
        "",
        "## By vehicle class, same %s budget" % pct(m["headline_budget"]),
        "",
        "| Class | Segments | Near-miss | Caught by the model | Recall | Caught by `%s` | Recall |" % best_single,
        "|---|---|---|---|---|---|---|",
    ]
    single = {int(r["v_class"]): r for _, r in cls_single.iterrows()}
    for _, r in cls_model.iterrows():
        c = int(r["v_class"])
        s = single[c]
        lines.append("| %s | %d | %d | %d | %s | %d | %s |" % (
            CLASS_NAMES.get(c, c), r["segments"], r["near_miss"], r["caught"],
            pct(r["recall"]), s["caught"], pct(s["recall"])))
    lines += ["", "## What share of the kept segments hold a near miss (%s budget)" % pct(m["headline_budget"]), "",
              "- Uniform sampling, which is just the base rate: %s" % pct(m["precision_at_headline_budget"]["prevalence"]),
              "- Best single signal: %s" % pct(m["precision_at_headline_budget"]["best_single_signal"]),
              "- All 8 signals: %s" % pct(m["precision_at_headline_budget"]["all_signals_model"]),
              "", "## Full budget curves", "",
              "| Selector | " + " | ".join(pct(b) for b in BUDGETS) + " |",
              "|---" * (len(BUDGETS) + 1) + "|"]
    wide = curve.pivot(index="method", columns="budget", values="recall")
    order = ["random"] + FEATURES + ["all 8 signals (logistic)"]
    for name in order:
        lines.append("| %s | %s |" % (name, " | ".join(pct(wide.loc[name, b]) for b in BUDGETS)))
    lines.append("")
    with open(os.path.join(RESULTS, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
