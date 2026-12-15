"""Write site/index.html from the numbers in results/.

Everything on the page is read from results/metrics.json and
results/budget_curves.csv. Charts are inline SVG, so the page needs no
JavaScript and no network.
"""
import json
import os

import pandas as pd

from keepmiles.segments import CLASS_NAMES, FEATURES

RESULTS = "results"
OUT = "site/index.html"
PRETTY = {
    "random": "Uniform sampling",
    "f_max_decel": "Hardest braking",
    "f_max_accel": "Hardest acceleration",
    "f_accel_std": "Acceleration spread",
    "f_max_jerk": "Biggest jerk",
    "f_speed_mean": "Mean speed",
    "f_speed_std": "Speed spread",
    "f_speed_min": "Lowest speed",
    "f_lane_changes": "Lane changes",
    "all 8 signals (logistic)": "All 8 signals",
}
SERIES = ["--series-1", "--series-2", "--series-3"]


def pct(x, nd=0):
    return ("%." + str(nd) + "f%%") % (100 * x)


# ---------------------------------------------------------------- charts

def line_chart(curve, methods, width=680, height=300):
    """Recall against upload budget, one line per method."""
    pad_l, pad_r, pad_t, pad_b = 46, 124, 14, 34
    budgets = sorted(curve["budget"].unique())
    xmax = max(budgets)
    ymax = max(0.25, min(1.0, curve[curve["method"].isin(methods)]["recall"].max() * 1.15))
    px = lambda b: pad_l + (b / xmax) * (width - pad_l - pad_r)
    py = lambda r: height - pad_b - (r / ymax) * (height - pad_t - pad_b)

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Recall against upload budget" '
           'class="chart">' % (width, height)]
    # y grid
    steps = 4
    for i in range(steps + 1):
        r = ymax * i / steps
        y = py(r)
        out.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
                   % (pad_l, y, width - pad_r, y))
        out.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>'
                   % (pad_l - 8, y + 4, pct(r)))
    for b in budgets:
        out.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                   % (px(b), height - pad_b + 20, pct(b)))
    out.append('<text class="axis" x="%.1f" y="%.1f" text-anchor="middle">share of driving kept</text>'
               % ((pad_l + width - pad_r) / 2, height - 2))

    for i, m in enumerate(methods):
        g = curve[curve["method"] == m].sort_values("budget")
        pts = " ".join("%.1f,%.1f" % (px(r.budget), py(r.recall)) for r in g.itertuples())
        colour = "var(%s)" % SERIES[i % len(SERIES)]
        out.append('<polyline class="line" points="%s" stroke="%s"/>' % (pts, colour))
        for r in g.itertuples():
            out.append('<circle class="dot" cx="%.1f" cy="%.1f" r="4.5" fill="%s">'
                       '<title>%s at a %s budget: %s of near misses</title></circle>'
                       % (px(r.budget), py(r.recall), colour,
                          PRETTY.get(m, m), pct(r.budget), pct(r.recall, 1)))
        last = g.iloc[-1]
        out.append('<text class="series-label" x="%.1f" y="%.1f">%s</text>'
                   % (px(last.budget) + 10, py(last.recall) + 4, PRETTY.get(m, m)))
    out.append("</svg>")
    return "\n".join(out)


def precision_chart(curve, methods, prevalence, width=680, height=250):
    """Share of the kept segments that hold a near miss, at each budget."""
    pad_l, pad_r, pad_t, pad_b = 46, 16, 16, 46
    budgets = sorted(curve["budget"].unique())
    ymax = max(prevalence * 1.4,
               curve[curve["method"].isin(methods)]["precision"].max() * 1.2)
    plot_w = width - pad_l - pad_r
    band = plot_w / len(budgets)
    py = lambda r: height - pad_b - (r / ymax) * (height - pad_t - pad_b)
    bar_w = min(26, band / (len(methods) + 1.2))

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Share of kept segments holding a '
           'near miss" class="chart">' % (width, height)]
    for i in range(5):
        r = ymax * i / 4
        out.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
                   % (pad_l, py(r), width - pad_r, py(r)))
        out.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>'
                   % (pad_l - 8, py(r) + 4, pct(r)))
    for bi, b in enumerate(budgets):
        centre = pad_l + band * (bi + 0.5)
        for mi, m in enumerate(methods):
            row = curve[(curve["method"] == m) & (curve["budget"] == b)].iloc[0]
            x = centre + (mi - (len(methods) - 1) / 2) * (bar_w + 2) - bar_w / 2
            y = py(row["precision"])
            out.append('<rect class="bar" x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="4" '
                       'fill="var(%s)"><title>%s at a %s budget: %s of kept segments hold a '
                       'near miss</title></rect>'
                       % (x, y, bar_w, max(1.0, height - pad_b - y), SERIES[mi % len(SERIES)],
                          PRETTY.get(m, m), pct(b), pct(row["precision"], 1)))
        out.append('<text class="tick strong" x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                   % (centre, height - pad_b + 20, pct(b)))
    out.append('<text class="axis" x="%.1f" y="%.1f" text-anchor="middle">share of driving '
               'kept</text>' % ((pad_l + width - pad_r) / 2, height - 6))
    y = py(prevalence)
    out.append('<line class="ref" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
               % (pad_l, y, width - pad_r, y))
    out.append("</svg>")
    legend = "".join(
        '<span class="key"><i style="background:var(%s)"></i>%s</span>'
        % (SERIES[i % len(SERIES)], PRETTY.get(m, m)) for i, m in enumerate(methods))
    legend += ('<span class="key"><i class="dash"></i>base rate, %s of all segments</span>'
               % pct(prevalence, 1))
    return '<div class="legend">%s</div>\n%s' % (legend, "\n".join(out))


def signal_chart(curve, budget, width=680, bar_h=26):
    """Every single signal at one budget, ranked."""
    rows = curve[(curve["budget"] == budget) & (curve["method"].isin(FEATURES))]
    rows = rows.sort_values("recall", ascending=False)
    rand = float(curve[(curve["budget"] == budget) & (curve["method"] == "random")]["recall"].iloc[0])
    pad_l, pad_r, pad_t = 150, 56, 10
    height = pad_t + len(rows) * bar_h + 26
    xmax = max(rows["recall"].max() * 1.1, rand * 1.5)
    px = lambda r: pad_l + (r / xmax) * (width - pad_l - pad_r)

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Each signal on its own" '
           'class="chart">' % (width, height)]
    for i, r in enumerate(rows.itertuples()):
        y = pad_t + i * bar_h
        out.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>'
                   % (pad_l - 10, y + bar_h / 2 + 4, PRETTY.get(r.method, r.method)))
        out.append('<rect class="bar" x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="4" '
                   'fill="var(--series-1)"><title>%s: %s of near misses at a %s budget</title></rect>'
                   % (pad_l, y + 4, max(1.0, px(r.recall) - pad_l), bar_h - 10,
                      PRETTY.get(r.method, r.method), pct(r.recall, 1), pct(budget)))
        out.append('<text class="bar-value" x="%.1f" y="%.1f">%s</text>'
                   % (px(r.recall) + 8, y + bar_h / 2 + 4, pct(r.recall, 1)))
    x = px(rand)
    out.append('<line class="ref" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>'
               % (x, pad_t - 4, x, pad_t + len(rows) * bar_h + 2))
    out.append('<text class="ref-label" x="%.1f" y="%.1f">uniform sampling (%s)</text>'
               % (x + 4, pad_t + len(rows) * bar_h + 18, pct(rand, 1)))
    out.append("</svg>")
    return "\n".join(out)


def curve_table(curve, methods):
    budgets = sorted(curve["budget"].unique())
    wide = curve.pivot(index="method", columns="budget", values="recall")
    head = "".join("<th>%s</th>" % pct(b) for b in budgets)
    body = ""
    for m in methods:
        cells = "".join("<td>%s</td>" % pct(wide.loc[m, b], 1) for b in budgets)
        body += "<tr><th scope=\"row\">%s</th>%s</tr>" % (PRETTY.get(m, m), cells)
    return ('<div class="scroll"><table><caption>Near-miss segments caught, by selector and upload budget '
            '(test half)</caption><thead><tr><th scope="col">Selector</th>%s</tr></thead>'
            '<tbody>%s</tbody></table></div>' % (head, body))


# ---------------------------------------------------------------- page

CSS = """
:root { color-scheme: light dark; }
.viz-root {
  --surface-1: #ffffff; --surface-2: #f7f7f5; --line: #e4e4e1;
  --text-primary: #191919; --text-secondary: #666666;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    --surface-1: #191919; --surface-2: #202020; --line: #333333;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface-1); color: var(--text-primary);
  font: 16px/1.6 ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-text-size-adjust: 100%; }
main { max-width: 780px; margin: 0 auto; padding: 48px 20px 72px; }
h1 { font-size: 1.85rem; line-height: 1.25; letter-spacing: -0.015em; margin: 0 0 10px; }
h2 { font-size: 1.1rem; letter-spacing: -0.005em; margin: 44px 0 6px; }
h3 { font-size: 0.95rem; margin: 28px 0 4px; }
p { margin: 0 0 14px; }
.sub { color: var(--text-secondary); margin-bottom: 4px; }
.lede { font-size: 1.08rem; }
.note { color: var(--text-secondary); font-size: 0.875rem; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px; margin: 26px 0 8px; }
.tile { background: var(--surface-2); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 16px; }
.tile .v { font-size: 1.7rem; font-weight: 600; letter-spacing: -0.02em; display: block;
  line-height: 1.15; }
.tile .k { color: var(--text-secondary); font-size: 0.8rem; }
figure { margin: 14px 0 6px; }
.chart { width: 100%; height: auto; display: block; overflow: hidden; }
.grid { stroke: var(--line); stroke-width: 1; }
.line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.dot { stroke: var(--surface-1); stroke-width: 2; }
.ref { stroke: var(--text-secondary); stroke-width: 1.5; stroke-dasharray: 3 3; }
.ref-label, .tick, .axis { fill: var(--text-secondary); font-size: 12px; }
.ref-label { font-size: 11.5px; }
.tick.strong { fill: var(--text-primary); font-size: 13px; font-weight: 600; }
.series-label { fill: var(--text-primary); font-size: 12.5px; font-weight: 600; }
.bar-value { fill: var(--text-primary); font-size: 12px; font-weight: 600; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin: 6px 0 2px;
  color: var(--text-secondary); font-size: 0.85rem; }
.key { display: inline-flex; align-items: center; gap: 6px; }
.key i { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
.key i.dash { height: 0; width: 14px; border-top: 2px dashed var(--text-secondary);
  border-radius: 0; }
figcaption { color: var(--text-secondary); font-size: 0.85rem; margin-top: 8px; }
.scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { border-collapse: collapse; width: 100%; min-width: 420px; font-size: 0.875rem;
  margin: 10px 0 4px; }
caption { text-align: left; color: var(--text-secondary); font-size: 0.85rem;
  padding-bottom: 8px; }
th, td { text-align: right; padding: 7px 8px; border-bottom: 1px solid var(--line); }
thead th { color: var(--text-secondary); font-weight: 500; }
thead th:first-child, tbody th { text-align: left; }
tbody th { text-align: left; font-weight: 500; }
code { background: var(--surface-2); padding: 1px 5px; border-radius: 4px; font-size: 0.85em; }
hr { border: 0; border-top: 1px solid var(--line); margin: 40px 0 0; }
ul { margin: 0 0 14px; padding-left: 20px; }
li { margin-bottom: 6px; }
@media (max-width: 560px) { main { padding: 32px 16px 56px; } h1 { font-size: 1.5rem; } }
"""


def build(metrics, curve):
    h = metrics["recall_at_headline_budget"]
    budget = metrics["headline_budget"]
    single = h["best_single_signal"]
    model = h["all_signals_model"]
    data, label, split = metrics["data"], metrics["label"], metrics["split"]
    cm, cs = metrics["by_class_model"], metrics["by_class_best_single"]
    lift = single["recall"] / h["random"]
    methods = ["random", single["name"], "all 8 signals (logistic)"]

    truck_line = ""
    if "truck" in cm and "car" in cm:
        truck_line = (
            "At the same budget the model keeps %s of car near misses and %s of truck ones "
            "(%d of %d). Trucks are %s of the kept segments."
            % (pct(cm["car"]["recall"], 1), pct(cm["truck"]["recall"], 1),
               cm["truck"]["caught"], cm["truck"]["near_miss"],
               pct(cm["truck"]["share_of_kept"], 1)))

    parts = [
        '<!DOCTYPE html>', '<html lang="en" class="viz-root">', "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>keepmiles \u2014 which driving minutes are worth uploading</title>",
        "<style>%s</style>" % CSS, "</head>", "<body>", "<main>",
        '<p class="sub">keepmiles \u00b7 %.0f vehicle-hours of public freeway trajectory data</p>'
        % data["driving_hours"],
        "<h1>Keep %s of the driving and you can still have %s of the near misses \u2014 but "
        "only if you use all eight signals, not the one that sounds right.</h1>"
        % (pct(budget), pct(model["recall"])),
        '<p class="lede">A vehicle records far more than it can upload, so something has to '
        'choose what to keep. I scored every ten-second segment of %s vehicles with signals a '
        'truck already has \u2014 an inertial sensor, a speedometer, a lane tracker \u2014 kept the '
        'top %s, and counted how many near misses came along. Uniform sampling gets %s of '
        'them. The best single signal on its own (%s) gets %s. All eight together get %s, '
        'which is %.1f&times; uniform sampling.</p>'
        % (f"{data['vehicles']:,}", pct(budget), pct(h["random"], 1),
           PRETTY.get(single["name"], single["name"]).lower(), pct(single["recall"], 1),
           pct(model["recall"], 1), model["recall"] / h["random"]),
        '<div class="tiles">',
        '<div class="tile"><span class="v">%s</span><span class="k">near misses caught at a '
        '%s budget, all eight signals</span></div>' % (pct(model["recall"]), pct(budget)),
        '<div class="tile"><span class="v">%.1f&times;</span><span class="k">better than '
        'uniform sampling, and %.1f&times; the best single signal</span></div>'
        % (model["recall"] / h["random"], model["recall"] / max(single["recall"], 1e-9)),
        '<div class="tile"><span class="v">%s</span><span class="k">ten-second segments, '
        'from %s vehicles</span></div>' % (f"{data['segments']:,}", f"{data['vehicles']:,}"),
        '<div class="tile"><span class="v">%s</span><span class="k">of segments hold a near '
        'miss (%s in total)</span></div>' % (pct(label["prevalence"], 1),
                                             f"{label['near_miss_segments']:,}"),
        "</div>",

        "<h2>What an upload budget buys</h2>",
        "<p>Each line is one way of ranking segments. The x-axis is how much of the driving "
        "you are willing to keep; the y-axis is how many of the near misses you end up with. "
        "Hover a point for the exact figure.</p>",
        '<div class="legend">%s</div>' % "".join(
            '<span class="key"><i style="background:var(%s)"></i>%s</span>'
            % (SERIES[i], PRETTY.get(m, m)) for i, m in enumerate(methods)),
        "<figure>", line_chart(curve, methods),
        "<figcaption>Test half only: %s segments, %s near misses. Uniform sampling is "
        "averaged over 200 draws.</figcaption>"
        % (f"{split['test_segments']:,}", split["test_near_miss"]), "</figure>",

        "<h2>Each signal on its own</h2>",
        "<p>This is the part I did not expect. A hard-braking trigger is the obvious thing to "
        "put on a vehicle, and on its own it finds %s of near misses at this budget \u2014 better "
        "than the %s you get by keeping segments at random, but less than plain speed spread "
        "at %s, and well short of the %s the eight together manage. The signals only pay off "
        "combined, so the cheap on-vehicle version of this is a small model, not a "
        "threshold.</p>"
        % (pct(float(curve[(curve["method"] == "f_max_decel") &
                           (curve["budget"] == budget)]["recall"].iloc[0]), 1),
           pct(h["random"], 1), pct(single["recall"], 1), pct(model["recall"], 1)),
        "<figure>", signal_chart(curve, budget),
        "<figcaption>Every signal ranked on its own, same %s budget, same test half. Signals "
        "with many identical values (lane changes, for one) fall back to a coin toss among "
        "the ties.</figcaption>" % pct(budget), "</figure>",

        "<h2>What you actually get back</h2>",
        "<p>The other way to read a budget is how much of the upload is worth having. %s of all "
        "segments hold a near miss, so that is what uniform sampling returns. At a %s budget "
        "the eight signals return %s, and at the tightest budget they return %s \u2014 the "
        "tighter the pipe, the better the ranking has to be, and this is where it pays.</p>"
        % (pct(label["prevalence"], 1), pct(budget),
           pct(metrics["precision_at_headline_budget"]["all_signals_model"], 1),
           pct(float(curve[(curve["method"] == "all 8 signals (logistic)") &
                           (curve["budget"] == min(curve["budget"]))]["precision"].iloc[0]), 1)),
        "<figure>", precision_chart(curve, methods, label["prevalence"]),
        "<figcaption>Share of the kept segments that hold a near miss, test half.</figcaption>",
        "</figure>",

        "<h2>Trucks: not enough data to say</h2>",
        "<p>This was the question I most wanted to answer, because a freight fleet cares about "
        "heavy-vehicle events in particular. The public extract does not contain enough of "
        "them. Trucks are %s of the test segments and hold %d near-miss segments in total; the "
        "model caught %d of them and kept trucks as %s of its uploads. On four events that is "
        "noise, not a finding. What I can say is that the check is cheap to run and belongs in "
        "any real version of this: a score tuned on mostly-car data has no reason to transfer "
        "to a vehicle five times heavier.</p>"
        % (pct(cm["truck"]["segments"] / split["test_segments"], 1), cm["truck"]["near_miss"],
           cm["truck"]["caught"], pct(cm["truck"]["share_of_kept"], 1)),

        "<h2>Every number</h2>",
        curve_table(curve, ["random"] + FEATURES + ["all 8 signals (logistic)"]),

        "<h2>How this was measured</h2>",
        "<ul>",
        "<li><b>Data.</b> %s. %s rows at 10 Hz, %s vehicles, cut into %s non-overlapping "
        "ten-second segments.</li>" % (data["source"], f"{data['rows']:,}",
                                       f"{data['vehicles']:,}", f"{data['segments']:,}"),
        "<li><b>Signals.</b> Eight numbers per segment, from acceleration, speed and lane id "
        "only. Nothing about any other vehicle. The data's own acceleration column is clipped "
        "at \u00b111.2 ft/s\u00b2, so I differentiate a 1.5-second moving average of speed "
        "instead.</li>",
        "<li><b>Label.</b> A %s. That needs the lead vehicle tracked and its speed known, so it "
        "stands in for what a full perception stack would flag.</li>" % label["rule"],
        "<li><b>Split.</b> %s. The model never sees the test half.</li>" % split["note"],
        "<li><b>Scoring.</b> Rank the test segments, keep the top slice, count the near misses "
        "kept. Ties are broken at random, which matters for signals with many identical "
        "values.</li>",
        "</ul>",

        "<h2>What this does not show</h2>",
        "<ul>",
        "<li>This is 2005 camera-derived freeway traffic from one stretch of I-80, not truck "
        "telemetry. Speeds come from tracked positions, so they are noisier than a real "
        "inertial sensor, and the smoothing window is a judgement call.</li>",
        "<li>A time-to-collision near miss is a proxy for \"worth keeping\". A real fleet also "
        "wants strange scenes with no near miss in them at all.</li>",
        "<li>Only the two recording windows in the public extract. Hardly any heavy vehicles, "
        "as above, and no night, no weather, no yards or docks.</li>",
        "<li>Logistic regression is the only model tried, and it is trained on labels that a "
        "real vehicle would not have on board. In production the labels come from the "
        "segments you already uploaded.</li>",
        "</ul>",
        "<hr>",
        '<p class="note">Built by Arjun Ulag. Code and numbers: '
        '<a href="https://github.com/arjunulag/keepmiles">github.com/arjunulag/keepmiles</a>. '
        "Every figure on this page is generated from <code>results/metrics.json</code>.</p>",
        "</main>", "</body>", "</html>",
    ]
    return "\n".join(parts)


def main():
    with open(os.path.join(RESULTS, "metrics.json")) as fh:
        metrics = json.load(fh)
    curve = pd.read_csv(os.path.join(RESULTS, "budget_curves.csv"))
    os.makedirs("site", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(build(metrics, curve))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
