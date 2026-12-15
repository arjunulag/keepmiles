# keepmiles

Which ten seconds of driving are worth uploading, when you can only keep a few percent of them?

## Why I built this

A vehicle that drives all day records far more than it can send home. Somebody has to decide what to keep, and the obvious answer is a hard-braking trigger. I wanted to know how good that answer actually is, and whether cheap signals a vehicle already has can beat keeping segments at random. I could test it because there is public freeway data with every vehicle's position at 10 Hz, which is enough to work out, after the fact, which moments were worth keeping.

## What it does

It takes 35 vehicle-hours of public freeway trajectory data, cuts it into 12,733 ten-second segments, scores each one with signals a vehicle can get from an inertial sensor, a speedometer and a lane tracker, and asks: if you keep only the top 5%, how many of the near misses do you still have?

## How it works

1. Download the NGSIM I-80 trajectories from the US DOT open data portal (`keepmiles/fetch.py`). Public domain, no account.
2. Cut each vehicle's track into non-overlapping ten-second segments (`keepmiles/segments.py`).
3. Per segment, compute eight **ego-only** numbers: hardest braking, hardest acceleration, acceleration spread, biggest jerk, mean speed, speed spread, lowest speed, lane changes. Nothing about any other vehicle.
4. Label a segment a near miss if the time to collision with the tracked lead vehicle stays under 1.5 seconds for at least half a second. That calculation needs the lead vehicle's speed, so it stands in for what a full perception stack would flag.
5. Split by time: the earliest 60% of segments train, the latest 40% test. Rank the test segments, keep the top slice, count the near misses kept (`keepmiles/triage.py`, `keepmiles/run.py`).

## Results

At a 5% upload budget, on the test half (5,093 segments, 187 near misses):

| Selector | Near misses caught | Share of the upload that holds a near miss |
|---|---|---|
| Uniform sampling | 4.9% | 3.7% (the base rate) |
| Hardest braking alone | 12.3% | — |
| Best single signal (speed spread) | 15.5% (95% CI 11.0–21.4) | 11.4% |
| All eight signals, logistic regression | 27.3% (95% CI 21.4–34.1) | 20.0% |

The surprise was that the obvious trigger is the weak one. Hard braking on its own finds 12.3% of near misses, below plain speed spread at 15.5%, and well below the 27.3% the eight get together. At the tightest budget, 1% of the driving, the gap is wider still: hard braking finds 1.1% of near misses, which is what keeping segments at random gets you (1.0%), while the eight together find 4.8%.

Full numbers, including every signal at every budget: `results/summary.md` and `results/metrics.json`. The static report in `site/index.html` is generated from those files.

## Limitations

- This is 2005 camera-derived freeway traffic from one stretch of I-80, not vehicle telemetry. Speeds come from tracked positions, so they are noisier than an inertial sensor would be.
- The data's own acceleration column is clipped at ±11.2 ft/s² and about 8% of samples sit exactly on that rail, so I ignore it and differentiate a 1.5-second moving average of speed. The length of that window is a judgement call and it moves the single-signal numbers around by a few points.
- A time-to-collision near miss is a stand-in for "worth keeping". A real fleet also wants strange scenes with no near miss in them.
- Hardly any heavy vehicles: 4 near-miss truck segments in the test half, so there is nothing to say yet about whether a score like this treats them fairly. The check is in the code (`by_class`) and it should be rerun on data that has enough of them.
- The model is trained on labels a vehicle would not have on board. In a real system those labels come from the segments you already uploaded.
- Logistic regression is the only model tried.

## How to run it

```
pip install -r requirements.txt
python -m keepmiles.fetch     # about 310 MB into data/, takes 15 minutes
python -m keepmiles.run       # writes results/
python -m keepmiles.report    # writes site/index.html
python -m pytest tests        # 13 tests, no network needed
```

## Data and privacy

The only data is the public NGSIM vehicle trajectory set from `data.transportation.gov` (dataset `8ect-6jqj`), released by the US Department of Transportation. It holds no personal information: vehicles are anonymous numbered tracks on a freeway, recorded from cameras in 2005. Nothing is uploaded anywhere, and the downloaded files stay out of the repository.
