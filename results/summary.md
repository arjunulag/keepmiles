# Results

All numbers below come from `keepmiles/run.py` on the data in `data/raw/`.

## Data

- 1,386,047 rows of 10 Hz trajectory data, 2,239 vehicles, 12,733 ten-second segments (35.37 hours of driving).
- Label: a run of at least 0.5 s with time-to-collision under 1.5 s to the tracked lead vehicle. 454 segments (3.6% of all segments).
- Split by time: the earliest 60% of segments train (7640 segments), the latest 40% test (5093 segments, 187 near-miss).

## Recall at a 5.0% upload budget (test window)

| Selector | Near-miss segments caught |
|---|---|
| Uniform sampling | 4.9% |
| Best single signal (`f_speed_std`) | 15.5% (95% CI 11.0% to 21.4%) |
| All 8 signals, logistic regression | 27.3% (95% CI 21.4% to 34.1%) |

## By vehicle class, same 5.0% budget

| Class | Segments | Near-miss | Caught by the model | Recall | Caught by `f_speed_std` | Recall |
|---|---|---|---|---|---|---|
| motorcycle | 21 | 4 | 1 | 25.0% | 1 | 25.0% |
| car | 4892 | 179 | 50 | 27.9% | 27 | 15.1% |
| truck | 180 | 4 | 0 | 0.0% | 1 | 25.0% |

## What share of the kept segments hold a near miss (5.0% budget)

- Uniform sampling, which is just the base rate: 3.7%
- Best single signal: 11.4%
- All 8 signals: 20.0%

## Full budget curves

| Selector | 1.0% | 2.0% | 5.0% | 10.0% | 20.0% |
|---|---|---|---|---|---|
| random | 1.0% | 2.0% | 4.9% | 9.9% | 20.1% |
| f_max_decel | 1.1% | 3.2% | 12.3% | 24.6% | 40.6% |
| f_max_accel | 1.1% | 2.1% | 9.1% | 19.3% | 29.9% |
| f_accel_std | 1.6% | 4.3% | 11.2% | 27.8% | 43.9% |
| f_max_jerk | 0.5% | 3.7% | 9.1% | 16.0% | 27.3% |
| f_speed_mean | 0.5% | 1.1% | 1.1% | 4.3% | 8.6% |
| f_speed_std | 3.2% | 8.6% | 15.5% | 25.1% | 39.0% |
| f_speed_min | 0.0% | 0.5% | 0.5% | 1.6% | 7.5% |
| f_lane_changes | 3.2% | 5.9% | 13.4% | 20.3% | 32.6% |
| all 8 signals (logistic) | 4.8% | 12.3% | 27.3% | 39.6% | 59.4% |
