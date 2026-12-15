"""Turn raw NGSIM trajectory rows into fixed-length segments with features and labels.

Units in the NGSIM data are feet, feet/second and feet/second^2. Time is a
millisecond epoch sampled at 10 Hz.

Two kinds of column come out of here:

* `f_*` features: things a truck can measure with an IMU, a speedometer and a
  lane tracker. No other vehicles involved.
The NGSIM `v_acc` column is clipped at +-11.2 ft/s^2 and about 8% of samples sit
exactly on that rail, so nearly every 10-second window touches it. I ignore that
column and differentiate a lightly smoothed speed instead.

* the `near_miss` label: needs the lead vehicle tracked and its speed known, so
  it stands in for "the perception stack saw something worth keeping".
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HZ = 10
SMOOTH_FRAMES = 15            # 1.5 s moving average before differentiating speed
SEG_FRAMES = 10 * HZ          # 10-second segments
WINDOW_GAP_S = 60             # a jump this big means a new recording window
NUMERIC = [
    "vehicle_id", "global_time", "local_y", "v_vel", "v_acc", "v_class",
    "v_length", "lane_id", "space_headway", "time_headway", "preceding",
]


def load_raw(pattern="data/raw/*.json"):
    frames = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            frames.append(pd.DataFrame(json.load(fh)))
    if not frames:
        raise SystemExit("no raw data; run keepmiles/fetch.py first")
    df = pd.concat(frames, ignore_index=True)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["vehicle_id", "global_time", "v_vel"])


def assign_windows(df):
    """NGSIM vehicle ids restart in each 15-minute recording window."""
    times = np.sort(df["global_time"].unique())
    gaps = np.diff(times) > WINDOW_GAP_S * 1000
    bounds = times[1:][gaps]
    df = df.copy()
    df["window"] = np.searchsorted(bounds, df["global_time"], side="right")
    df["track"] = df["window"].astype(str) + "-" + df["vehicle_id"].astype(int).astype(str)
    return df


def add_lead_speed(df):
    """Attach the lead vehicle's speed and length at the same instant."""
    lead = df[["window", "vehicle_id", "global_time", "v_vel", "v_length"]].rename(
        columns={"vehicle_id": "preceding", "v_vel": "lead_vel", "v_length": "lead_len"}
    )
    lead = lead.drop_duplicates(["window", "preceding", "global_time"])
    out = df.merge(lead, on=["window", "preceding", "global_time"], how="left")
    return out


def time_to_collision(df):
    """Seconds until the ego vehicle reaches the lead vehicle, if it is closing."""
    gap = (df["space_headway"] - df["lead_len"]).clip(lower=0.0)
    closing = df["v_vel"] - df["lead_vel"]
    ttc = np.where(closing > 0.1, gap / closing, np.inf)
    ttc = np.where(df["preceding"].fillna(0) > 0, ttc, np.inf)
    ttc = np.where(df["lead_vel"].notna(), ttc, np.inf)
    return pd.Series(ttc, index=df.index)


def add_smooth_accel(df):
    """Acceleration from a 1.5 s moving average of speed, in ft/s^2.

    The data's own acceleration column is clipped at +-11.2 ft/s^2, so it cannot
    separate a firm brake from an emergency one. Speed here is itself derived
    from tracked positions, so it needs smoothing before differentiating: with a
    0.5 s window the 99th percentile of peak braking comes out near 2 g, which is
    not a thing a car on a freeway does. 1.5 s brings it to about 0.67 g.
    """
    df = df.copy()
    g = df.groupby("track")["v_vel"]
    df["v_smooth"] = g.transform(
        lambda s: s.rolling(SMOOTH_FRAMES, center=True, min_periods=1).mean())
    df["a_est"] = df.groupby("track")["v_smooth"].transform(
        lambda s: s.diff() * HZ).fillna(0.0)
    return df


def _runs_at_least(flags, n):
    """True if the boolean array has a run of at least n consecutive Trues."""
    run = best = 0
    for v in flags:
        run = run + 1 if v else 0
        best = max(best, run)
    return best >= n


def build_segments(df, ttc_threshold=1.5, hold_frames=5, min_frames=SEG_FRAMES):
    """One row per 10-second slice of one vehicle's track."""
    df = assign_windows(df)
    df = add_lead_speed(df)
    df = df.sort_values(["track", "global_time"])
    df = add_smooth_accel(df)
    df["ttc"] = time_to_collision(df)

    rows = []
    for track, g in df.groupby("track", sort=False):
        g = g.reset_index(drop=True)
        n_seg = len(g) // min_frames
        for k in range(n_seg):
            s = g.iloc[k * min_frames:(k + 1) * min_frames]
            vel = s["v_vel"].to_numpy(float)
            acc = s["a_est"].to_numpy(float)
            jerk = np.diff(acc) * HZ
            lanes = s["lane_id"].to_numpy(float)
            rows.append({
                "segment_id": "%s-%02d" % (track, k),
                "track": track,
                "window": int(s["window"].iloc[0]),
                "start_time": int(s["global_time"].iloc[0]),
                "v_class": int(s["v_class"].iloc[0]),
                "f_max_decel": float(max(0.0, -acc.min())),
                "f_max_accel": float(max(0.0, acc.max())),
                "f_accel_std": float(acc.std()),
                "f_max_jerk": float(np.abs(jerk).max()) if len(jerk) else 0.0,
                "f_speed_mean": float(vel.mean()),
                "f_speed_std": float(vel.std()),
                "f_speed_min": float(vel.min()),
                "f_lane_changes": float((np.diff(lanes) != 0).sum()),
                "min_ttc": float(s["ttc"].min()),
                "near_miss": int(_runs_at_least(
                    (s["ttc"].to_numpy(float) < ttc_threshold), hold_frames)),
            })
    out = pd.DataFrame(rows)
    return out


FEATURES = [
    "f_max_decel", "f_max_accel", "f_accel_std", "f_max_jerk",
    "f_speed_mean", "f_speed_std", "f_speed_min", "f_lane_changes",
]

CLASS_NAMES = {1: "motorcycle", 2: "car", 3: "truck"}


def main(out_path="results/segments.csv"):
    df = load_raw()
    seg = build_segments(df)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    seg.to_csv(out_path, index=False)
    print("rows", len(df), "segments", len(seg), "near-miss", int(seg["near_miss"].sum()))


if __name__ == "__main__":
    main()
