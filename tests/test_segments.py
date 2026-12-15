import numpy as np
import pandas as pd
import pytest

from keepmiles.segments import (assign_windows, build_segments, time_to_collision,
                                _runs_at_least)


def test_runs_at_least():
    assert _runs_at_least([False, True, True, True, False], 3)
    assert not _runs_at_least([True, True, False, True, True], 3)
    assert not _runs_at_least([], 1)


def test_assign_windows_splits_on_a_long_gap():
    df = pd.DataFrame({
        "global_time": [0, 100, 200, 200_000, 200_100],
        "vehicle_id": [1, 1, 1, 1, 1],
        "v_vel": [10.0] * 5,
    })
    out = assign_windows(df)
    assert list(out["window"]) == [0, 0, 0, 1, 1]
    assert out["track"].nunique() == 2


def test_ttc_only_counts_a_closing_gap():
    df = pd.DataFrame({
        "space_headway": [100.0, 100.0, 100.0],
        "lead_len": [20.0, 20.0, np.nan],
        "v_vel": [50.0, 30.0, 50.0],
        "lead_vel": [30.0, 50.0, np.nan],
        "preceding": [7, 7, 0],
    })
    ttc = time_to_collision(df)
    assert ttc.iloc[0] == pytest.approx(80.0 / 20.0)   # closing
    assert np.isinf(ttc.iloc[1])                       # pulling away
    assert np.isinf(ttc.iloc[2])                       # nothing in front


def _track(vehicle_id, speed, window_offset=0):
    n = len(speed)
    return pd.DataFrame({
        "vehicle_id": vehicle_id,
        "global_time": np.arange(n) * 100 + window_offset,
        "v_vel": speed,
        "v_acc": 0.0,
        "v_class": 3,
        "v_length": 60.0,
        "lane_id": 2,
        "space_headway": 0.0,
        "time_headway": 0.0,
        "preceding": 0,
        "local_y": np.arange(n) * 4.0,
    })


def test_build_segments_shape_and_features():
    # Steady 40 ft/s, then a brake of 1 ft/s per frame (10 ft/s^2) for 40 frames,
    # long enough that the 1.5 s smoothing window keeps the full rate.
    speed = np.full(250, 40.0)
    speed[30:70] = 40.0 - np.arange(1, 41)
    speed[70:] = 0.0
    seg = build_segments(_track(1, speed))
    assert len(seg) == 2                       # 250 frames -> two 100-frame segments
    assert seg.loc[0, "f_max_decel"] == pytest.approx(10.0, abs=0.5)
    assert seg.loc[1, "f_max_decel"] == 0.0    # steady again in the second segment
    assert (seg["near_miss"] == 0).all()       # no lead vehicle, so no label


def test_clipped_acceleration_column_is_ignored():
    speed = np.full(120, 30.0)
    track = _track(1, speed)
    track["v_acc"] = -11.2                     # the data's clipped rail
    seg = build_segments(track)
    assert seg.loc[0, "f_max_decel"] == pytest.approx(0.0, abs=1e-6)


def test_near_miss_needs_a_sustained_close_gap():
    n = 100
    df = pd.DataFrame({
        "vehicle_id": 1, "global_time": np.arange(n) * 100, "v_vel": 50.0,
        "v_acc": 0.0, "v_class": 2, "v_length": 15.0, "lane_id": 1,
        "space_headway": 100.0, "time_headway": 2.0, "preceding": 2,
        "local_y": np.arange(n) * 5.0,
    })
    lead = df.copy()
    lead["vehicle_id"] = 2
    lead["preceding"] = 0
    lead["v_vel"] = 50.0
    # 6 frames where the lead vehicle is 30 ft/s slower: gap 85 ft -> TTC 2.8 s
    lead.loc[10:15, "v_vel"] = 20.0
    both = pd.concat([df, lead], ignore_index=True)
    assert build_segments(both, ttc_threshold=1.5).loc[0, "near_miss"] == 0
    assert build_segments(both, ttc_threshold=3.0).loc[0, "near_miss"] == 1
