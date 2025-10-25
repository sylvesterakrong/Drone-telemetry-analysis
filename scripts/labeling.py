"""Labeling utilities for drone telemetry telemetry.

This module computes engineered features and heuristic labels useful for
anomaly detection and model training. It is intentionally conservative with
missing columns and provides a CLI for quick runs.

Features / labels produced:
- speed_m_s: speed computed from latitude/longitude (haversine)
- speed_diff: absolute diff of speed
- imu_var: mean variance across provided IMU axes over rolling window
- battery_drop: diff of battery percentage
- unstable_battery: boolean (sudden drop > threshold)
- wind_spike: diff of wind speed
- unstable_wind: boolean (spike > threshold)
- gps_anomaly: boolean (speed_diff > threshold)
- unstable_flight: boolean (battery or wind unstable)

Usage (as module):
    from scripts.labeling import label_dataframe
    df_labeled = label_dataframe(df)

Usage (CLI):
    python scripts/labeling.py --input ../data/cleaned.csv --output ../data/labeled.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

try:
    # reuse distance/speed helpers when available
    from scripts.filtering import calc_speeds
except Exception:
    # fallback implementation
    def haversine_meters(lat1, lon1, lat2, lon2):
        R = 6371000.0
        phi1 = np.radians(lat1)
        phi2 = np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlambda = np.radians(lon2 - lon1)
        a = (
            np.sin(dphi / 2.0) ** 2
            + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
        )
        return 2 * R * np.arcsin(np.sqrt(a))

    def calc_speeds(
        lat: Iterable[float],
        lon: Iterable[float],
        times: Optional[Iterable[float]] = None,
    ) -> np.ndarray:
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        n = len(lat)
        if n == 0:
            return np.array([])
        if times is None:
            dt = np.ones(n)
        else:
            t = np.asarray(times, dtype=float)
            dt = np.diff(t, prepend=t[0])
            dt[dt == 0] = np.nan
        speeds = np.zeros(n, dtype=float)
        for i in range(1, n):
            if (
                np.isnan(lat[i])
                or np.isnan(lon[i])
                or np.isnan(lat[i - 1])
                or np.isnan(lon[i - 1])
                or np.isnan(dt[i])
            ):
                speeds[i] = np.nan
            else:
                d = haversine_meters(lat[i - 1], lon[i - 1], lat[i], lon[i])
                speeds[i] = d / dt[i]
        return speeds


def imu_variance(df: pd.DataFrame, imu_cols: List[str], window: int = 10) -> pd.Series:
    """Compute mean variance across IMU axes over rolling window."""
    present = [c for c in imu_cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    var = df[present].rolling(window=window, min_periods=1).var()
    return var.mean(axis=1)


def label_dataframe(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    imu_cols: Optional[List[str]] = None,
    battery_col: str = "Battery Remaining (%)",
    wind_col: str = "Wind Speed (m/s)",
    speed_diff_thresh: float = 10.0,
    battery_drop_thresh: float = 10.0,
    wind_spike_thresh: float = 5.0,
    imu_window: int = 10,
) -> pd.DataFrame:
    """Return a copy of df with engineered features and labels added.

    The function tolerates missing columns and will create NaNs for the
    derived features if source data is missing.
    """
    out = df.copy()

    # compute speeds if lat/lon present
    if lat_col in df.columns and lon_col in df.columns:
        speeds = calc_speeds(out[lat_col].values, out[lon_col].values)
        out["speed_m_s"] = speeds
        out["speed_diff"] = np.abs(out["speed_m_s"].diff())
    else:
        out["speed_m_s"] = np.nan
        out["speed_diff"] = np.nan

    # IMU variance
    if imu_cols is None:
        # try common names
        candidates = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
        imu_cols = [c for c in candidates if c in df.columns]
    out["imu_var"] = imu_variance(out, imu_cols, window=imu_window)

    # battery drop
    if battery_col in out.columns:
        out["battery_drop"] = out[battery_col].diff().fillna(0)
        out["unstable_battery"] = (
            out["battery_drop"] < -abs(battery_drop_thresh)
        ).astype(int)
    else:
        out["battery_drop"] = np.nan
        out["unstable_battery"] = 0

    # wind spike
    if wind_col in out.columns:
        out["wind_spike"] = out[wind_col].diff().fillna(0)
        out["unstable_wind"] = (out["wind_spike"] > abs(wind_spike_thresh)).astype(int)
    else:
        out["wind_spike"] = np.nan
        out["unstable_wind"] = 0

    # gps anomaly
    out["gps_anomaly"] = (out["speed_diff"] > abs(speed_diff_thresh)).astype(int)

    # unstable flight label
    out["unstable_flight"] = (
        (out["unstable_battery"] == 1) | (out["unstable_wind"] == 1)
    ).astype(int)

    return out


def save_labeled(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _cli() -> None:
    p = argparse.ArgumentParser(description="Label telemetry CSV with heuristic labels")
    p.add_argument("--input", "-i", required=True, help="Input CSV (cleaned)")
    p.add_argument(
        "--output", "-o", required=True, help="Output CSV to write labeled data"
    )
    p.add_argument(
        "--speed-thresh", type=float, default=10.0, help="Speed diff threshold (m/s)"
    )
    p.add_argument(
        "--battery-drop", type=float, default=10.0, help="Battery drop threshold (%)"
    )
    p.add_argument(
        "--wind-spike", type=float, default=5.0, help="Wind spike threshold (m/s)"
    )
    args = p.parse_args()

    input_csv = Path(args.input)
    output_csv = Path(args.output)
    df = pd.read_csv(input_csv)
    labeled = label_dataframe(
        df,
        speed_diff_thresh=args.speed_thresh,
        battery_drop_thresh=args.battery_drop,
        wind_spike_thresh=args.wind_spike,
    )
    save_labeled(labeled, output_csv)
    print(f"Labeled data written to {output_csv}")


if __name__ == "__main__":
    _cli()
