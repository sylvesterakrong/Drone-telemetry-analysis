"""Filtering utilities for drone telemetry

Provides functions to clean GPS and IMU data using:
- moving average
- Butterworth low-pass filter
- a simple 1D Kalman smoother
- jump detection based on speed thresholds

Also contains a small CLI helper to demonstrate usage.

Usage (as module):
    from scripts.filtering import clean_gps, clean_imu

Usage (CLI):
    python scripts/filtering.py --input ../data/your.csv --output ../data/cleaned.csv --clean-gps kalman
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def moving_average(arr: np.ndarray, window: int = 5) -> np.ndarray:
    s = pd.Series(arr)
    return s.rolling(window=window, center=True, min_periods=1).mean().to_numpy()


def butterworth_lowpass(
    arr: np.ndarray, cutoff: float, fs: float, order: int = 4
) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass filter.

    NaNs are linearly interpolated before filtering and restored if they were
    at the ends of the signal.
    """
    x = np.asarray(arr, dtype=float)
    n = len(x)
    if n == 0:
        return x

    # Handle NaNs with simple interpolation
    idx = np.arange(n)
    nan_mask = np.isnan(x)
    if nan_mask.any():
        try:
            x[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], x[~nan_mask])
        except Exception:
            # if interpolation fails (all NaNs), return array of NaNs
            return np.full_like(x, np.nan)

    nyq = 0.5 * fs
    normal_cutoff = float(cutoff) / nyq
    b, a = signal.butter(order, normal_cutoff, btype="low", analog=False)
    y = signal.filtfilt(b, a, x, method="pad")
    return y


class SimpleKalman1D:
    """Very small 1D Kalman smoother for demonstration.

    Not a full-featured Kalman library, but stable enough for smoothing noisy
    GPS/IMU 1D signals when process/measurement variances are tuned.
    """

    def __init__(
        self,
        process_var: float = 1e-5,
        meas_var: float = 1e-2,
        initial: float | None = None,
    ):
        self.q = float(process_var)
        self.r = float(meas_var)
        self.x = initial
        self.p = 1.0 if initial is not None else None

    def smooth(self, measurements: Iterable[float]) -> np.ndarray:
        z = np.asarray(list(measurements), dtype=float)
        n = len(z)
        if n == 0:
            return z

        out = np.empty(n, dtype=float)
        # initialize
        if self.x is None:
            # pick first non-nan as initial state
            first_idx = np.where(~np.isnan(z))[0]
            if len(first_idx) == 0:
                return np.full(n, np.nan)
            i0 = first_idx[0]
            self.x = z[i0]
            self.p = 1.0
            # fill earlier positions with initial value
            out[:i0] = self.x
            start = i0
        else:
            start = 0

        for i in range(start, n):
            meas = z[i]
            # prediction: x stays same, p increases by process variance
            self.p = (self.p if self.p is not None else 1.0) + self.q
            if np.isnan(meas):
                # no update step
                out[i] = self.x
                continue
            # Kalman gain
            k = self.p / (self.p + self.r)
            # update
            self.x = self.x + k * (meas - self.x)
            self.p = (1 - k) * self.p
            out[i] = self.x

        return out


def haversine_meters(lat1, lon1, lat2, lon2):
    # approximate haversine distance in meters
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
    lat: np.ndarray, lon: np.ndarray, times: np.ndarray | None = None
) -> np.ndarray:
    """Compute speed (m/s) between successive lat/lon points.

    times: optional 1D array in seconds; if None, uniform 1-second intervals are assumed.
    Returns array of length n with first element 0 and subsequent values speeds between points.
    """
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
        dt[dt == 0] = np.nan  # avoid divide by zero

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


def detect_speed_jumps(speeds: np.ndarray, threshold_std: float = 3.0) -> np.ndarray:
    """Return boolean mask where speed is considered a jump/outlier.

    threshold_std: multiple of std above the mean to mark a jump.
    """
    s = np.asarray(speeds, dtype=float)
    # ignore NaNs for mean/std
    mean = np.nanmean(s)
    std = np.nanstd(s)
    if np.isnan(mean) or np.isnan(std) or std == 0:
        return np.zeros_like(s, dtype=bool)
    return s > (mean + threshold_std * std)


def interpolate_series(series: pd.Series, method: str = "linear") -> pd.Series:
    return series.interpolate(method=method).ffill().bfill()


def clean_gps(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    method: str = "kalman",
    fs: float = 1.0,
    **kwargs,
) -> Tuple[pd.Series, pd.Series]:
    """Return cleaned (lat, lon) series.

    method: 'kalman' | 'butter' | 'ma' | 'none'
    fs: sampling frequency in Hz for filters that need it
    kwargs: method-specific parameters
    """
    lat = df[lat_col].copy().astype(float)
    lon = df[lon_col].copy().astype(float)

    # Fill small gaps before smoothing to avoid filter issues
    lat_i = interpolate_series(lat, method="linear")
    lon_i = interpolate_series(lon, method="linear")

    if method == "kalman":
        pv = kwargs.get("process_variance", 1e-5)
        mv = kwargs.get("measurement_variance", 1e-3)
        kf_lat = SimpleKalman1D(process_variance=pv, meas_var=mv, initial=lat_i.iloc[0])
        kf_lon = SimpleKalman1D(process_variance=pv, meas_var=mv, initial=lon_i.iloc[0])
        lat_f = kf_lat.smooth(lat_i.values)
        lon_f = kf_lon.smooth(lon_i.values)
    elif method == "butter":
        cutoff = kwargs.get("cutoff", 0.5)
        order = kwargs.get("order", 3)
        lat_f = butterworth_lowpass(lat_i.values, cutoff=cutoff, fs=fs, order=order)
        lon_f = butterworth_lowpass(lon_i.values, cutoff=cutoff, fs=fs, order=order)
    elif method == "ma":
        window = kwargs.get("window", 5)
        lat_f = moving_average(lat_i.values, window=window)
        lon_f = moving_average(lon_i.values, window=window)
    else:
        lat_f = lat_i.values
        lon_f = lon_i.values

    return pd.Series(lat_f, index=df.index), pd.Series(lon_f, index=df.index)


def clean_imu(
    df: pd.DataFrame,
    cols: List[str],
    method: str = "butter",
    fs: float = 50.0,
    **kwargs,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in cols:
        data = df[c].astype(float)
        data_i = interpolate_series(data, method="linear")
        if method == "butter":
            cutoff = kwargs.get("cutoff", 5.0)
            order = kwargs.get("order", 4)
            out[c] = butterworth_lowpass(
                data_i.values, cutoff=cutoff, fs=fs, order=order
            )
        elif method == "ma":
            window = kwargs.get("window", 5)
            out[c] = moving_average(data_i.values, window=window)
        else:
            out[c] = data_i.values
    return out


def example_pipeline(
    input_csv: str | Path, output_csv: str | Path, *, gps_method: str = "kalman"
) -> None:
    """Simple example pipeline that reads CSV, cleans GPS/IMU and writes cleaned CSV."""
    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    df = pd.read_csv(input_csv)

    logger.info("Cleaning GPS using %s", gps_method)
    lat_f, lon_f = clean_gps(df, method=gps_method)
    df["latitude_clean"] = lat_f
    df["longitude_clean"] = lon_f

    imu_cols = [
        c
        for c in df.columns
        if c.lower().startswith("accel") or c.lower().startswith("gyro")
    ]
    if imu_cols:
        logger.info("Cleaning IMU cols: %s", imu_cols)
        imu_clean = clean_imu(df, imu_cols)
        for c in imu_cols:
            df[c + "_clean"] = imu_clean[c]

    # compute speeds and detect jumps
    speeds = calc_speeds(df["latitude_clean"].values, df["longitude_clean"].values)
    df["speed_m_s"] = speeds
    jumps = detect_speed_jumps(speeds)
    df["gps_jump"] = jumps.astype(int)

    df.to_csv(output_csv, index=False)
    logger.info("Wrote cleaned data to %s", output_csv)


def _cli() -> None:
    p = argparse.ArgumentParser(description="Telemetry filtering utility")
    p.add_argument("--input", "-i", required=True, help="Input CSV path")
    p.add_argument("--output", "-o", required=True, help="Output CSV path")
    p.add_argument(
        "--clean-gps", choices=["kalman", "butter", "ma", "none"], default="kalman"
    )
    args = p.parse_args()
    example_pipeline(args.input, args.output, gps_method=args.clean_gps)


if __name__ == "__main__":
    _cli()
