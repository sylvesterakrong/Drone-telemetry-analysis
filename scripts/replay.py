"""Telemetry replay utility.

Play back GPS/altitude telemetry from a CSV file using matplotlib animation.

Features:
- Read CSV with timestamp or fixed-rate sampling
- Play at real-time speed or sped-up using --speed
- Show moving marker with optional trail and altitude subplot
- Optionally save animation to MP4 (requires ffmpeg)

Usage:
    python scripts/replay.py --input ../data/cleaned.csv --lat latitude --lon longitude --time timestamp --speed 5.0

If no --time column is provided, the file will be played at fixed interval (--interval-ms).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import pandas as pd


def load_dataframe(path: Path, time_col: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if time_col and time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    return df


def prepare_timing(
    df: pd.DataFrame, time_col: Optional[str], interval_ms: int, speed: float
) -> np.ndarray:
    n = len(df)
    if (
        time_col
        and time_col in df.columns
        and pd.api.types.is_datetime64_any_dtype(df[time_col])
    ):
        times = df[time_col].view("int64") / 1e9  # seconds
        deltas = np.diff(times, prepend=times[0])
        # scale by speed factor: higher speed -> shorter delays
        delays = deltas / speed
        # ensure non-negative
        delays = np.clip(delays, 0, None)
        return delays
    else:
        # uniform interval
        return np.full(n, interval_ms / 1000.0 / speed)


def replay_plot(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    alt_col: Optional[str] = None,
    time_col: Optional[str] = None,
    interval_ms: int = 200,
    speed: float = 1.0,
    trail: int = 50,
    save: Optional[Path] = None,
):
    lat = df[lat_col].to_numpy(dtype=float)
    lon = df[lon_col].to_numpy(dtype=float)
    n = len(df)

    delays = prepare_timing(df, time_col, interval_ms, speed)

    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 2)
    ax_map = fig.add_subplot(gs[:, 0])
    if alt_col and alt_col in df.columns:
        ax_alt = fig.add_subplot(gs[0, 1])
        ax_info = fig.add_subplot(gs[1, 1])
        show_alt = True
        alt = df[alt_col].to_numpy(dtype=float)
    else:
        ax_alt = None
        ax_info = fig.add_subplot(gs[:, 1])
        show_alt = False

    ax_map.set_title("GPS Replay")
    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")
    (sc,) = ax_map.plot([], [], "o", color="red")
    (trail_line,) = ax_map.plot([], [], "-", color="orange", alpha=0.6)

    if show_alt:
        (alt_line,) = ax_alt.plot([], [], "-b")
        ax_alt.set_title("Altitude")
        ax_alt.set_xlabel("Frame")
        ax_alt.set_ylabel("Altitude")

    ax_info.axis("off")
    info_text = ax_info.text(0.01, 0.95, "", va="top")

    # set map limits with a margin
    margin = 0.01
    ax_map.set_xlim(np.nanmin(lon) - margin, np.nanmax(lon) + margin)
    ax_map.set_ylim(np.nanmin(lat) - margin, np.nanmax(lat) + margin)

    frames = list(range(n))

    # generator that yields frame index and delays
    def frame_generator():
        for i in frames:
            yield i

    # animation update
    def update(i):
        # plot current marker
        sc.set_data(lon[i], lat[i])
        # trail
        start = max(0, i - trail)
        trail_line.set_data(lon[start : i + 1], lat[start : i + 1])
        # altitude
        if show_alt:
            alt_line.set_data(np.arange(i + 1), alt[: i + 1])
            ax_alt.set_xlim(0, n)
            ax_alt.set_ylim(np.nanmin(alt) - 5, np.nanmax(alt) + 5)
        # info
        info_text.set_text(
            f"Frame: {i+1}/{n}\nLat: {lat[i]:.6f}\nLon: {lon[i]:.6f}"
            + (f"\nAlt: {alt[i]:.2f}" if show_alt else "")
        )
        return sc, trail_line, info_text

    ani = animation.FuncAnimation(
        fig, update, frames=frame_generator, interval=interval_ms, blit=False
    )

    if save:
        try:
            Writer = animation.writers["ffmpeg"]
            writer = Writer(
                fps=1000 / max(1, interval_ms), metadata=dict(artist="telemetry-replay")
            )
            ani.save(str(save), writer=writer)
            print(f"Saved animation to {save}")
        except Exception as e:
            print("Failed to save animation (ffmpeg required):", e)

    plt.show()


def _cli():
    p = argparse.ArgumentParser(description="Replay telemetry CSV")
    p.add_argument("--input", "-i", required=True, help="Input CSV file")
    p.add_argument("--lat", default="latitude", help="Latitude column name")
    p.add_argument("--lon", default="longitude", help="Longitude column name")
    p.add_argument(
        "--alt", default="Altitude (meters)", help="Altitude column name (optional)"
    )
    p.add_argument("--time", default=None, help="Timestamp column name (optional)")
    p.add_argument(
        "--interval-ms",
        type=int,
        default=200,
        help="Default frame interval in ms if no time column",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (higher = faster)",
    )
    p.add_argument("--trail", type=int, default=50, help="Trail length in frames")
    p.add_argument("--save", default=None, help="Path to save MP4 (optional)")
    args = p.parse_args()

    path = Path(args.input)
    df = load_dataframe(path, time_col=args.time)
    save_path = Path(args.save) if args.save else None
    replay_plot(
        df,
        lat_col=args.lat,
        lon_col=args.lon,
        alt_col=args.alt if args.alt else None,
        time_col=args.time,
        interval_ms=args.interval_ms,
        speed=args.speed,
        trail=args.trail,
        save=save_path,
    )


if __name__ == "__main__":
    _cli()
