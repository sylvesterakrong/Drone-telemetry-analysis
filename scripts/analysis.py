"""Simple CSV loader for the Drone telemetry log.

This script will try to find the CSV relative to the script directory by default
but also accepts an optional path as the first CLI argument.

Usage:
  python analysis.py                 # uses bundled CSV next to this script
  python analysis.py path/to/file.csv
"""

from pathlib import Path
import sys
import argparse
import csv
import pandas as pd

DEFAULT_NAME = "uav_navigation_dataset.csv"
DEFAULT_DATA_DIR = "data"  # sibling directory to scripts/


def find_csv(cli_path: str | None = None) -> Path:
    # If user passed a path, try it first
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p
        # try interpreting as relative to script directory
        alt = Path(__file__).resolve().parent / cli_path
        if alt.exists():
            return alt

    # 1) Look in data/ directory next to scripts/
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parent / DEFAULT_DATA_DIR
    candidate = data_dir / DEFAULT_NAME
    if candidate.exists():
        return candidate

    # 2) then try current working directory (where user ran the command)
    cwd_candidate = Path.cwd() / DEFAULT_NAME
    if cwd_candidate.exists():
        return cwd_candidate

    # Not found - helpful diagnostic
    raise FileNotFoundError(
        f"Could not find '{DEFAULT_NAME}'.\n"
        f"Checked:\n  - {script_dir}\n  - {Path.cwd()}\n"
        "Pass the CSV path explicitly: python analysis.py path/to/file.csv\n"
    )


def find_bad_lines(path: Path, delimiter: str = ",", quotechar: str = '"'):
    """Scan the CSV file and return a list of (lineno, text, field_count) for lines
    that don't match the header's field count.
    """
    bad = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh, delimiter=delimiter, quotechar=quotechar)
        expected = None
        for i, row in enumerate(reader, start=1):
            # skip completely empty rows
            if not row:
                continue
            if expected is None:
                expected = len(row)
                continue
            if len(row) != expected:
                # capture raw line text for user visibility
                # We reopen to fetch exact content because csv.reader may have unescaped newlines
                with path.open("r", encoding="utf-8", errors="replace") as fh2:
                    for j, raw in enumerate(fh2, start=1):
                        if j == i:
                            bad.append((i, raw.rstrip("\n"), len(row)))
                            break
    return expected or 0, bad


def main():
    parser = argparse.ArgumentParser(
        description="Load drone telemetry CSV with helpful options"
    )
    parser.add_argument("csv", nargs="?", help="Path to CSV file (optional)")
    parser.add_argument(
        "--report-bad",
        action="store_true",
        help="Scan and print malformed lines in the CSV",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with error if malformed lines are found",
    )
    args = parser.parse_args()

    cli_path = args.csv
    try:
        csv_path = find_csv(cli_path)
    except FileNotFoundError as e:
        # Print helpful diagnostics and list nearby files
        print(e)
        print("\nFiles in script directory:")
        for p in sorted(Path(__file__).resolve().parent.iterdir()):
            print("  -", p.name)
        print("\nFiles in current working directory:")
        for p in sorted(Path.cwd().iterdir()):
            print("  -", p.name)
        sys.exit(2)

    print(f"Reading CSV from: {csv_path}")

    # Optionally report malformed lines before attempting to parse
    if args.report_bad:
        expected, bad = find_bad_lines(csv_path)
        print(f"Detected header field count: {expected}")
        if not bad:
            print(
                "No malformed lines detected (every non-empty row has the header field count)."
            )
        else:
            print(f"Found {len(bad)} malformed line(s):")
            for lineno, raw, fields in bad:
                snippet = raw if len(raw) < 400 else raw[:400] + "..."
                print(f"  Line {lineno}: {fields} fields  --> {snippet}")
        if bad and args.strict:
            print(
                "--strict specified and malformed lines were found; exiting with error."
            )
            sys.exit(3)

    # Read CSV. Use strict behavior if requested, otherwise be permissive and skip bad lines.
    read_kwargs = {}
    if args.strict:
        read_kwargs["on_bad_lines"] = "error"
        read_engine = "c"
    else:
        # permissive default
        read_kwargs["on_bad_lines"] = "warn"
        # engine='python' handles malformed rows more gracefully
        read_engine = "python"

    try:
        df = pd.read_csv(csv_path, engine=read_engine, **read_kwargs)
    except pd.errors.ParserError as pe:
        # Fall back to a permissive parser and warn about bad lines
        print(
            "ParserError when reading CSV (fields mismatch). Retrying with a permissive parser and skipping bad lines..."
        )
        try:
            df = pd.read_csv(csv_path, engine="python", on_bad_lines="warn")
        except Exception as inner_exc:
            print("Retry with permissive parser also failed:", inner_exc)
            raise
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst rows:")
    print(df.head())

    # Try to show timestamp diffs if the column exists
    if "timestamp" in df.columns:
        try:
            # attempt to parse timestamps if not already datetime
            if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            print("\nTimestamp diff describe:")
            print(df["timestamp"].diff().describe())
        except Exception as exc:
            print("Could not compute timestamp diffs:", exc)
    else:
        print("No 'timestamp' column found in CSV; skipping diff stats.")


if __name__ == "__main__":
    main()
