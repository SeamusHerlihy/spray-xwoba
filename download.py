"""Cache weekly Baseball Savant regular-season exports."""

import argparse
import csv
import io
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

FIELDS = (
    "game_pk", "at_bat_number", "game_date", "game_type", "batter", "events",
    "type", "stand", "launch_speed", "launch_angle", "hc_x", "hc_y",
    "estimated_woba_using_speedangle",
)


def download(start, end, directory):
    directory.mkdir(parents=True, exist_ok=True)
    while start <= end:
        last = min(start + timedelta(days=6), end)
        path = directory / f"{start}_{last}.csv"
        if not path.exists():
            query = urlencode({
                "all": "true", "type": "details", "hfGT": "R|",
                "game_date_gt": start, "game_date_lt": last,
            })
            url = f"https://baseballsavant.mlb.com/statcast_search/csv?{query}"
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=120) as response:
                        raw = response.read().decode("utf-8-sig")
                    rows = csv.DictReader(io.StringIO(raw))
                    if not set(FIELDS).issubset(rows.fieldnames or ()):
                        raise ValueError("Response is missing required Statcast columns")
                    terminal = [
                        {field: row[field] for field in FIELDS}
                        for row in rows if row["events"] and row["game_type"] == "R"
                    ]
                    break
                except (OSError, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, FIELDS)
                writer.writeheader()
                writer.writerows(terminal)
            temporary.replace(path)
            print(f"{path}: {len(terminal):,} event rows", flush=True)
        start = last + timedelta(days=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("start must be on or before end")
    download(args.start, args.end, args.data)
