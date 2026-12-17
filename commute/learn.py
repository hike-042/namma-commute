"""A light bot that learns how late each bus route usually runs.

Each run reads the live feed a few times and adds what it saw to one small file. No raw data is kept.
GitHub runs it on a schedule, see .github/workflows/learn-delays.yml.

Run once yourself:  python -m commute.learn delays.json
"""
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from .live import IST, STALE, download, read_feed

MAX_DELAY = 1800         # the feed can match a bus to the wrong trip, so ignore gaps over 30 minutes
VERSION = 2              # raise this when the counting changes, so old numbers are not mixed in
LATE = 300               # "late" means 5 minutes or more


def slot(when):
    """Weekday or weekend, plus the hour: 'w18' or 'e09'."""
    return f"{'w' if when.weekday() < 5 else 'e'}{when.hour:02d}"


def add(stats, rows, made):
    """Counts each trip once per hour and day, at its next stop, however often the feed is read.

    Each entry is [buses seen, total delay in seconds, buses late].
    """
    day = f"{datetime.fromtimestamp(made, IST):%Y-%m-%d}"
    if stats["today"]["day"] != day:
        stats["today"] = {"day": day, "counted": []}
    counted, seen, new = set(stats["today"]["counted"]), set(), 0
    for r in rows:
        if r["trip"] in seen or r["due"] + r["delay"] < made - 60:      # only the first stop still ahead
            continue
        seen.add(r["trip"])
        key = slot(datetime.fromtimestamp(r["due"], IST))
        mark = hashlib.md5(f"{r['trip']}{key}".encode()).hexdigest()[:8]
        if mark in counted:
            continue
        counted.add(mark)
        if abs(r["delay"]) > MAX_DELAY:
            stats["ignored"] += 1
            continue
        entry = stats["routes"].setdefault(r["route"], {}).setdefault(key, [0, 0, 0])
        entry[0] += 1
        entry[1] += r["delay"]
        entry[2] += r["delay"] >= LATE
        new += 1
    stats["today"]["counted"] = sorted(counted)
    return new


def run(path, times=1, every=180):
    path = Path(path)
    stats = json.loads(path.read_text()) if path.exists() else {}
    if stats.get("version") != VERSION:
        stats = {"version": VERSION, "since": f"{datetime.now(IST):%Y-%m-%d}", "reads": 0, "ignored": 0, "routes": {},
                 "today": {"day": "", "counted": []}}
    worked = 0
    for i in range(times):
        if i:
            time.sleep(every)
        try:
            made, rows = read_feed(download(30))
            if time.time() - made > STALE or made == stats.get("feed_time"):
                print("Feed has nothing new")
                continue
            print("New buses counted:", add(stats, rows, made))
            stats.update(feed_time=made, updated=f"{datetime.now(IST):%Y-%m-%d %H:%M}", reads=stats["reads"] + 1)
            worked += 1
        except Exception as e:
            print("Skipped one:", e)
    if worked:
        path.write_text(json.dumps(stats, separators=(",", ":")))
    return worked


if __name__ == "__main__":
    ok = run(sys.argv[1], *(int(a) for a in sys.argv[2:]))
    sys.exit(0 if ok else 1)
