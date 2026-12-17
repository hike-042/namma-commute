"""Live bus delays from an open GTFS-Realtime feed.

Feed: https://api.reclaim.city/docs/ (unofficial, built by reclaim.city from BMTC's public tracking).
It updates about every 3 minutes and covers buses only, not the metro.
"""
import csv
import gzip
import json
import time
import urllib.request
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

FEED = "https://maps.reclaim.city/bengaluru/rt/trip_updates.pb"
IST = ZoneInfo("Asia/Kolkata")
KEEP = 60                # seconds before asking the feed again
STALE = 600              # ignore a feed older than this
_cache = {"at": 0.0, "stops": None}


def download(timeout=8):
    request = urllib.request.Request(FEED, headers={"User-Agent": "namma-commute (github.com/hike-042/namma-commute)"})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return r.read()


def read_feed(data):
    """Returns (feed time, rows). One row for each upcoming stop of each tracked bus that has a known delay."""
    from google.transit import gtfs_realtime_pb2
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(data)
    rows = []
    for e in feed.entity:
        trip = e.trip_update.trip
        for s in e.trip_update.stop_time_update:
            if s.HasField("arrival") and s.arrival.HasField("delay"):
                rows.append({"trip": trip.trip_id, "route": trip.route_id, "stop": s.stop_id, "seq": s.stop_sequence,
                             "due": s.arrival.time - s.arrival.delay, "delay": s.arrival.delay})
    return feed.header.timestamp, rows


def by_stop():
    """Live rows grouped by stop, or an empty dict when the feed is down or old."""
    now = time.time()
    if now - _cache["at"] > KEEP:
        _cache.update(at=now, stops={})
        try:
            made, rows = read_feed(download())
            if now - made < STALE:
                stops = defaultdict(list)
                for r in rows:
                    stops[r["stop"]].append(r)
                _cache["stops"] = dict(stops)
        except Exception:                       # no internet or feed down: show the timetable only
            pass
    return _cache["stops"] or {}


def delay_for(net, leg, day):
    """Seconds late (negative = early) for one bus ride, or None if that bus is not tracked yet.

    Trip ids change between timetable versions, so a bus is matched by route, stop and scheduled time.
    """
    if net.is_metro[leg["from"]]:
        return None
    due = datetime(day.year, day.month, day.day, tzinfo=IST).timestamp() + leg["depart"]
    route = net.route_of(leg["pattern"])["gtfs_id"]
    near = [r for r in by_stop().get(net.stops[leg["from"]]["id"], []) if r["route"] == route and abs(r["due"] - due) <= 60]
    return min(near, key=lambda r: abs(r["due"] - due))["delay"] if near else None


LEARNED = "https://raw.githubusercontent.com/hike-042/namma-commute/live-data/delays.json"
MIN_BUSES = 20           # say nothing about a route until this many buses were seen
_learned = {"at": 0.0, "routes": {}}


def usual_delay(net, leg, day):
    """What the bot learned for this route, hour and day type: (average seconds late, share late, buses seen) or None."""
    if net.is_metro[leg["from"]]:
        return None
    if time.time() - _learned["at"] > 1800:
        _learned["at"] = time.time()
        try:
            with urllib.request.urlopen(LEARNED, timeout=6) as r:
                _learned["routes"] = json.load(r)["routes"]
        except Exception:                       # keep whatever we had
            pass
    key = f"{'w' if day.weekday() < 5 else 'e'}{leg['depart'] // 3600 % 24:02d}"
    n, total, late = _learned["routes"].get(net.route_of(leg["pattern"])["gtfs_id"], {}).get(key, (0, 0, 0))
    return (total / n, late / n, n) if n >= MIN_BUSES else None


def record(folder="recordings", every=180):
    """Saves every tracked bus and its next stop, every 3 minutes. This is training data for delay prediction."""
    from pathlib import Path
    Path(folder).mkdir(exist_ok=True)
    print("Recording. Press Ctrl+C to stop.")
    while True:
        try:
            made, rows = read_feed(download(30))
            first = {}
            for r in rows:
                first.setdefault(r["trip"], r)
            path = Path(folder) / f"{datetime.now(IST):%Y-%m-%d}.csv.gz"
            new = not path.exists()
            with gzip.open(path, "at", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, ["seen", "trip", "route", "stop", "seq", "due", "delay"])
                if new:
                    w.writeheader()
                w.writerows({"seen": made, **r} for r in first.values())
            print(f"{datetime.now(IST):%H:%M} saved {len(first)} buses")
        except Exception as e:
            print("Skipped one:", e)
        time.sleep(every)


if __name__ == "__main__":
    try:
        record()
    except KeyboardInterrupt:
        pass
