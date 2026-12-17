"""Loads the packed timetable and finds journeys (RAPTOR: one round per vehicle boarded)."""
import json
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from .build_data import DATA, to_xy, walk_seconds

INF = 10 ** 9
CHANGE_TIME = 120        # seconds to get ready for the next vehicle after a change
ACCESS_M = 700           # how far we walk at the start and the end


class Network:
    def __init__(self):
        meta = json.loads((DATA / "network.json").read_text(encoding="utf-8"))
        self.stops, self.routes = meta["stops"], meta["routes"]
        self.services, self.metro_fares = meta["services"], meta["metro_fares"]
        self.versions = meta["versions"]
        z = np.load(DATA / "network.npz")
        for k in z.files:
            setattr(self, k, z[k])
        n = len(self.stops)
        self.xy = to_xy([s["lat"] for s in self.stops], [s["lon"] for s in self.stops])
        self.tree = cKDTree(self.xy)
        self.is_metro = np.array([s["mode"] == "metro" for s in self.stops])
        # Which patterns call at each stop, and at what position.
        self.calls = [[] for _ in range(n)]
        for p in range(len(self.p_route)):
            for i, s in enumerate(self.stops_of(p)):
                self.calls[s].append((p, i))
        self.walk_start = np.searchsorted(self.walk_from, np.arange(n + 1))

    def stops_of(self, p):
        return self.stops_arr[self.p_stop[p]:self.p_stop[p + 1]]

    def road(self, leg):
        """Points along the road or track for one ride, as [[lon, lat], ...]."""
        p, start = leg["pattern"], self.line_start[leg["pattern"]]
        at = self.line_stop[self.p_stop[p]:self.p_stop[p + 1]]
        pts = self.line_pts[start + at[leg["i"]]:start + at[leg["i"] + leg["n_stops"]] + 1]
        return [[float(b), float(a)] for a, b in pts]

    def route_of(self, p):
        return self.routes[self.p_route[p]]

    @property
    def stops_arr(self):
        return self.__dict__["_stops_arr"]

    def __setattr__(self, k, v):     # the npz key "stops" clashes with the list of stop details
        if k == "stops" and isinstance(v, np.ndarray):
            k = "_stops_arr"
        self.__dict__[k] = v

    # ---- Timetable for one day
    def service_runs(self, service, day: date):
        change = service["exceptions"].get(day.strftime("%Y%m%d"))
        if change:
            return change == 1
        return bool(service["days"][day.weekday()])

    @lru_cache(maxsize=4)
    def _running(self, day):
        ok = np.array([self.service_runs(s, day) for s in self.services])
        return ok[self.trip_service]

    @lru_cache(maxsize=20000)
    def table(self, p, day, overnight=True):
        """Arrival and departure grids (trips x stops) for the trips that run on this day.

        With overnight=True, trips that began yesterday and run past midnight are added, moved back 24 hours.
        """
        a, b = self.p_trip[p], self.p_trip[p + 1]
        shape = (b - a, self.p_stop[p + 1] - self.p_stop[p])
        cut = slice(self.p_time[p], self.p_time[p + 1])
        run = self._running(day)[a:b]
        arr, dep = self.arr[cut].reshape(shape), self.dep[cut].reshape(shape)
        if overnight and (arr[:, -1] >= 86400).any():
            late = self._running(day - timedelta(days=1))[a:b] & (arr[:, -1] >= 86400)
            return np.vstack([arr[run], arr[late] - 86400]), np.vstack([dep[run], dep[late] - 86400])
        return arr[run], dep[run]

    def changes(self, journey):
        """For each change: spare seconds between arriving at the next stop and its departure."""
        out, at = [], None
        for leg in journey["legs"]:
            if leg["type"] == "walk":
                at = None if at is None else at + leg["secs"]
                continue
            if at is not None:
                out.append({"stop": leg["from"], "spare": leg["depart"] - at, "after_bus": after_bus})
            at, after_bus = leg["arrive"], not self.is_metro[leg["from"]]
        return out

    # ---- Journey search
    def near(self, place_stops, metres=ACCESS_M):
        """Stops of a place (0 walk) plus stops within walking distance, as {stop: seconds}."""
        out = {s: 0 for s in place_stops}
        centre = np.median(self.xy[place_stops], axis=0)
        for s in self.tree.query_ball_point(centre, metres):
            out.setdefault(s, int(walk_seconds(np.linalg.norm(self.xy[s] - centre))))
        return out

    def search(self, origins, targets, depart, day, rounds=3, metro_only=False, best=None):
        """origins/targets: {stop: walking seconds}. Returns the best journey for each number of rides."""
        best = {} if best is None else best
        back, results = [], []
        current = {}
        for s, w in origins.items():
            if metro_only and not self.is_metro[s]:
                continue
            best[s] = current[s] = depart + w
        best_target = INF
        for k in range(1, rounds + 1):
            queue = {}
            for s in current:
                for p, i in self.calls[s]:
                    if metro_only and not self.is_metro[s]:
                        continue
                    if i < queue.get(p, INF):
                        queue[p] = i
            arrived, parents = {}, {}
            for p, first in queue.items():
                arr, dep = self.table(p, day)
                if not len(arr):
                    continue
                seq, trip, board = self.stops_of(p), None, None
                for i in range(first, len(seq)):
                    s = int(seq[i])
                    if trip is not None:
                        t = int(arr[trip, i])
                        if t < best.get(s, INF) and t < best_target:
                            best[s] = arrived[s] = t
                            parents[s] = ("ride", p, board, i, trip)
                    if s in current:
                        ready = current[s] + (CHANGE_TIME if k > 1 else 0)
                        if trip is None or ready < dep[trip, i]:
                            col = dep[:, i]
                            ok = np.where(col >= ready, col, INF)
                            j = int(ok.argmin())
                            if ok[j] < INF and (trip is None or ok[j] < dep[trip, i]):
                                trip, board = j, i
            walked = {}
            for s, t in arrived.items():
                for x in range(self.walk_start[s], self.walk_start[s + 1]):
                    to, t2 = int(self.walk_to[x]), t + int(self.walk_secs[x])
                    if metro_only and not self.is_metro[to]:
                        continue
                    if t2 < best.get(to, INF) and t2 < walked.get(to, (INF,))[0]:
                        walked[to] = (t2, s)
            rides = dict(arrived), dict(parents)
            for to, (t2, s) in walked.items():
                best[to] = arrived[to] = t2
                parents[to] = ("walk", s)
            back.append((parents, rides[1], dict(current)))
            end = min(((t + targets[s], s) for s, t in arrived.items() if s in targets), default=None)
            if end and end[0] < best_target:
                best_target = end[0]
                results.append(self._legs(end, k, back, origins, targets, depart, day))
            current = arrived
            if not current:
                break
        return results

    def reach(self, stops, depart, day):
        """Earliest arrival at every stop that can be reached with up to 3 rides."""
        best = {}
        self.search(self.near(stops), {}, depart, day, best=best)
        return best

    def _legs(self, end, k, back, origins, targets, depart, day):
        arrive, s = end
        legs = []
        if targets[s]:
            legs.append({"type": "walk", "from": s, "to": None, "secs": targets[s]})
        while k:
            parents, rides, _ = back[k - 1]
            step = parents[s]
            if step[0] == "walk":
                a = step[1]
                w = int(walk_seconds(np.linalg.norm(self.xy[a] - self.xy[s])))
                legs.append({"type": "walk", "from": a, "to": s, "secs": w})
                s, step = a, rides[a]
            _, p, b, i, trip = step
            arr, dep = self.table(p, day)
            seq = self.stops_of(p)
            legs.append({"type": "ride", "pattern": p, "from": int(seq[b]), "to": int(seq[i]), "i": b, "n_stops": i - b,
                         "depart": int(dep[trip, b]), "arrive": int(arr[trip, i]), "via": [int(v) for v in seq[b:i + 1]]})
            s, k = int(seq[b]), k - 1
        if origins[s]:
            legs.append({"type": "walk", "from": None, "to": s, "secs": origins[s]})
        legs.reverse()
        first = next(l for l in legs if l["type"] == "ride")
        return {"legs": legs, "start": first["depart"] - origins[s], "arrive": arrive,
                "rides": sum(l["type"] == "ride" for l in legs), "fare": self.fare(legs)}

    def fare(self, legs):
        """Total fare in rupees, or None if any part is unknown. Metro line changes share one ticket."""
        total, metro_from, metro_to = 0.0, None, None
        for leg in [l for l in legs if l["type"] == "ride"] + [None]:
            if leg and self.is_metro[leg["from"]]:
                metro_from = leg["from"] if metro_from is None else metro_from
                metro_to = leg["to"]
                continue
            if metro_from is not None:
                f = self.metro_fares.get(f"{self.stops[metro_from]['id']}>{self.stops[metro_to]['id']}")
                if f is None:
                    return None
                total, metro_from = total + f, None
            if leg:
                f = self.bus_fare(self.p_route[leg["pattern"]], leg["from"], leg["to"])
                if f is None:
                    return None
                total += f
        return total

    def bus_fare(self, route, a, b):
        n = len(self.stops)
        key = (int(route) * n + a) * n + b
        i = int(np.searchsorted(self.fare_key, key))
        return float(self.fare_val[i]) if i < len(self.fare_key) and self.fare_key[i] == key else None

    def options(self, a_stops, b_stops, depart, day):
        """Fewest changes, fastest, and metro only, without repeats."""
        o, t = self.near(a_stops), self.near(b_stops)
        found = self.search(o, t, depart, day) + self.search(o, t, depart, day, metro_only=True)
        out = []
        for j in sorted(found, key=lambda j: (j["rides"], j["arrive"])):
            # Keep a journey with more changes only if it really saves time or is the metro-only choice.
            metro = all(self.is_metro[l["from"]] for l in j["legs"] if l["type"] == "ride")
            same = [k for k in out if self._key(k) == self._key(j)]
            worse = [k for k in out if k["rides"] <= j["rides"] and k["arrive"] <= j["arrive"] + 300]
            if not same and (not worse or (metro and not any(k["metro_only"] for k in out))):
                out.append({**j, "metro_only": metro})
        soonest = min((j["arrive"] for j in out), default=0)
        return sorted((j for j in out if j["arrive"] <= soonest + 3600), key=lambda j: j["arrive"])[:3]

    @staticmethod
    def _key(j):
        return [(l["pattern"], l["from"], l["to"]) for l in j["legs"] if l["type"] == "ride"]


def clock(secs):
    h, m = divmod(int(secs) // 60, 60)
    h %= 24
    return f"{(h % 12) or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


@lru_cache(maxsize=1)
def get_network():
    return Network()
