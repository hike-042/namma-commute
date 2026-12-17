"""Download open BMTC + Namma Metro timetables (GTFS) and pack them into small, fast files.

Run:  python -m commute.build_data
Data: https://github.com/Vonter/bmtc-gtfs and https://github.com/Vonter/bmrcl-gtfs (ODbL)
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA = Path(__file__).resolve().parent.parent / "data"
URLS = {
    "bmtc": "https://raw.githubusercontent.com/Vonter/bmtc-gtfs/main/gtfs/bmtc.zip",
    "bmrcl": "https://raw.githubusercontent.com/Vonter/bmrcl-gtfs/main/gtfs/bmrcl.zip",
}
WALK_LIMIT_M = 400      # longest walk when changing from one stop to another
WALK_SPEED = 1.2        # metres per second
WALK_DETOUR = 1.3       # streets are not straight lines
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def seconds(col):
    """'09:12:04' -> 33124. Times after midnight can be 24:xx or 25:xx."""
    p = col.str.split(":", expand=True).astype(int)
    return (p[0] * 3600 + p[1] * 60 + p[2]).to_numpy(np.int32)


def to_xy(lat, lon):
    """Latitude/longitude to metres. Accurate enough at city scale."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return np.column_stack([(lon - 77.59) * 111320 * np.cos(np.radians(12.97)), (lat - 12.97) * 110574])


def walk_seconds(metres):
    return np.asarray(metres) * WALK_DETOUR / WALK_SPEED


def simplify(pts, tol=12.0):
    """Ramer-Douglas-Peucker: indexes of the points needed to keep a line within tol metres."""
    keep, stack = {0, len(pts) - 1}, [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = pts[b] - pts[a]
        v = pts[a + 1:b] - pts[a]
        size = np.hypot(*d)
        dist = np.abs(d[0] * v[:, 1] - d[1] * v[:, 0]) / size if size else np.hypot(v[:, 0], v[:, 1])
        i = int(dist.argmax())
        if dist[i] > tol:
            m = a + 1 + i
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def line_through(shape, stop_dist):
    """Simplified road line for one pattern, plus the position of each stop on it."""
    latlon, dist = shape
    at = np.clip(np.searchsorted(dist, stop_dist), 0, len(dist) - 1)
    at = np.maximum.accumulate(at)
    xy, idx = to_xy(latlon[:, 0], latlon[:, 1]), [int(at[0])]
    for a, b in zip(at[:-1], at[1:]):
        if b > a:
            idx += [int(a) + i for i in simplify(xy[a:b + 1])[1:]]
    return latlon[idx], np.searchsorted(idx, at)


def load_shapes(feed):
    t = feed("shapes")
    t = t.assign(seq=t.shape_pt_sequence.astype(int), d=pd.to_numeric(t.shape_dist_traveled).fillna(0),
                 lat=t.shape_pt_lat.astype(float), lon=t.shape_pt_lon.astype(float)).sort_values(["shape_id", "seq"])
    return {k: (g[["lat", "lon"]].to_numpy(), g.d.to_numpy()) for k, g in t.groupby("shape_id")}


def download():
    DATA.mkdir(exist_ok=True)
    for name, url in URLS.items():
        path = DATA / f"{name}.zip"
        if not path.exists():
            print("Downloading", url)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)


def load(name):
    z = zipfile.ZipFile(DATA / f"{name}.zip")
    return lambda t: pd.read_csv(io.BytesIO(z.read(t + ".txt")), dtype=str, keep_default_na=False)


def build():
    download()
    bus, metro = load("bmtc"), load("bmrcl")

    # ---- Stops. Metro platforms are folded into their station.
    bs = bus("stops")[["stop_id", "stop_name", "stop_lat", "stop_lon"]].assign(mode="bus")
    ms = metro("stops")
    parent = {r.stop_id: (r.parent_station or r.stop_id) for r in ms.itertuples()}
    ms = ms[ms.location_type == "1"][["stop_id", "stop_name", "stop_lat", "stop_lon"]].assign(mode="metro")
    stops = pd.concat([bs, ms], ignore_index=True)
    kannada = {}
    for mode, feed in (("bus", bus), ("metro", metro)):
        for r in feed("translations").itertuples():
            if r.table_name == "stops" and r.language == "kn" and r.record_id:
                kannada[(mode, r.record_id)] = r.translation
    index = {(m, s): i for i, (m, s) in enumerate(zip(stops["mode"], stops.stop_id))}

    # ---- Routes, trips and patterns. A pattern is one exact sequence of stops.
    routes, services, patterns, lines = [], [], {}, {}
    for mode, feed in (("bus", bus), ("metro", metro)):
        rid = {}
        for r in feed("routes").itertuples():
            rid[r.route_id] = len(routes)
            routes.append({"gtfs_id": r.route_id, "mode": mode, "number": r.route_short_name,
                           "name": r.route_long_name, "kind": r.route_desc})
        exceptions = {}
        if mode == "metro":
            for r in feed("calendar_dates").itertuples():
                exceptions.setdefault(r.service_id, {})[r.date] = int(r.exception_type)
        sid = {}
        for r in feed("calendar").to_dict("records"):
            sid[r["service_id"]] = len(services)
            services.append({"id": r["service_id"], "mode": mode, "days": [int(r[d]) for d in DAYS],
                             "exceptions": exceptions.get(r["service_id"], {})})
        st = feed("stop_times")
        st["seq"] = st.stop_sequence.astype(int)
        st = st.sort_values(["trip_id", "seq"], kind="stable")
        st["arr"], st["dep"] = seconds(st.arrival_time), seconds(st.departure_time)
        st["stop"] = [index[(mode, parent[s] if mode == "metro" else s)] for s in st.stop_id]
        st["dist"] = pd.to_numeric(st.shape_dist_traveled, errors="coerce")
        trips, shapes = feed("trips").set_index("trip_id"), load_shapes(feed)
        for trip_id, g in st.groupby("trip_id", sort=False):
            t = trips.loc[trip_id]
            key = (rid[t.route_id], tuple(g.stop))
            if key not in lines and t.shape_id in shapes and g.dist.notna().all():
                lines[key] = line_through(shapes[t.shape_id], g.dist.to_numpy())
            patterns.setdefault(key, []).append((sid[t.service_id], g.arr.to_numpy(), g.dep.to_numpy()))
        print(mode, "done:", len(st), "stop times")

    # Flat arrays: pattern p owns stops[p_stop[p]:p_stop[p+1]] and trips[p_trip[p]:p_trip[p+1]].
    p_route, p_stop, p_trip, p_time, all_stops, trip_service, arrs, deps = [], [0], [0], [0], [], [], [], []
    l_pts, l_start, l_stop = [], [0], []
    for (route, seq), ts in patterns.items():
        if (route, seq) in lines:
            pts, at = lines[(route, seq)]
        else:                                   # no shape: straight lines between stops
            pts, at = stops.loc[list(seq), ["stop_lat", "stop_lon"]].to_numpy(float), np.arange(len(seq))
        l_pts.append(pts.astype(np.float32))
        l_start.append(l_start[-1] + len(pts))
        l_stop.extend(at)
        ts.sort(key=lambda x: int(x[2][0]))
        p_route.append(route)
        all_stops.extend(seq)
        p_stop.append(len(all_stops))
        for service, a, d in ts:
            trip_service.append(service)
            arrs.append(a)
            deps.append(d)
        p_trip.append(len(trip_service))
        p_time.append(p_time[-1] + len(ts) * len(seq))

    # ---- Walks between nearby stops.
    xy = to_xy(stops.stop_lat, stops.stop_lon)
    pairs = cKDTree(xy).query_pairs(WALK_LIMIT_M, output_type="ndarray")
    dist = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    walk = np.vstack([pairs, pairs[:, ::-1]])
    walk_s = np.concatenate([dist, dist])
    order = np.argsort(walk[:, 0], kind="stable")

    # ---- Fares, stored as sorted integer keys so a lookup is one binary search.
    n = len(stops)
    price = {r.fare_id: float(r.price) for r in bus("fare_attributes").itertuples()}
    f = bus("fare_rules")
    r_index = {r["gtfs_id"]: i for i, r in enumerate(routes)}
    b_index = {s: i for (m, s), i in index.items() if m == "bus"}
    key = (f.route_id.map(r_index).to_numpy(np.int64) * n + f.origin_id.map(b_index).to_numpy(np.int64)) * n \
        + f.destination_id.map(b_index).to_numpy(np.int64)
    val = f.fare_id.map(price).to_numpy(np.float32)
    o = np.argsort(key, kind="stable")
    mprice = {r.fare_id: float(r.price) for r in metro("fare_attributes").itertuples() if r.fare_id.startswith("token")}
    metro_fares = {f"{r.origin_id}>{r.destination_id}": mprice[r.fare_id]
                   for r in metro("fare_rules").itertuples() if r.fare_id in mprice}

    np.savez_compressed(
        DATA / "network.npz", p_route=np.array(p_route, np.int32), p_stop=np.array(p_stop, np.int32),
        p_trip=np.array(p_trip, np.int32), p_time=np.array(p_time, np.int64), stops=np.array(all_stops, np.int32),
        trip_service=np.array(trip_service, np.int16), arr=np.concatenate(arrs), dep=np.concatenate(deps),
        walk_from=walk[order, 0].astype(np.int32), walk_to=walk[order, 1].astype(np.int32),
        line_pts=np.concatenate(l_pts), line_start=np.array(l_start, np.int32),
        line_stop=np.array(l_stop, np.int32), walk_secs=walk_seconds(walk_s[order]).astype(np.int32), fare_key=key[o], fare_val=val[o])
    meta = {
        "stops": [{"id": r.stop_id, "name": r.stop_name.strip(),
                   "kn": kannada.get((r.mode, r.stop_id), ""), "lat": float(r.stop_lat), "lon": float(r.stop_lon),
                   "mode": r.mode} for r in stops.itertuples()],
        "routes": routes, "services": services, "metro_fares": metro_fares,
        "versions": {"bmtc": bus("feed_info").feed_version[0], "bmrcl": metro("feed_info").feed_version[0]},
    }
    (DATA / "network.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"Ready: {n} stops, {len(routes)} routes, {len(p_route)} patterns, {len(trip_service)} trips")


if __name__ == "__main__":
    build()
