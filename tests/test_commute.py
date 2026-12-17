"""Checks planned journeys against the original timetable files, plus the agent's safety steps."""
import csv
import io
import json
import random
import time
import zipfile
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from commute import agent, learn, live
from commute.agent import ask, numbers, parse_rules
from commute.build_data import DATA
from commute.knowledge import get_places, get_retriever
from commute.network import get_network

NOW = datetime(2026, 12, 17, 17, 30)        # a Thursday
DAY = date(2026, 12, 18)


@pytest.fixture(scope="module")
def net():
    return get_network()


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def hms(secs):
    return f"{secs // 3600:02d}:{secs // 60 % 60:02d}:{secs % 60:02d}"


@pytest.mark.skipif(not (DATA / "bmtc.zip").exists(), reason="run python -m commute.build_data first")
def test_every_ride_exists_in_the_original_files(net):
    """60 random trips: each bus and metro ride must be in stop_times.txt with the same times."""
    rnd, rides = random.Random(7), []
    busy = [i for i in range(len(net.stops)) if len(net.calls[i]) > 15]
    for _ in range(60):
        a, b = rnd.sample(busy, 2)
        for j in net.options([a], [b], rnd.randint(6, 20) * 3600, DAY):
            clock = j["start"]
            for leg in j["legs"]:
                if leg["type"] == "ride":
                    assert leg["depart"] >= clock and leg["arrive"] >= leg["depart"]
                    clock = leg["arrive"]
                    rides.append(leg)
                else:
                    clock += leg["secs"] - 1
            assert j["arrive"] >= clock - 2
    assert len(rides) > 60
    for mode, name in (("bus", "bmtc"), ("metro", "bmrcl")):
        want = {}
        for l in rides:
            if net.stops[l["from"]]["mode"] == mode:
                want.setdefault((net.stops[l["from"]]["id"], hms(l["depart"])), []).append(l)
        assert want
        z = zipfile.ZipFile(DATA / f"{name}.zip")
        parent = {r["stop_id"]: r["parent_station"] or r["stop_id"]
                  for r in csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), "utf-8-sig"))} if mode == "metro" else {}
        starts, ends = {}, {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), "utf-8-sig")):
            s = parent.get(r["stop_id"], r["stop_id"])
            if (s, r["departure_time"]) in want:
                starts.setdefault((s, r["departure_time"]), set()).add(r["trip_id"])
            ends.setdefault((s, r["arrival_time"]), []).append(r["trip_id"])
        for key, legs in want.items():
            for l in legs:
                end = ends.get((net.stops[l["to"]]["id"], hms(l["arrive"])), [])
                assert starts.get(key, set()) & set(end), f"not in timetable: {key}"


def test_metro_line_change_is_one_ticket(net):
    r = ask("Indiranagar to Jayanagar at 10 am", NOW)
    metro = next(j for j in r["journeys"] if j["metro_only"])
    assert metro["rides"] == 2
    assert metro["fare"] == net.metro_fares["IDN>JYN"] if "IDN>JYN" in net.metro_fares else metro["fare"] <= 90


def test_sunday_and_holiday_timetables(net):
    metro = {s["id"]: s for s in net.services if s["mode"] == "metro"}
    assert net.service_runs(metro["weekday"], date(2026, 12, 16))
    assert not net.service_runs(metro["weekday"], date(2026, 12, 20))
    assert net.service_runs(metro["sunday"], date(2026, 12, 20))


@pytest.mark.parametrize("text,origin,destination,time,day", [
    ("Indiranagar to Silk Board at 9 am", "Indiranagar", "Silk Board", "09:00", None),
    ("how do I get from Hebbal to Majestic tomorrow at 6:30pm?", "Hebbal", "Majestic", "18:30", "tomorrow"),
    ("I want to go to Whitefield from BTM on Sunday", "BTM", "Whitefield", None, "sunday"),
])
def test_rules_read_trips(text, origin, destination, time, day):
    q = parse_rules(text)
    assert (q.intent, q.origin, q.destination, q.time, q.day) == ("trip", origin, destination, time, day)


def test_says_not_found_instead_of_guessing():
    assert "could not find" in ask("Chennai to Majestic", NOW)["answer"]
    r = ask("bus 999-ZZ timings", NOW)
    assert "could not find" in r["answer"] and r["tries"] == 2      # it tried a second search first


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def with_structured_output(self, _):
        return SimpleNamespace(invoke=lambda m: agent.Question(intent="facts"))

    def invoke(self, _):
        return SimpleNamespace(content=self.reply)


def test_invented_number_is_rejected(monkeypatch):
    monkeypatch.setattr(agent, "get_llm", lambda: FakeLLM("The last train is at 1:47 AM."))
    r = ask("last metro from Indiranagar", NOW)
    assert "1:47" not in r["answer"] and "rejected" in r["trace"][-1]


def test_correct_llm_answer_is_kept(monkeypatch):
    monkeypatch.setattr(agent, "get_llm", lambda: FakeLLM("Indiranagar is on the Purple Line."))
    assert ask("last metro from Indiranagar", NOW)["answer"] == "Indiranagar is on the Purple Line."


def test_llm_failure_falls_back(monkeypatch):
    class Broken:
        def with_structured_output(self, _):
            raise RuntimeError("no network")
        def invoke(self, _):
            raise RuntimeError("no network")
    monkeypatch.setattr(agent, "get_llm", Broken)
    assert ask("Indiranagar to Silk Board at 9 am", NOW)["journeys"]
    assert "Purple" in ask("last metro from Indiranagar", NOW)["answer"]


def test_numbers_ignores_formatting():
    assert numbers("at 11:04\u202fp.m.") == numbers("at 11:04 PM")


def test_past_time_means_tomorrow():
    assert ask("Indiranagar to Jayanagar at 9 am", NOW)["when"] == datetime(2026, 12, 18, 9, 0)
    assert ask("Indiranagar to Jayanagar at 9 pm", NOW)["when"] == datetime(2026, 12, 17, 21, 0)


def stop(name):
    return get_places().find(name, 1)[0]


def test_bus_number_spellings():
    for q in ("500-D", "500D bus", "bus 500 d"):
        assert get_retriever().invoke(q)[0].metadata["title"] == "Bus 500-D"


def test_backup_leaves_later():
    a, b = stop("indiranagar"), stop("electronic city")
    first = get_network().options(a["stops"], b["stops"], 9 * 3600, DAY)[0]
    backup = agent.if_missed(first, a, b, DAY)
    ride = lambda j: next(l for l in j["legs"] if l["type"] == "ride")["depart"]
    assert ride(backup) > ride(first)


def test_last_way_home_is_late_and_last(net):
    a, b = stop("majestic"), stop("whitefield")
    j = agent.last_way_home(a, b, DAY)
    assert j["start"] > 22 * 3600
    later = [x for x in net.options(a["stops"], b["stops"], j["start"] + 1800, DAY) if x["metro_only"]]
    assert not later


def test_meet_halfway_is_fair():
    spots = agent.meet_halfway(stop("whitefield"), stop("jp nagar"), NOW)
    assert len(spots) == 5 and abs(spots[0]["first"] - spots[0]["second"]) < 900


def test_road_line_joins_both_stops(net):
    j = net.options(stop("indiranagar")["stops"], stop("silk board")["stops"], 9 * 3600, DAY)[0]
    leg = next(l for l in j["legs"] if l["type"] == "ride")
    line = net.road(leg)
    for point, s in ((line[0], leg["from"]), (line[-1], leg["to"])):
        assert abs(point[0] - net.stops[s]["lon"]) < 0.003 and abs(point[1] - net.stops[s]["lat"]) < 0.003


def test_trips_after_midnight(net):
    """At 12:05 am, a train that left before midnight must still be offered."""
    js = net.options(stop("majestic")["stops"], stop("indiranagar")["stops"], 300, DAY)
    assert js and js[0]["start"] < 3600
    for j in js:
        assert all(l["arrive"] >= l["depart"] >= 300 for l in j["legs"] if l["type"] == "ride")


def test_changes_are_possible(net):
    for j in net.options(stop("electronic city")["stops"], stop("hebbal")["stops"], 18 * 3600, DAY):
        assert len(net.changes(j)) == j["rides"] - 1
        assert all(c["spare"] >= 119 for c in net.changes(j))


def test_kannada_place_names():
    assert stop("\u0c87\u0c82\u0ca6\u0cbf\u0cb0\u0cbe\u0ca8\u0c97\u0cb0")["name"].startswith("Indiranagar")


def make_feed(net, leg, delay, age=0):
    from google.transit import gtfs_realtime_pb2
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    feed.header.timestamp = int(time.time()) - age
    e = feed.entity.add(id="1")
    e.trip_update.trip.trip_id = "another-version"
    e.trip_update.trip.route_id = net.route_of(leg["pattern"])["gtfs_id"]
    s = e.trip_update.stop_time_update.add(stop_id=net.stops[leg["from"]]["id"])
    due = int(datetime(DAY.year, DAY.month, DAY.day, tzinfo=agent.IST).timestamp()) + leg["depart"]
    s.arrival.time, s.arrival.delay = due + delay, delay
    return feed.SerializeToString()


def test_live_delay(net, monkeypatch):
    j = net.options(stop("indiranagar")["stops"], stop("silk board")["stops"], 9 * 3600, DAY)[0]
    leg = next(l for l in j["legs"] if l["type"] == "ride")

    def check(feed):
        monkeypatch.setattr(live, "_cache", {"at": 0.0, "stops": None})
        monkeypatch.setattr(live, "download", feed)
        return live.delay_for(net, leg, DAY)

    def down():
        raise OSError("no internet")
    assert check(lambda: make_feed(net, leg, 420)) == 420
    assert check(lambda: make_feed(net, leg, 420, age=3600)) is None      # old feed
    assert check(down) is None


def test_bot_learns_and_app_reads_it(net, monkeypatch, tmp_path):
    j = net.options(stop("indiranagar")["stops"], stop("silk board")["stops"], 9 * 3600, DAY)[0]
    leg = next(l for l in j["legs"] if l["type"] == "ride")
    monkeypatch.setattr(learn, "download", lambda timeout=8: make_feed(net, leg, 420))
    assert DAY >= datetime.now(agent.IST).date() or pytest.skip("test day has passed")
    file = tmp_path / "delays.json"
    assert learn.run(file) == 1
    time.sleep(1.1)
    learn.run(file)                             # a newer feed with the same bus: still counted once
    route = net.route_of(leg["pattern"])["gtfs_id"]
    key = f"w{leg['depart'] // 3600:02d}"
    assert json.loads(file.read_text())["routes"] == {route: {key: [1, 420, 1]}}
    monkeypatch.setattr(live, "_learned", {"at": time.time(), "routes": {route: {key: [40, 12000, 10]}}})
    assert live.usual_delay(net, leg, DAY) == (300, 0.25, 40)
    monkeypatch.setattr(live, "_learned", {"at": time.time(), "routes": {route: {key: [3, 900, 3]}}})
    assert live.usual_delay(net, leg, DAY) is None      # too few buses to say anything
