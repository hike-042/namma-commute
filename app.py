"""Streamlit screen.  Run: streamlit run app.py"""
import os
from datetime import datetime, timedelta
from html import escape
from math import log2

import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="Namma Commute", page_icon="🚌", layout="wide")

if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass                                    # no key: the app runs without an LLM

from commute.agent import IST, ask, if_missed, last_way_home, meet_halfway, minutes, plan   # noqa: E402
from commute.knowledge import get_places, get_retriever   # noqa: E402
from commute.live import delay_for, usual_delay                       # noqa: E402
from commute.network import clock, get_network            # noqa: E402

LINES = {"Purple": "#8C2877", "Green": "#009933", "Yellow": "#F2C200", "Pink": "#E6479C"}
BUS = "#1F5FBF"

st.html("""<style>
@font-face {font-family: KannadaText; src: url(app/static/anek-kannada-kannada-wght-normal.woff2); font-weight: 100 800;}
@font-face {font-family: KannadaHead; src: url(app/static/baloo-tamma-2-kannada-wght-normal.woff2); font-weight: 400 800;}
.block-container {padding-top: 2.2rem; max-width: 1240px;}
.nc-title {font: 700 2.6rem/1.1 BalooAll, KannadaHead, sans-serif; margin: 0; color: #2A1B33;}
.nc-title span {color: #7A1F67; font-weight: 600; margin-left: .35em;}
.nc-sub {margin: .2rem 0 0; font-size: 1.1rem; color: #5E5168;}
.nc-sum {font: 700 2rem/1.15 BalooAll, sans-serif; margin: 0;}
.nc-sum small {font: 400 1.05rem AnekAll, sans-serif; color: #5E5168; display: block; margin-top: .15rem;}
.strip {list-style: none; margin: .9rem 0 0; padding: 0;}
.strip li {position: relative; margin: 0; padding: 0 0 0 5.9rem; min-height: 1.6rem;}
.strip .time {position: absolute; left: 0; width: 4.5rem; text-align: right; white-space: nowrap; letter-spacing: -.01em; font-weight: 600; font-variant-numeric: tabular-nums;}
.strip li::before {content: ""; position: absolute; left: 4.82rem; top: 0; bottom: 0; width: .56rem; background: var(--c);}
.strip .stop::after {content: ""; position: absolute; left: 4.72rem; top: .42rem; width: .76rem; height: .76rem; box-sizing: border-box;
  border-radius: 50%; background: #fff; border: 3px solid #2A1B33;}
.strip .start::before {top: .8rem;} .strip .end::before {bottom: auto; height: .8rem;}
.strip .stop {font-size: 1.12rem; font-weight: 600; line-height: 1.45;}
.strip .kn {display: block; font: 400 .98rem/1.35 KannadaText, sans-serif; color: #5E5168;}
.strip .ride {padding-top: .5rem; padding-bottom: .8rem; color: #5E5168;}
.strip .ride b {display: inline-block; padding: .1rem .6rem; border-radius: 4px; background: var(--c); color: var(--t); font-weight: 600; margin-right: .45rem;}
.strip .walk {padding-top: .35rem; padding-bottom: .55rem; color: #5E5168;}
.strip .walk::before {background: repeating-linear-gradient(#A79BB0 0 5px, transparent 5px 11px); width: .2rem; left: 5rem;}
.nc-note {border-left: 4px solid #F2C200; padding: .15rem 0 .15rem .8rem; margin: .6rem 0 0; line-height: 1.45;}
.nc-note.live {border-color: #009933; font-weight: 600;}
.spot {display: grid; grid-template-columns: 1fr auto; gap: 0 1rem; padding: .7rem 0; border-bottom: 1px solid #E5DDEA;}
.spot strong {font-size: 1.15rem;} .spot .kn {font-family: KannadaText, sans-serif; color: #5E5168;}
.spot .t {text-align: right; font-variant-numeric: tabular-nums;}
@media (max-width: 640px) {.nc-title {font-size: 2rem;} .strip li {padding-left: 5.9rem;} .strip .time {font-size: .95rem;}}
</style>""")


@st.cache_resource(show_spinner="Loading the timetable")
def warm_up():
    get_retriever()
    places = get_places()
    order = sorted(range(len(places.names)), key=lambda i: (not places.metro[i], -places.busy[i]))
    names = list(dict.fromkeys(get_network().stops[places.members[i][0]]["name"] for i in order))
    return get_network(), names


net, NAMES = warm_up()
now = datetime.now(IST).replace(tzinfo=None)


def colour(leg):
    route = net.route_of(leg["pattern"])
    return LINES.get(route["number"], BUS) if route["mode"] == "metro" else BUS


def rgb(c):
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


# ------------------------------------------------------------------ drawing a journey
def strip_html(journey):
    """The journey as a line diagram, like the one above a metro train door."""
    def stop(i, secs, c, kind=""):
        s = net.stops[i]
        kn = f'<span class="kn" lang="kn">{escape(s["kn"])}</span>' if s.get("kn") else ""
        return (f'<li class="stop {kind}" style="--c:{c}"><span class="time">{clock(secs)}</span>{escape(s["name"])}{kn}</li>')
    out = []
    for leg in journey["legs"]:
        if leg["type"] == "walk":
            to = f" to {escape(net.stops[leg['to']]['name'])}" if leg["to"] is not None else " to your destination"
            out.append(f'<li class="walk">Walk {minutes(leg["secs"])} min{to}</li>')
            continue
        c, route = colour(leg), net.route_of(leg["pattern"])
        name = f"{route['number']} Line" if route["mode"] == "metro" else f"Bus {route['number']}"
        towards = net.stops[int(net.stops_of(leg["pattern"])[-1])]["name"]
        n = leg["n_stops"]
        out += [stop(leg["from"], leg["depart"], c, "start"),
                f'<li class="ride" style="--c:{c};--t:{"#2A1B33" if c == LINES["Yellow"] else "#fff"}"><b>{escape(name)}</b>'
                f'towards {escape(towards)}<br>{n} stop{"s" if n > 1 else ""}, {minutes(leg["arrive"] - leg["depart"])} min</li>',
                stop(leg["to"], leg["arrive"], c, "end")]
    return f'<ol class="strip">{"".join(out)}</ol>'


@st.cache_data
def metro_lines():
    """Every metro line, drawn faintly so the map makes sense even without street tiles."""
    out = []
    for r, route in enumerate(net.routes):
        if route["mode"] == "metro":
            p = max((p for p in range(len(net.p_route)) if net.p_route[p] == r), key=lambda p: len(net.stops_of(p)))
            whole = {"pattern": p, "i": 0, "n_stops": len(net.stops_of(p)) - 1}
            out.append({"path": net.road(whole), "colour": rgb(LINES[route["number"]]) + [70], "name": f"{route['number']} Line"})
    return out


def draw_map(journey=None, pins=()):
    paths, dots = [], []
    for leg in journey["legs"] if journey else []:
        if leg["type"] == "ride":
            c, number = rgb(colour(leg)), net.route_of(leg["pattern"])["number"]
            paths.append({"path": net.road(leg), "colour": c, "name": number})
            dots += [{"pos": [net.stops[s]["lon"], net.stops[s]["lat"]], "name": net.stops[s]["name"]} for s in (leg["from"], leg["to"])]
    dots += [{"pos": [s["lon"], s["lat"]], "name": s["name"]} for s in pins]
    ends = [dots[0], dots[-1]] if journey else dots
    xs, ys = zip(*[p for x in paths for p in x["path"]] + [d["pos"] for d in dots])
    span = max(max(xs) - min(xs), (max(ys) - min(ys)) * 1.15, 0.008)
    zoom = min(14.5, 9.35 + log2(0.36 / span))
    st.pydeck_chart(pdk.Deck(
        map_provider="carto", map_style="light", tooltip={"text": "{name}"},
        initial_view_state=pdk.ViewState(longitude=(min(xs) + max(xs)) / 2, latitude=(min(ys) + max(ys)) / 2, zoom=zoom),
        layers=[
            pdk.Layer("PathLayer", metro_lines(), get_path="path", get_color="colour", width_min_pixels=4, pickable=True),
            pdk.Layer("PathLayer", paths, get_path="path", get_color="colour", width_min_pixels=7, cap_rounded=True,
                      joint_rounded=True, pickable=True),
            pdk.Layer("ScatterplotLayer", dots, get_position="pos", get_fill_color=[255, 255, 255], get_line_color=[42, 27, 51],
                      stroked=True, radius_min_pixels=6, radius_max_pixels=7, line_width_min_pixels=3, pickable=True),
            pdk.Layer("TextLayer", ends, get_position="pos", get_text="name", get_size=15, get_color=[42, 27, 51], font_family=pdk.types.String("Arial"),
                      get_pixel_offset=[0, -20], font_weight=700, background=True, get_background_color=[255, 255, 255, 225],
                      background_padding=[6, 3]),
        ]), height=560)


def show_journey(journey, origin, destination, day):
    fare = f"₹{journey['fare']:.0f}" if journey["fare"] is not None else "Fare not known"
    changes = journey["rides"] - 1
    st.html(f'<p class="nc-sum">{clock(journey["start"])} to {clock(journey["arrive"])}<small>'
            f'{minutes(journey["arrive"] - journey["start"])} min, {fare}, '
            f'{"no change" if not changes else f"{changes} change" + "s" * (changes > 1)}</small></p>' + strip_html(journey))
    rides = [l for l in journey["legs"] if l["type"] == "ride"]
    hour = rides[0]["depart"] / 3600
    if any(not net.is_metro[l["from"]] for l in rides) and day.weekday() < 6 and (8 <= hour < 11 or 17 <= hour < 21):
        st.html('<p class="nc-note">Rush hour. The bus may take much longer than the timetable says.</p>')
    if day == now.date():
        for leg in rides:
            late = delay_for(net, leg, day)
            if late is not None:
                name, wait = net.route_of(leg["pattern"])["number"], minutes(abs(late))
                text = "on time" if abs(late) < 90 else f"{wait} min {'late' if late > 0 else 'early'}"
                st.html(f'<p class="nc-note live">Live: bus {escape(name)} is running {text}, about {clock(leg["depart"] + late)} at '
                        f'{escape(net.stops[leg["from"]]["name"])}.</p>')
    for leg in rides:
        if usual := usual_delay(net, leg, day):
            mean, share, seen = usual
            st.html(f'<p class="nc-note">Bus {escape(net.route_of(leg["pattern"])["number"])} is 5 min or more late on {share:.0%} of '
                    f'trips around this hour, from {seen} buses seen live.</p>')
    for change in net.changes(journey):
        if change["after_bus"] and change["spare"] < 300:
            st.html(f'<p class="nc-note">Tight change at {escape(net.stops[change["stop"]]["name"])}: only '
                    f'{minutes(change["spare"])} min spare. A late bus will miss it.</p>')
    if backup := if_missed(journey, origin, destination, day):
        late = minutes(backup["arrive"] - journey["arrive"]) if backup["arrive"] - journey["arrive"] > 60 else 0
        first = next(l for l in backup["legs"] if l["type"] == "ride")
        route = net.route_of(first["pattern"])
        name = f"{route['number']} Line" if route["mode"] == "metro" else f"bus {route['number']}"
        st.html(f'<p class="nc-note">If you miss it, take {escape(name)} at {clock(first["depart"])} from '
                f'{escape(net.stops[first["from"]]["name"])}. You arrive {f"{late} min later" if late else "at about the same time"}.</p>')
    a, b = net.stops[rides[0]["from"]], net.stops[rides[-1]["to"]]
    st.link_button("Check live traffic in Google Maps", "https://www.google.com/maps/dir/?api=1"
                   f"&origin={a['lat']},{a['lon']}&destination={b['lat']},{b['lon']}&travelmode=transit")


def show_trip(result, key):
    if not result.get("journeys"):
        st.warning(result["answer"])
        return
    js, left, right = result["journeys"], *st.columns([5, 6], gap="large")
    with left:
        n = 0
        if len(js) > 1:
            def label(i):
                f = f", ₹{js[i]['fare']:.0f}" if js[i]["fare"] is not None else ""
                return f"{minutes(js[i]['arrive'] - js[i]['start'])} min{f}"
            n = st.segmented_control("Ways to go", range(len(js)), format_func=label, default=0, key=f"{key}_way", required=True) or 0
        show_journey(js[n], result["origin"], result["destination"], result["when"].date())
    with right:
        draw_map(js[n])


def place_box(label, default, key):
    return st.selectbox(label, NAMES, index=NAMES.index(default), key=key, accept_new_options=True,
                        help="Pick a stop, or type an area like Koramangala")


def find(*names):
    """Looks up typed places. Shows help and returns None if one is unknown."""
    out = []
    for name in names:
        options = get_places().find(name, top=3) if name else []
        if not options or not options[0]["sure"]:
            near = ", ".join(o["name"] for o in options)
            st.warning(f"No stop called \"{name or ''}\". {f'Closest names: {near}.' if near else 'Pick a place from the list.'}")
            return None
        out.append(options[0])
    return out


# ------------------------------------------------------------------ page
st.html('<h1 class="nc-title">Namma Commute<span lang="kn">ನಮ್ಮ ಪ್ರಯಾಣ</span></h1>'
        '<p class="nc-sub">Bus and metro together, for getting around Bengaluru.</p>')
tonight = (now - timedelta(hours=3)).date()     # at 1 am, "tonight" is still yesterday
age = (now - datetime.strptime(net.versions["bmtc"], "%Y%m%d")).days
if age > 90:
    st.warning(f"This timetable is {age} days old. Routes and times may have changed.")
trip, last, meet, question = st.tabs(["Plan a trip", "Last way home", "Meet halfway", "Ask a question"])

with trip:
    with st.form("trip", border=False):
        a, b, c, d, e = st.columns([4, 4, 2, 2, 1.6], vertical_alignment="bottom")
        with a:
            start = place_box("From", "Indiranagar", "t_from")
        with b:
            end = place_box("To", "Central Silk Board", "t_to")
        day = c.date_input("Day", now.date(), min_value=now.date(), max_value=now.date() + timedelta(days=60), key="t_day")
        at = d.time_input("Leave after", now.time().replace(second=0, microsecond=0), step=300, key="t_time")
        if e.form_submit_button("Find trips", type="primary", width="stretch"):
            st.session_state.pop("trip_way", None)
            st.session_state.trip_result = plan(start or "", end or "", datetime.combine(day, at))
    if "trip_result" in st.session_state:
        show_trip(st.session_state.trip_result, "trip")

with last:
    st.write("The latest you can leave tonight and still get back without a very long trip.")
    with st.form("last", border=False):
        a, b, c = st.columns([4, 4, 2], vertical_alignment="bottom")
        with a:
            start = place_box("From", "Mahatma Gandhi Road", "l_from")
        with b:
            home = place_box("Home", "Whitefield (Kadugodi)", "l_home")
        if c.form_submit_button("Find last trip", type="primary", width="stretch") and (found := find(start, home)):
            with st.spinner("Checking late buses and trains"):
                st.session_state.last_result = (*found, tonight, last_way_home(*found, tonight))
    if "last_result" in st.session_state:
        o, h, day, journey = st.session_state.last_result
        if journey:
            left, right = st.columns([5, 6], gap="large")
            with left:
                st.html(f'<p class="nc-sum">Leave by {clock(journey["start"])}<small>This is the latest good trip in the timetable. '
                        f'Aim for 15 minutes earlier.</small></p>{strip_html(journey)}')
            with right:
                draw_map(journey)
        else:
            st.warning("No evening trip found between these places.")

with meet:
    st.write("Metro stations that are fair for both people, by bus and metro.")
    with st.form("meet", border=False):
        a, b, c, d = st.columns([4, 4, 2, 2], vertical_alignment="bottom")
        with a:
            one = place_box("You", "Whitefield (Kadugodi)", "m_one")
        with b:
            two = place_box("Friend", "Jaya Prakash Nagar", "m_two")
        at = c.time_input("Both leave at", datetime(2000, 1, 1, 18, 0).time(), step=900, key="m_time")
        if d.form_submit_button("Find places", type="primary", width="stretch") and (found := find(one, two)):
            with st.spinner("Comparing every metro station"):
                st.session_state.meet_result = (*found, meet_halfway(*found, datetime.combine(now.date(), at)))
    if "meet_result" in st.session_state:
        x, y, spots = st.session_state.meet_result
        left, right = st.columns([5, 6], gap="large")
        with left:
            st.html("".join(
                f'<div class="spot"><div><strong>{escape(s["station"]["name"])}</strong><br><span class="kn" lang="kn">{escape(s["station"]["kn"])}</span></div>'
                f'<div class="t">You {minutes(s["first"])} min<br>Friend {minutes(s["second"])} min</div></div>' for s in spots)
                or "<p>No station works for both at this time.</p>")
        with right:
            if spots:
                draw_map(pins=[s["station"] for s in spots])

with question:
    with st.form("ask", border=False):
        a, b = st.columns([8, 2], vertical_alignment="bottom")
        text = a.text_input("Your question", placeholder="Last metro from Majestic, or where does bus 500-D go?")
        if b.form_submit_button("Ask", type="primary", width="stretch") and text.strip():
            st.session_state.pop("ask_way", None)
            st.session_state.ask_result = ask(text)
    if result := st.session_state.get("ask_result"):
        if result.get("journeys"):
            show_trip(result, "ask")
        elif result.get("cards"):
            card = result["cards"][0].metadata
            st.subheader(card["title"])
            st.write(result["answer"] if "LLM" in " ".join(result["trace"][-2:]) and "failed" not in result["trace"][-2] else card["summary"])
            st.dataframe(pd.DataFrame(card["rows"]), hide_index=True, width="stretch")
        else:
            st.write(result["answer"])
        with st.expander("How this was worked out"):
            for i, s in enumerate(result["trace"], 1):
                st.text(f"{i}. {s}")

v = net.versions
st.caption(f"Scheduled times. Live bus delays, when shown, come from reclaim.city. Unofficial timetables by Vonter (ODbL): BMTC {v['bmtc'][6:]}/{v['bmtc'][4:6]}/{v['bmtc'][:4]}, "
           f"Namma Metro {v['bmrcl'][6:]}/{v['bmrcl'][4:6]}/{v['bmrcl'][:4]}. Not connected to BMTC or BMRCL.")
