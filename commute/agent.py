"""The LangGraph agent.

understand -> plan trip  : find places -> search timetable -> answer -> check
           -> facts      : retrieve cards -> grade -> (rewrite once) -> answer -> check
           -> anything else : say what it can do

With GROQ_API_KEY set, an LLM reads the question and writes the answer.
Without a key, simple rules do both, so the app still works.
Routes, times and fares always come from the timetable, never from the LLM.
"""
import os
import re
from datetime import date, datetime, timedelta
from typing import Literal, Optional, TypedDict
from zoneinfo import ZoneInfo

import numpy as np
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .knowledge import get_places, get_retriever
from .ml import get_classifier
from .network import clock, get_network

GOOD_MATCH = 0.5         # cards scoring lower than this are treated as "not found"
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
IST = ZoneInfo("Asia/Kolkata")
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
HELP = ("I can plan BMTC bus and Namma Metro trips, or answer questions about routes and timings. "
        "Try: \"Indiranagar to Silk Board at 9 am\" or \"last metro from Majestic\".")


class Question(BaseModel):
    """What the person is asking."""
    intent: Literal["trip", "facts", "other"] = Field(description=(
        "trip: wants to travel between two places. facts: asks about a bus route, metro line, station, or first/last "
        "timings. other: not about Bengaluru bus or metro."))
    origin: Optional[str] = Field(None, description="Starting place, exactly as typed")
    destination: Optional[str] = Field(None, description="Ending place, exactly as typed")
    time: Optional[str] = Field(None, description="Departure time as 24-hour HH:MM, only if given")
    day: Optional[str] = Field(None, description="today, tomorrow or a weekday name, only if given")


class State(TypedDict, total=False):
    question: str
    now: datetime
    parsed: dict
    origin: dict
    destination: dict
    journeys: list
    when: datetime
    query: str
    cards: list
    tries: int
    facts: str           # the only text the answer may take numbers from
    answer: str
    trace: list          # which steps ran, shown in the app


def get_llm():
    if not os.getenv("GROQ_API_KEY"):
        return None
    from langchain_groq import ChatGroq
    return ChatGroq(model=MODEL, temperature=0, timeout=30, max_retries=2)


# ------------------------------------------------------------------ understanding
def parse_time(text):
    t = text.lower()
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b", t) or re.search(r"\b(\d{1,2}):(\d{2})()\b", t)
    if not m:
        return "12:00" if re.search(r"\bnoon\b", t) else None
    h, mins = int(m[1]), int(m[2] or 0)
    if m[3]:
        h = h % 12 + (12 if m[3] == "pm" else 0)
    return f"{h:02d}:{mins:02d}" if h < 24 and mins < 60 else None


FILLER = set("""a an the to from in on at by for of and is are i we me my you can could would should please tell show give
    need want have like how what which do does did go going get getting reach reaching travel travelling take taking come coming
    way best fastest quickest cheapest route bus buses metro train trip commute journey plan between first thing next now
    morning afternoon evening night early late today tomorrow around about after before am currently""".split())
FACT_WORDS = r"\b(first|last|timings?|stations?|lines?|stops?|frequency|often|pass(es)?|route|schedule|close|open|bus \S*\d)\b"


def spot_place(phrase):
    """Trim filler words from the ends until the phrase is a known place. Returns (text, known)."""
    words = phrase.strip(" ,.-").split()
    while words:
        text = " ".join(words)
        found = get_places().find(text, top=1)
        if found and found[0]["sure"] and not all(w.lower() in FILLER for w in words):
            return text, True
        if words[0].lower() in FILLER:
            words = words[1:]
        elif words[-1].lower() in FILLER:
            words = words[:-1]
        else:
            trimmed = re.sub(r"\s+(railway station|station|stop|metro|area|side)$", "", text, flags=re.I)
            if trimmed == text:
                return text, False
            words = trimmed.split()
    return "", False


def parse_rules(text):
    """Used when there is no LLM: patterns find the two places, a classifier finds the intent."""
    t = re.sub(r"[?!]", " ", text).strip()
    day = next((d for d in ["tomorrow", "today", *WEEKDAYS] if re.search(rf"\b{d}s?\b", t.lower())), None)
    when = parse_time(t)
    core = re.sub(r"\b(at|by|around|after)?\s*\d{1,2}([:.]\d{2})?\s*(am|pm)\b|\b(at|by|around|after)\s*\d{1,2}:\d{2}\b|"
                  r"\b(on\s+)?(today|tomorrow|(mon|tues|wednes|thurs|fri|satur|sun)days?)\b|\b(at )?noon\b|\b(right )?now\b",
                  " ", t, flags=re.I)
    core = re.sub(r"\s*(->|=>|\u2192)\s*", " to ", core)
    core = re.sub(r"\s+", " ", core).strip(" .,")
    has_facts = bool(re.search(FACT_WORDS, t.lower()))
    tries = [(m[1], m[2]) for m in [re.search(r"\bfrom (.+?) to (.+)$", core, re.I)] if m]
    tries += [(m[2], m[1]) for m in [re.search(r"\b(?:to|reach) (.+?) from (.+)$", core, re.I)] if m]
    tries += [(m[1], m[2]) for m in [re.search(r"\b(?:between|in|at) (.+?) and (?:.*\b(?:at|in|to) )?(.+)$", core, re.I)] if m]
    tries += [(core[:m.start()], core[m.end():]) for m in re.finditer(r"\bto\b", core, re.I)]
    spans = [(spot_place(a), spot_place(b.split(",")[0])) for a, b in tries]
    for (a, ok_a), (b, ok_b) in spans:
        if ok_a and ok_b:
            return Question(intent="trip", origin=a, destination=b, time=when, day=day)
    for (a, ok_a), (b, ok_b) in spans:          # one unknown place: still a trip if it reads like one
        if a and b and (ok_a or ok_b) and not has_facts and max(len(a.split()), len(b.split())) <= 4:
            return Question(intent="trip", origin=a, destination=b, time=when, day=day)
    classify = get_classifier()
    guess = classify(t)[0] if classify else "other"
    return Question(intent="facts" if has_facts or guess == "facts" else "other", time=when, day=day)


def understand(state):
    q, llm = state["question"], get_llm()
    base = {"query": q, "tries": 0, "now": state.get("now") or datetime.now(IST)}
    if state.get("parsed"):                      # the planner form already knows both places
        return {**base, "trace": ["understand: filled in by the planner form"]}
    parsed, how = None, "patterns and classifier"
    if llm:
        try:
            parsed = llm.with_structured_output(Question).invoke(
                [("system", "Read a question sent to a Bengaluru bus and metro assistant. Never guess missing details."),
                 ("human", q)])
            how = "LLM"
        except Exception as e:                       # rate limit, network or bad output: rules still work
            how += f", LLM failed: {type(e).__name__}"
    parsed = parsed or parse_rules(q)
    if parsed.intent == "trip" and not (parsed.origin and parsed.destination):
        parsed.intent = "facts"
    return {**base, "parsed": parsed.model_dump(), "trace": [f"understand ({how}): {parsed.intent}"]}


def step(state, text):
    return state.get("trace", []) + [text]


# ------------------------------------------------------------------ trips
def find_places(state):
    found, p = {}, state["parsed"]
    for role in ("origin", "destination"):
        options = get_places().find(p[role])
        if not options or not options[0]["sure"]:
            near = ", ".join(o["name"] for o in options[:3])
            hint = f" Did you mean one of these: {near}?" if near else ""
            return {"answer": f"I could not find a stop called \"{p[role]}\".{hint} "
                              "Try a nearby bus stop or metro station name.",
                    "trace": step(state, f"find places: no match for {p[role]}")}
        found[role] = options[0]
    if set(found["origin"]["stops"]) & set(found["destination"]["stops"]):
        return {"answer": "The start and the end are the same place.", "trace": step(state, "find places: same place")}
    return {**found, "trace": step(state, f"find places: {found['origin']['name']} to {found['destination']['name']}")}


def departure(parsed, now):
    day = now.date()
    if parsed["day"] == "tomorrow":
        day += timedelta(days=1)
    elif parsed["day"] in WEEKDAYS:
        day += timedelta(days=(WEEKDAYS.index(parsed["day"]) - day.weekday()) % 7)
    try:
        h, m = map(int, (parsed["time"] or "").split(":"))
        t = now.replace(hour=h, minute=m)
    except ValueError:
        t = now
    if not parsed["day"] and t < now - timedelta(minutes=15):
        day += timedelta(days=1)                # "at 9 am" asked in the evening means tomorrow
    return datetime(day.year, day.month, day.day, t.hour, t.minute)


def plan_trip(state):
    net, when = get_network(), departure(state["parsed"], state["now"])
    journeys = net.options(state["origin"]["stops"], state["destination"]["stops"],
                           when.hour * 3600 + when.minute * 60, when.date())
    if not journeys:
        return {"journeys": [], "when": when, "trace": step(state, "search timetable: nothing found"),
                "answer": f"I found no bus or metro trip from {state['origin']['name']} to {state['destination']['name']} "
                          f"after {clock(when.hour * 3600 + when.minute * 60)} on {when:%A}. Try an earlier time."}
    return {"journeys": journeys, "when": when, "facts": describe(net, state, journeys, when),
            "trace": step(state, f"search timetable: {len(journeys)} option(s)")}


def minutes(secs):
    return max(1, round(secs / 60))


def describe(net, state, journeys, when):
    name = lambda i: net.stops[i]["name"]
    out = [f"{state['origin']['name']} to {state['destination']['name']}, {when:%A %d %b}, leaving after "
           f"{clock(when.hour * 3600 + when.minute * 60)}."]
    for n, j in enumerate(journeys, 1):
        fare = f"₹{j['fare']:.0f}" if j["fare"] is not None else "fare not known"
        out.append(f"\n**Option {n}: {clock(j['start'])} to {clock(j['arrive'])}, {minutes(j['arrive'] - j['start'])} min, {fare}**")
        for l in j["legs"]:
            if l["type"] == "walk":
                a = "the start" if l["from"] is None else name(l["from"])
                b = "your destination" if l["to"] is None else name(l["to"])
                if minutes(l["secs"]) > 1 or a != b:
                    out.append(f"- Walk {minutes(l['secs'])} min from {a} to {'another stop there' if a == b else b}")
            else:
                r = net.route_of(l["pattern"])
                what = f"{r['number']} Line metro" if r["mode"] == "metro" else f"Bus {r['number']}"
                out.append(f"- {what}: {name(l['from'])} {clock(l['depart'])} to {name(l['to'])} {clock(l['arrive'])} "
                           f"({l['n_stops']} stop{'s' if l['n_stops'] > 1 else ''})")
    return "\n".join(out)


# ------------------------------------------------------------------ facts (RAG)
def retrieve(state):
    cards = get_retriever().invoke(state["query"])
    top = cards[0].metadata if cards else {"title": "nothing", "score": 0}
    return {"cards": cards, "tries": state["tries"] + 1,
            "trace": step(state, f"retrieve \"{state['query']}\": {top['title']} ({top['score']})")}


def grade(state):
    good = [c for c in state["cards"] if c.metadata["score"] >= GOOD_MATCH]
    return {"cards": good, "facts": "\n\n".join(c.page_content for c in good),
            "trace": step(state, f"grade: {len(good)} useful card(s)")}


def rewrite(state):
    """One more try with a cleaner search: fix the spelling of the place name."""
    q, llm, new = state["question"], get_llm(), None
    if llm:
        try:
            new = llm.invoke([("system", "Rewrite this as a short search for a Bengaluru bus number, metro line or metro "
                                         "station. Fix spelling. Reply with the search words only."), ("human", q)]).content.strip()
        except Exception:
            pass
    if not new:
        words = re.sub(r"\b(what|when|where|which|is|are|the|does|do|go|first|last|bus|metro|train|from|at|on|of|to|in|"
                       r"timings?|station|stops?|how|often|line|route|for|sundays?|weekdays?)\b|[^\w\s-]", " ", q.lower())
        place = get_places().find(words, top=1) if words.strip() else []
        new = f"{place[0]['name']} metro station" if place and place[0]["sure"] else q
    return {"query": new, "trace": step(state, f"rewrite: {new}")}


def not_found(state):
    return {"answer": "I could not find that in the BMTC or Namma Metro timetable, so I will not guess. " + HELP,
            "cards": [], "trace": step(state, "not found")}


# ------------------------------------------------------------------ answers
def write_answer(state):
    llm = get_llm()
    if state["parsed"]["intent"] == "trip" or not llm:      # trip plans are already exact and readable
        return {"answer": state["facts"] if state["parsed"]["intent"] == "trip" else state["cards"][0].page_content,
                "trace": step(state, "answer: straight from the timetable")}
    try:
        text = llm.invoke([
            ("system", "Answer using only the facts given. Copy times, bus numbers and prices exactly. If the facts do not "
                       "answer the question, say so. At most 4 short sentences."),
            ("human", f"Facts:\n{state['facts']}\n\nQuestion: {state['question']}")]).content
        return {"answer": text, "trace": step(state, "answer: written by LLM")}
    except Exception as e:
        return {"answer": state["cards"][0].page_content, "trace": step(state, f"answer: LLM failed ({type(e).__name__}), used card")}


def numbers(text):
    """Every time, price, bus number and count in the text."""
    text = re.sub(r"[\u202f\u00a0]", " ", text).lower().replace("a.m.", "am").replace("p.m.", "pm")
    text = re.sub(r"[\u2010-\u2013]", "-", text)
    return set(re.findall(r"[a-z]*-?\d+(?:[:.-]\w+)*(?:\s*[ap]m)?", re.sub(r"(\d)\s+([ap]m)", r"\1\2", text)))


def check(state):
    """Throw away an LLM answer that contains any number missing from the facts."""
    extra = numbers(state["answer"]) - numbers(state["facts"] + " " + state["question"])
    if extra:
        return {"answer": state["cards"][0].page_content if state.get("cards") else state["facts"],
                "trace": step(state, f"check: rejected, not in timetable: {', '.join(sorted(extra))}")}
    return {"trace": step(state, "check: every number is in the timetable")}


def other(state):
    return {"answer": HELP, "trace": step(state, "outside bus and metro")}


# ------------------------------------------------------------------ the graph
def build_graph():
    g = StateGraph(State)
    for f in (understand, find_places, plan_trip, retrieve, grade, rewrite, not_found, write_answer, check, other):
        g.add_node(f.__name__, f)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", lambda s: s["parsed"]["intent"],
                            {"trip": "find_places", "facts": "retrieve", "other": "other"})
    g.add_conditional_edges("find_places", lambda s: END if s.get("answer") else "plan_trip", ["plan_trip", END])
    g.add_conditional_edges("plan_trip", lambda s: "write_answer" if s["journeys"] else END, ["write_answer", END])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", lambda s: "write_answer" if s["cards"] else "rewrite" if s["tries"] < 2 else "not_found",
                            ["write_answer", "rewrite", "not_found"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("write_answer", "check")
    for last in ("check", "not_found", "other"):
        g.add_edge(last, END)
    return g.compile()


GRAPH = build_graph()


def ask(question, now=None):
    return GRAPH.invoke({"question": question, **({"now": now} if now else {})})


def if_missed(journey, origin, destination, day):
    """The next best journey when the first bus or train of this one has just left, or None."""
    first = next(l for l in journey["legs"] if l["type"] == "ride")
    again = get_network().options(origin["stops"], destination["stops"], first["depart"] + 60, day)
    return again[0] if again else None


def last_way_home(origin, destination, day):
    """Latest journey of the evening that is not much slower than the same trip at 8 pm."""
    net, a, b = get_network(), origin["stops"], destination["stops"]
    normal = net.options(a, b, 20 * 3600, day)
    if not normal:
        return None
    limit = min(j["arrive"] - j["start"] for j in normal) * 1.5 + 900
    def best(at):
        good = [j for j in net.options(a, b, at, day) if j["arrive"] - at <= limit]
        return max(good, key=lambda j: j["start"]) if good else None
    late, low = None, 20 * 3600
    for at in range(26 * 3600, 20 * 3600 - 1, -1800):     # first find the right half hour, going backwards
        if late := best(at):
            low = at
            break
    for at in range(low + 300, low + 1800, 300):                 # then the right five minutes
        late = best(at) or late
    return late or normal[0]


def meet_halfway(first, second, when, top=5):
    """Metro stations that both people can reach, sorted by the longer of the two journeys."""
    net, start = get_network(), when.hour * 3600 + when.minute * 60
    a, b = (net.reach(p["stops"], start, when.date()) for p in (first, second))
    out = [{"station": net.stops[s], "first": a[s] - start, "second": b[s] - start}
           for s in np.flatnonzero(net.is_metro) if s in a and s in b]
    return sorted(out, key=lambda x: (max(x["first"], x["second"]), x["first"] + x["second"]))[:top]


def plan(origin, destination, when):
    """Used by the planner form: no language understanding needed."""
    parsed = {"intent": "trip", "origin": origin, "destination": destination, "time": f"{when:%H:%M}", "day": "today"}
    return GRAPH.invoke({"question": f"{origin} to {destination}", "parsed": parsed, "now": when})


if __name__ == "__main__":
    import sys
    result = ask(" ".join(sys.argv[1:]) or "Indiranagar to Silk Board at 9 am")
    print(result["answer"], "\n\nSteps:", *result["trace"], sep="\n  ")
