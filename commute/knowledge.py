"""The R in RAG: turns the timetable into short text cards and searches them.

Search uses TF-IDF vectors (letters + words). It needs no model download, and it handles
spelling differences well ("indiranagar" / "Indiranagara"), which matters most here.
"""
import re
from difflib import SequenceMatcher
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .ml import get_embedder, rank_fusion
from .network import clock, get_network

AREA_M = 1200        # how wide an area like "Koramangala" may be, from its busiest stop

ALIASES = {
    "majestic": "nadaprabhu kempegowda station, majestic", "kbs": "kempegowda bus station(majestic/kbs)",
    "mg road": "mahatma gandhi road", "silk board": "central silk board", "jp nagar": "jaya prakash nagar",
    "kr market": "krishna rajendra market", "city market": "krishna rajendra market",
    "rv road": "rashtreeya vidyalaya road", "airport": "kempegowda international airport",
    "kia": "kempegowda international airport", "whitefield": "whitefield (kadugodi)", "kr puram": "krishnarajapura",
    "vidhana soudha": "dr. b. r. ambedkar station, vidhana soudha", "cubbon park": "cubbon park",
    "railway station": "krantivira sangolli rayanna railway station", "btm": "btm layout",
    "iimb": "bilekahalli-i.i.m.b", "iim bangalore": "bilekahalli-i.i.m.b", "sg palya": "s.g. palya (suddagunte palya)",
    "yeshwanthpur": "yeshwantpur", "itpl": "pattandur agrahara", "rr nagar": "rajarajeshwari nagar",
}


def clean(text):
    text = re.sub(r"\s*-\s*platform\s*\w+$", "", text.lower().strip())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s./()-]", " ", text)).strip()


def simple(text):
    """Loose form for comparing names: 'Indiranagara' and 'indiranagar' become equal."""
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return " ".join(w[:-1] if len(w) > 5 and w[-1] in "au" else w for w in words)


def compact(number):
    return re.sub(r"[^a-z0-9]", "", number.lower())


def words_match(query, name):
    """True if every word typed appears in the name, allowing small typos in longer words."""
    names = name.split()
    if len(query) > 5 and SequenceMatcher(None, query.replace(" ", ""), name.replace(" ", "")).ratio() >= 0.93:
        return True                             # "rajaji nagar" and "rajajinagar"
    return all(any(w == n or (min(len(w), len(n)) > 4 and SequenceMatcher(None, w, n).ratio() >= 0.85) for n in names)
               for w in query.split())


@lru_cache(maxsize=1)
def _station_words():
    names = {simple(s["name"]) for s in get_network().stops if s["mode"] == "metro"} | {simple(a) for a in ALIASES}
    return re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b")


def mask_names(text):
    """'last metro from Hoodi' becomes 'last metro from place'."""
    t = re.sub(r"\b([a-z]{1,4}[- ])?\d+(-[a-z0-9]+)*\b(?!\s*(am|pm))", "busnumber", text.lower())
    return _station_words().sub("place", simple(t))


# ------------------------------------------------------------------ places
class Places:
    """Matches what people type to real stops."""

    def __init__(self, net):
        groups = defaultdict(list)
        for i, s in enumerate(net.stops):
            if net.calls[i] and not s["name"].startswith("CS-"):
                groups[clean(s["name"])].append(i)
        self.net, self.names, self.members = net, list(groups), list(groups.values())
        self.simple = [simple(n) for n in self.names]
        self.busy = np.array([np.log1p(sum(len(net.calls[i]) for i in m)) for m in self.members])
        self.busy = self.busy / self.busy.max()
        self.metro = np.array([any(net.is_metro[i] for i in m) for m in self.members])
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(self.simple)

    def find(self, text, top=4):
        """Best matches as [{name, stops, score, sure}], best first. "sure" means safe to use without asking."""
        if re.search(r"[\u0c80-\u0cff]", text):      # typed in Kannada
            return self._find_kannada(text.strip(), top)
        q = clean(re.sub(r"\b(metro station|metro|bus stop|bus stand|bangalore|bengaluru)\b", " ", text.lower())) or clean(text)
        q = ALIASES.get(q, q)
        qs = simple(q)
        if not qs:
            return []
        sim = (self.matrix @ self.vec.transform([qs]).T).toarray().ravel()
        words = set(qs.split())
        whole = np.array([words <= set(n.split()) for n in self.simple])
        exact = np.array([n == qs for n in self.simple])
        score = sim * 0.6 + whole * 0.25 + exact * 0.5 + (sim > 0.3) * (self.busy * 0.1 + self.metro * 0.1) + whole * self.busy * 0.3
        best = [i for i in np.argsort(-score)[:40]]
        best.sort(key=lambda i: not words_match(qs, self.simple[i]))      # stable: keeps score order
        sure = [i for i in best if words_match(qs, self.simple[i])]
        out = [{"name": self.net.stops[self.members[i][0]]["name"], "stops": self.members[i],
                "score": round(float(score[i]), 2), "sure": i in sure} for i in best[:top]]
        if sure and SequenceMatcher(None, qs, self.simple[sure[0]]).ratio() < 0.85 and q not in ALIASES.values():
            # An area, not one stop ("Koramangala"): use every matching stop around the busiest one.
            hub = self.net.xy[self.members[max(sure, key=lambda i: self.busy[i])][0]]
            stops = [x for i in sure for x in self.members[i] if np.linalg.norm(self.net.xy[x] - hub) < AREA_M]
            out[0].update(name=f"{text.strip().title()} area", stops=stops)
        return out


    def _find_kannada(self, text, top):
        names = [self.net.stops[m[0]].get("kn", "") for m in self.members]
        score = np.array([SequenceMatcher(None, text, n).ratio() + 0.5 * (text in n) + 0.1 * b for n, b in zip(names, self.busy)])
        return [{"name": self.net.stops[self.members[i][0]]["name"], "stops": self.members[i], "score": round(float(score[i]), 2),
                 "sure": text in names[i] or SequenceMatcher(None, text, names[i]).ratio() >= 0.85} for i in np.argsort(-score)[:top]]


# ------------------------------------------------------------------ cards
def _sample_days(net):
    """The next normal Wednesday and Sunday."""
    def normal(d):
        return not any(d.strftime("%Y%m%d") in s["exceptions"] for s in net.services)
    d = date.today()
    wed = next(x for x in (d + timedelta(i) for i in range(1, 90)) if x.weekday() == 2 and normal(x))
    sun = next(x for x in (d + timedelta(i) for i in range(1, 90)) if x.weekday() == 6 and normal(x))
    return (("weekdays", wed), ("Sundays", sun))


def build_cards(net):
    docs, days = [], _sample_days(net)
    by_route = defaultdict(list)
    for p in range(len(net.p_route)):
        by_route[int(net.p_route[p])].append(p)

    for r, ps in by_route.items():
        route = net.routes[r]
        if route["mode"] != "bus":
            continue
        lines = [f"Bus {route['number']}: {route['name']}.", f"Type: {route['kind'].replace('Mobile ticketing; ', '')}."]
        rows, ends = [], defaultdict(list)
        for p in ps:
            t = net.table(p, days[0][1], False)[1]
            seq = net.stops_of(p)
            if len(t):
                ends[(net.stops[seq[0]]["name"], net.stops[seq[-1]]["name"])].append((t[:, 0], seq))
        for (a, b), runs in ends.items():
            first = np.concatenate([x[0] for x in runs])
            seq = max((x[1] for x in runs), key=len)
            some = [net.stops[s]["name"] for s in seq[:: max(1, len(seq) // 12)]]
            rows.append({"From": a, "To": b, "Trips on a weekday": len(first), "First": clock(first.min()), "Last": clock(first.max())})
            lines.append(f"From {a} to {b} on weekdays: {len(first)} trips, first {clock(first.min())}, "
                         f"last {clock(first.max())}. Passes {', '.join(some)}.")
        if ends:
            docs.append(Document(" ".join(lines), metadata={"type": "bus", "key": route["number"].lower(),
                                                            "title": f"Bus {route['number']}", "rows": rows,
                                                            "summary": f"{route['name']}. {lines[1]}"}))

    for s, stop in enumerate(net.stops):
        if stop["mode"] != "metro":
            continue
        line_names = sorted({net.route_of(p)["number"] for p, _ in net.calls[s]})
        lines = [f"{stop['name']} metro station is on the {' and '.join(line_names)} Line."]
        rows = []
        for label, day in days:
            towards = defaultdict(list)
            for p, i in net.calls[s]:
                t, seq = net.table(p, day, False)[1], net.stops_of(p)
                if len(t) and i < len(seq) - 1:
                    towards[(net.route_of(p)["number"], net.stops[seq[-1]]["name"])].extend(t[:, i])
            for (line, end), t in sorted(towards.items()):
                if len(t) >= 0.25 * max(len(x) for x in towards.values()):      # skip the odd short trips
                    rows.append({"Day": label.capitalize(), "Line": line, "Towards": end, "First train": clock(min(t)), "Last train": clock(max(t))})
                    lines.append(f"{label.capitalize()}, {line} Line towards {end}: first train {clock(min(t))}, "
                                 f"last train {clock(max(t))}.")
        near = sorted((float(np.linalg.norm(net.xy[s] - net.xy[x])), net.stops[x]["name"])
                      for x in net.tree.query_ball_point(net.xy[s], 350) if not net.is_metro[x])
        names = list(dict.fromkeys(n for _, n in near))[:4]
        if names:
            lines.append(f"Bus stops close by: {', '.join(names)}.")
        docs.append(Document(" ".join(lines), metadata={"type": "metro", "key": stop["name"].lower(), "rows": rows,
                                                        "summary": f"On the {' and '.join(line_names)} Line. Bus stops close by: {', '.join(names) or 'none listed'}.",
                                                        "title": f"{stop['name']} metro station"}))

    for r, ps in by_route.items():
        route = net.routes[r]
        if route["mode"] == "metro":
            longest = max(ps, key=lambda p: len(net.stops_of(p)))
            names = [net.stops[s]["name"] for s in net.stops_of(longest)]
            ends_text = f"{len(names)} stations from {names[0]} to {names[-1]}."
            docs.append(Document(f"Namma Metro {route['number']} Line runs between {names[0]} and {names[-1]} with "
                                 f"{len(names)} stations: {', '.join(names)}.",
                                 metadata={"type": "line", "key": f"{route['number'].lower()} line",
                                           "title": f"{route['number']} Line", "summary": ends_text,
                                           "rows": [{"Station": n} for n in names]}))
    return docs


class CommuteRetriever(BaseRetriever):
    """LangChain retriever: exact bus numbers and station names first, then TF-IDF.

    Adding embeddings with rank fusion (mode "hybrid") made results worse: names and numbers need
    matching letters, not similar meaning. The score (0 to 1) says how far to trust a card.
    """
    docs: list
    k: int = 4
    mode: str = "exact+tfidf"    # the best of four, see eval/compare_search.py
    words: object = None
    chars: object = None
    matrix: object = None
    vectors: object = None
    names: object = None

    @classmethod
    def build(cls, docs, mode="exact+tfidf"):
        text = [f"{d.metadata['title']} {d.metadata['title']} {d.page_content}" for d in docs]
        words = TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", sublinear_tf=True, stop_words="english")
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=60000)
        titles = [d.metadata["title"] for d in docs]
        matrix = normalize(hstack([words.fit_transform(text), chars.fit_transform(titles)]).tocsr())
        return cls(docs=docs, words=words, chars=chars, matrix=matrix, mode=mode)

    def add_vectors(self):
        """Only the comparison script needs embeddings for search."""
        self.vectors = get_embedder()([f"{d.metadata['title']}. {d.page_content[:200]}" for d in self.docs])

    def _exact(self, query):
        """Extra score for cards whose bus number, station or line is named in the question.

        Looks up every run of 1 to 6 words, so 500-D, 500D and "500 d" all find the same bus.
        """
        if self.names is None:
            self.names = defaultdict(list)
            for i, d in enumerate(self.docs):
                kind, key = d.metadata["type"], d.metadata["key"]
                self.names[(kind == "bus", compact(key) if kind == "bus" else simple(key))].append(i)
        out = np.zeros(len(self.docs))
        words, loose = re.findall(r"[a-z0-9]+", query.lower()), simple(query).split()
        for size in range(1, 7):
            for at in range(len(words) - size + 1):
                run = "".join(words[at:at + size])
                if re.search(r"\d", run) and (not run.isdigit() or (at and words[at - 1] in ("bus", "route", "number"))):
                    out[self.names.get((True, run), [])] = 1 + size / 10       # 201-G beats 201
            for at in range(len(loose) - size + 1):
                out[self.names.get((False, " ".join(loose[at:at + size])), [])] = 0.6
        return out

    def scores(self, query):
        q = ALIASES.get(clean(query), query)
        for short, full in ALIASES.items():
            q = re.sub(rf"\b{re.escape(short)}\b(?!-)", f"{short} {full}", q, flags=re.I)
        tfidf = (self.matrix @ normalize(hstack([self.words.transform([q]), self.chars.transform([q])]).tocsr()).T).toarray().ravel()
        if self.mode == "tfidf":
            return tfidf, tfidf
        semantic = self.vectors @ get_embedder()([q])[0] if self.mode != "exact+tfidf" else None
        if self.mode == "embeddings":
            return semantic, semantic
        exact = self._exact(query) + (self._exact(q) if q != query else 0)
        order = tfidf if semantic is None else rank_fusion(tfidf, semantic)
        return exact * 10 + order, np.minimum(1, tfidf + exact)

    def _get_relevant_documents(self, query, *, run_manager=None):
        order, trust = self.scores(query)
        return [Document(self.docs[i].page_content, metadata={**self.docs[i].metadata, "score": round(float(trust[i]), 2)})
                for i in np.argsort(-order, kind="stable")[: self.k]]


@lru_cache(maxsize=1)
def get_places():
    return Places(get_network())


@lru_cache(maxsize=1)
def get_retriever():
    return CommuteRetriever.build(build_cards(get_network()))
