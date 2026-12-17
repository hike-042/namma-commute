"""Compares TF-IDF, embeddings and hybrid search on 600 generated questions.

Run: python -m eval.compare_search
Each question names one real station or bus. Half contain a typing mistake. The right card is known,
so we can measure Hit@1 (right card first) and MRR (1 / position of the right card, averaged).
"""
import random

import numpy as np

from commute.knowledge import get_retriever

ASK = {"metro": ["when does the last train leave {}", "what time do trains start at {}", "how late does the metro run at {}",
                 "which line is {} on", "{} station timings"],
       "bus": ["where does {} go", "stops of bus {}", "how often does {} run", "first bus of route {}", "{} schedule"]}


def typo(text, rnd):
    letters = [i for i in range(1, len(text) - 1) if text[i].isalpha() and text[i + 1].isalpha()]
    if not letters:
        return text
    i = rnd.choice(letters)
    return rnd.choice([text[:i] + text[i + 1:], text[:i] + text[i + 1] + text[i] + text[i + 2:], text[:i] + text[i] + text[i:]])


def main():
    docs, rnd, cases = get_retriever().docs, random.Random(11), []
    r = get_retriever()
    r.add_vectors()
    stations = [d for d in docs if d.metadata["type"] == "metro"]
    buses = [d for d in docs if d.metadata["type"] == "bus" and len(d.metadata["key"].split()) == 1]
    for n in range(600):
        kind, d = ("metro", rnd.choice(stations)) if n % 2 else ("bus", rnd.choice(buses))
        name = d.metadata["key"]
        bad = n % 4 >= 2
        if bad:
            name = typo(name, rnd) if kind == "metro" else name.replace("-", rnd.choice(["", " "]))
        cases.append((rnd.choice(ASK[kind]).format(name), d.metadata["title"], bad))
    print(f"{'Search':<14}{'Hit@1':>8}{'MRR':>8}{'Hit@1 with typos':>19}")
    for mode in ("tfidf", "embeddings", "exact+tfidf", "hybrid"):
        r = r.model_copy(update={"mode": mode})
        pos = []
        for q, want, _ in cases:
            order = np.argsort(-r.scores(q)[0], kind="stable")[:50]
            pos.append(next((i + 1 for i, x in enumerate(order) if docs[x].metadata["title"] == want), 0))
        pos, bad = np.array(pos), np.array([c[2] for c in cases])
        mrr = np.where(pos > 0, 1 / np.maximum(pos, 1), 0)
        print(f"{mode:<14}{(pos == 1).mean():>8.1%}{mrr.mean():>8.3f}{(pos[bad] == 1).mean():>19.1%}")


if __name__ == "__main__":
    main()
