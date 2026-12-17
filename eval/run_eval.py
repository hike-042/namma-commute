"""Asks test questions and scores the answers.

Run: python -m eval.run_eval                     (questions.json and held_out.json)
     python -m eval.run_eval eval/my_questions.json    (your own file)
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from commute.agent import ask
from commute.knowledge import simple

NOW = datetime(2026, 12, 17, 17, 30)


def passed(case, r):
    ok = case.get("expect", "").lower() in r["answer"].lower()
    if "from" in case:
        ok = ok and bool(r.get("journeys")) and simple(case["from"]) in simple(r["origin"]["name"]) \
            and simple(case["to"]) in simple(r["destination"]["name"])
    return ok


def main():
    files = sys.argv[1:] or [Path(__file__).parent / f for f in ("questions.json", "held_out.json")]
    cases = [c for f in files for c in json.loads(Path(f).read_text(encoding="utf-8"))]
    good = 0
    for c in cases:
        r = ask(c["q"], NOW)
        ok = passed(c, r)
        good += ok
        print("PASS" if ok else "FAIL", c["q"])
        if not ok:
            print("     ", r["answer"][:160].replace("\n", " "), r["trace"])
    print(f"\n{good}/{len(cases)} correct ({'with LLM' if os.getenv('GROQ_API_KEY') else 'rules only, no LLM'})")
    return good == len(cases)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
