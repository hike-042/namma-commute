# Contributing

Thanks for helping. You do not need to be an expert, and reporting a wrong answer counts.

## Report a wrong answer
Open an issue with the question you asked, what the app said, and what is right.

## Change the code
1. Fork the repo and create a branch.
2. Set it up as shown in the README.
3. Make one change per pull request.
4. Run `python -m pytest` and `python -m eval.run_eval`. Both should pass.
5. Open a pull request and say what changed and why.

AI tools are fine to use. Please read and understand the code you submit.

## Good places to start
- **Local names:** add short names people really use to `ALIASES` in `commute/knowledge.py` (example: "kr puram").
- **More test questions:** add ones that fail to `eval/questions.json`.
- **Kannada questions:** place names already work in Kannada, full questions do not.
- **Landmarks:** match colleges, malls and tech parks to the nearest stop.
- **Delay model:** record live delays with `python -m commute.live` and train on them.
- **Walking routes:** use OpenStreetMap paths instead of straight lines.

## Rules for answers
- Routes, times and fares must come from the timetable, never from the LLM.
- If the app does not know, it should say so.

## Data
Problems in the timetable itself belong with the source projects:
[bmtc-gtfs](https://github.com/Vonter/bmtc-gtfs) and [bmrcl-gtfs](https://github.com/Vonter/bmrcl-gtfs).
Never commit API keys. Do not add data copied from Google Maps, its terms do not allow it.

Code contributions are under MIT. Be kind to each other.
