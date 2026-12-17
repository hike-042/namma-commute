# Namma Commute

One place to plan trips across BMTC buses and Namma Metro in Bengaluru.

- **Plan a trip:** bus and metro together, with fares, tight-change warnings and a backup if you miss your ride
- **Live bus delays:** shows if your bus is late or early today, when it is being tracked
- **How late a route usually is:** a small bot watches live buses all day and learns this for each route and hour
- **Last way home:** the latest you can leave tonight and still get back
- **Meet halfway:** metro stations that are fair for two people
- **Ask a question:** "last metro from Majestic", "where does bus 500-D go?"

Stop names show in English and Kannada, and you can search in both.

![Screenshot](docs/screenshot.png)

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac or Linux
pip install -r requirements.txt
streamlit run app.py
```

It works without any key. To let an LLM read questions and write answers, get a free key from
https://console.groq.com and set it before starting:

```bash
$env:GROQ_API_KEY="your-key"     # Windows PowerShell
# export GROQ_API_KEY=your-key   # Mac or Linux
```

Never commit the key. `.env` and `.streamlit/secrets.toml` are already ignored by git.

## How it works

```mermaid
flowchart TD
    Q[Question] --> U[Understand]
    U -->|trip| F[Find places]
    U -->|facts| R[Retrieve cards]
    U -->|other| H[Say what it can do]
    F -->|place unknown| N1[Ask for a nearby stop]
    F --> P[Search timetable]
    P --> A[Write answer]
    R --> G{Good match?}
    G -->|yes| A
    G -->|no, first try| W[Rewrite search] --> R
    G -->|no, second try| N2[Say not found]
    A --> C[Check every number]
```

- **Route search:** the RAPTOR algorithm over 71,511 trips. A k-d tree finds stops within walking distance.
- **Question reading:** patterns find the two places. An intent classifier (logistic regression on sentence embeddings)
  separates transit questions from everything else.
- **Retrieval (RAG):** 5,008 text cards, one per bus route, metro station and line. Exact names first, then TF-IDF.
- **LangGraph** runs the steps. The LLM is optional, and a trip plan never comes from it.
- **Number check:** if an LLM answer has a time, fare or bus number that is not in the timetable, it is thrown away.

### Why search does not use embeddings

We tried. On 600 generated questions (`python -m eval.compare_search`):

| Search | Right card first | With typos |
|---|---|---|
| TF-IDF | 81.3% | 62.7% |
| Embeddings | 32.3% | 28.3% |
| Embeddings + TF-IDF + exact names (rank fusion) | 91.3% | 89.0% |
| **TF-IDF + exact names (used)** | **98.8%** | **97.7%** |

Bus numbers and place names need matching letters, not similar meaning. The questions are generated from the same names
the search knows, so these numbers compare methods. They are not real-world accuracy.

| File | Job |
|---|---|
| `commute/build_data.py` | Downloads and packs the timetables |
| `commute/network.py` | Finds journeys and fares |
| `commute/knowledge.py` | Place names, text cards, search |
| `commute/ml.py` | Embeddings, intent classifier, rank fusion |
| `commute/live.py` | Live delays and the recorder |
| `commute/learn.py` | The bot that learns usual delays, run by GitHub on a schedule |
| `commute/agent.py` | The LangGraph agent |
| `app.py` | The screen |

## Tests

```bash
python -m commute.build_data     # downloads the original files (about 92 MB), needed for the first test
python -m pytest
python -m eval.run_eval
```

- The first test plans random trips and confirms that every ride exists in the original timetable files.
- `eval/` has 60 questions. The 30 in `held_out.json` scored **20/30 the first time**, before any fixes, without an LLM.
  All 60 pass now because the failures were fixed, so they only guard against things breaking again.
- For an honest score, write new questions in `eval/my_questions.json` and run
  `python -m eval.run_eval eval/my_questions.json` once, before fixing anything.

## Limits

- Live delays cover tracked buses only, not the metro, and lag by about 3 minutes. Planned times come from the Namma BMTC app and can be wrong.
- Knows stops and stations, not shops, offices or street addresses.
- Walking times are straight-line distance plus 30%. Rivers, flyovers and station depth are not counted.

## Machine learning on real bus data

`eval/travel_time.py` predicts bus travel time from GPS traces of 1,942 BMTC buses (one day in August 2019, not included here).
Average error on buses the model never saw, for trips averaging 22 minutes:

| Method | Average error |
|---|---|
| One fixed speed | 5.9 min |
| Average speed for each hour | 5.6 min |
| **Gradient boosting** (place, distance, hour) | **3.8 min** |

It is one day, years ago, so the app does not use this model. To build a current one, record live delays:

```bash
python -m commute.live      # saves every tracked bus every 3 minutes, into recordings/
```

Please ask reclaim.city before recording for weeks.

## Next steps

1. Train a delay model once the bot has a few weeks of data.
2. Rank trips by the chance of making each change.
3. Walking routes from OpenStreetMap instead of straight lines.
4. Questions collected from real commuters.

## Contributing

Contributions are welcome, including first ones. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Data and license

Fonts are by Ek Type (SIL Open Font License), see `static/FONTS_LICENSE.txt`. Timetables by [Vonter](https://github.com/Vonter) (ODbL), see `data/README.md`. Live delays by
[reclaim.city](https://api.reclaim.city/docs/). Code is MIT.
Not connected to BMTC or BMRCL. Built with AI assistance.
