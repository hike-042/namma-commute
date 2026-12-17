# Namma Commute

Bengaluru trip planner for BMTC buses and Namma Metro. Read README.md first for how it works.

## Commands
- Run the app: `streamlit run app.py`
- Tests: `python -m pytest` and `python -m eval.run_eval` (both must pass before a commit)
- Rebuild the timetable: `python -m commute.build_data`
- Try the delay bot once: `python -m commute.learn delays.json`

## Rules
- Routes, times and fares come from the timetable or the live feed, never from an LLM.
- If the app does not know, it says so.
- Measure before adding a model. Embeddings were tested for search and removed because they made it worse.
- Do not put made-up accuracy numbers in the README. `eval/my_questions.json` is for an honest first-try score.
- Never commit API keys, `recordings/` or the IISc GPS file (it has no stated license).
- Keep the live feed light: one request at most every minute per app, every 3 minutes for the bot.

## What to do next, in order
1. Run the app on Windows. Check that the street map background and live delays appear.
2. Add a Groq key and check answers in "Ask a question".
3. Check that the `live-data` branch is growing, and that the "5 min or more late" note shows for busy routes.
4. Put the app online with Streamlit Community Cloud and add the link to README.md.
5. After 3 to 4 weeks of data: rank trips by how often their changes are made in time.
