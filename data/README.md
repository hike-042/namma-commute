# Data

`network.npz` and `network.json` are packed copies of two open timetables:

- BMTC buses: https://github.com/Vonter/bmtc-gtfs (from the Namma BMTC app)
- Namma Metro: https://github.com/Vonter/bmrcl-gtfs (from timetables published by BMRCL)

Both are by Vonter, under the Open Database License (ODbL) 1.0:
https://opendatacommons.org/licenses/odbl/1-0/
These packed copies are shared under the same license. The app's code has its own license (MIT).

To refresh: delete `bmtc.zip` and `bmrcl.zip` here if present, then run `python -m commute.build_data`.
