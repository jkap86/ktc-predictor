"""Short-window tool folds (any_window.evaluate) on chosen Backchannel values.

    cd backend
    python scripts/v10_labels/window_eval.py <weekly_values.csv[.gz]> <bc_weekly_2026.csv> <out.json>

Same folds, windows (1-17 games), relative start and 50+-trade 2026 rule as
the tool; only the historical weekly values and the 2026 Tuesday values change.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import predictor_v5.any_window as aw
import predictor_v5.window_tool as wt

hist, live, out = (Path(p).resolve() for p in sys.argv[1:4])
tmp = Path(tempfile.mkdtemp())
for f in wt.DATA.iterdir():
    if f.name != "bc_weekly_2026.csv":
        os.symlink(f, tmp / f.name)
os.symlink(live, tmp / "bc_weekly_2026.csv")
wt.DATA = tmp
aw.DEFAULT_VALUES = hist
rep = aw.evaluate(17)
rep["values"] = {"history": str(hist), "live_2026": str(live)}
out.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")
src = rep["sources"]["backchannel"]
for label in ("selection", "check", "2026"):
    b = src[label]
    if b:
        print(label, {k: (b[k]["n"], b[k]["dedicated"], b[k]["pooled"]) for k in ("3", "6", "all") if k in b})
print("2026 last start week", src["2026_last_start_week"])
