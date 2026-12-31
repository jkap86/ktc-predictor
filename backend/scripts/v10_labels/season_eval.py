"""Season tool folds (season_relative.evaluate) on a chosen Backchannel label file.

    cd backend
    python scripts/v10_labels/season_eval.py <labels.csv> <out.json>

Same folds, learner, min trades and board-top rescale as the season tool;
only the label file changes. The 2026 block still reads start_values_2026.csv.
"""
import functools
import json
import sys
from pathlib import Path

import predictor_v5.season_relative as sr
from predictor_v5.season import board_tops

labels = Path(sys.argv[1]).resolve()
sr.BACKCHANNEL_LABELS = labels
sr.board_tops = functools.partial(board_tops, labels_path=labels)
rep = sr.evaluate()
rep["labels"] = str(labels)
Path(sys.argv[2]).write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")
print(labels.name, "board tops", rep["board_top_by_season"])
for y, f in rep["folds"].items():
    print(y, {m: (s["n"], s["skill"]) for m, s in f.items()})
print("selection", {m: s["skill"] for m, s in rep["selection_2022_24"].items()},
      "all", {m: s["skill"] for m, s in rep["all_folds"].items()})
