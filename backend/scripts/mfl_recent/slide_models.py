"""v2 vs slide-aware models (relative start, drift split, both) on several
Backchannel label files, v2's folds (train on seasons < Y, test Y, 2022-25).

    cd backend && PYTHONPATH=. python scripts/mfl_recent/slide_models.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from predictor_v5.drift_model import DriftSplitModel, log_change
from predictor_v5.labels import CsvLabels
from predictor_v5.season import UNCLIPPED, board_tops, rescale
from predictor_v5.whatif_v2 import WhatIfModelV2, build_dataset_v2

warnings.filterwarnings("ignore")
DATA = Path("predictor_v5/data")
LABELS = {
    "tool (Sleeper-era)": DATA / "backchannel_labels_2019_2025.csv",
    "mfl before": DATA / "backchannel_labels_2019_2025_mfl_full.csv",
    "mfl after": DATA / "backchannel_labels_2019_2025_mfl_recent.csv",
}
FOLDS = (2022, 2023, 2024, 2025)


def fit_predict(kind, tr, te, tops):
    if kind.startswith("rel"):
        tr, _ = rescale(tr, tops)
        te, factor = rescale(te, tops)
    else:
        factor = 1.0
    if kind.endswith("split-mean") or kind.endswith("split-last"):
        m = DriftSplitModel(label_source="bc", scale_max=UNCLIPPED, drift_how=kind.rsplit("-", 1)[1]).fit(tr)
    else:
        m = WhatIfModelV2(label_source="bc", scale_max=UNCLIPPED).fit(tr)
    return m.predict(te) / factor


MODELS = ("v2", "relative", "split-mean", "split-last", "rel+split-last")


def run(path):
    df = build_dataset_v2(CsvLabels(path, name="bc", min_trades=5))
    tops = board_tops(path)
    out = []
    for y in FOLDS:
        tr, te = df[df.season < y], df[df.season == y].copy()
        for k in MODELS:
            te[k] = fit_predict(k, tr, te, tops)
        out.append(te)
    return pd.concat(out)


def skill(g, col):
    return 1 - np.abs(g[col] - g.end_value).mean() / np.abs(g.start_value - g.end_value).mean()


res = {name: run(p) for name, p in LABELS.items()}
key = ["player_id", "season"]
matched = res["mfl before"][key].merge(res["mfl after"][key])
for name, r in res.items():
    for label, rows in (("all rows", r), ("matched before/after", r.merge(matched) if name.startswith("mfl") else None)):
        if rows is None:
            continue
        print(f"\n{name}, {label}")
        print("season    n  slide  " + "  ".join(f"{k:>14}" for k in MODELS))
        for y in FOLDS + ("all",):
            g = rows if y == "all" else rows[rows.season == y]
            slide = np.exp(np.median(log_change(g))) - 1
            print(f"{y!s:6} {len(g):4} {slide:+6.1%}  " + "  ".join(f"{skill(g, k):14.3f}" for k in MODELS))
