"""Season-tool skill on the player-seasons every label set shares, and how
closely each set's season moves track KTC's (an independent market).

    cd backend
    python scripts/v10_labels/matched.py name=labels.csv [name=labels.csv ...]
"""
import sys

import numpy as np
import pandas as pd

from predictor_v5.labels import CsvLabels, KtcLabels
from predictor_v5.season import MIN_TRADES, UNCLIPPED
from predictor_v5.season_relative import FOLDS
from predictor_v5.whatif_v2 import WhatIfModelV2, build_dataset_v2

sets = dict(a.split("=", 1) for a in sys.argv[1:])
preds = {}
for name, path in sets.items():
    df = build_dataset_v2(CsvLabels(path, name="backchannel", min_trades=MIN_TRADES))
    out = []
    for y in FOLDS:
        tr, te = df[df["season"] < y], df[df["season"] == y].copy()
        te["pred"] = WhatIfModelV2(label_source="backchannel", scale_max=UNCLIPPED).fit(tr).predict(te)
        out.append(te[["player_id", "season", "start_value", "end_value", "pred"]])
    preds[name] = pd.concat(out)

key = ["player_id", "season"]
common = None
for p in preds.values():
    common = p[key] if common is None else common.merge(p[key])
print("matched player-seasons:", len(common), dict(common.groupby("season").size()))


def skill(g):
    return 1 - np.mean(np.abs(g.pred - g.end_value)) / np.mean(np.abs(g.start_value - g.end_value))


rows = []
for name, p in preds.items():
    m = p.merge(common)
    r = {"labels": name, **{str(y): round(skill(m[m.season == y]), 3) for y in FOLDS},
         "sel 22-24": round(skill(m[m.season < 2025]), 3), "all": round(skill(m), 3)}
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

ktc = KtcLabels().load()
ktc = ktc[(ktc.start_value > 0) & (ktc.end_value > 0)]
ktc["ktc_move"] = np.log(ktc.end_value / ktc.start_value)
rows = []
for name, path in sets.items():
    lab = CsvLabels(path, name="b", min_trades=MIN_TRADES).load()
    lab = lab[(lab.start_value > 0) & (lab.end_value > 0)].copy()
    lab["move"] = np.log(lab.end_value / lab.start_value)
    m = lab.merge(ktc[key + ["ktc_move"]]).merge(common)
    r = {"labels": name}
    for s in sorted(m.season.unique()):
        g = m[m.season == s]
        # remove each season's league-wide drift so only relative moves count
        r[str(s)] = round(np.corrcoef(g.move - g.move.median(), g.ktc_move - g.ktc_move.median())[0, 1], 3)
    g = m.assign(a=m.move - m.groupby("season").move.transform("median"),
                 b=m.ktc_move - m.groupby("season").ktc_move.transform("median"))
    r["all"] = round(np.corrcoef(g.a, g.b)[0, 1], 3)
    rows.append(r)
print("correlation with KTC's season move (drift removed), matched players:")
print(pd.DataFrame(rows).to_string(index=False))
