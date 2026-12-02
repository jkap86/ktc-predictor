"""Season tool, Backchannel: the v2 model on a start value relative to the board.

Backchannel's stored scale shrinks every season (well-traded stars started
near 8,000 in 2022, 5,000 in 2025 and 2,980 in 2026), so v2's ``log_start``
puts each new season's players where lower-tier players sat in training.
The short-window models gained most of their 2026 skill back by reading the
start value relative to that week's board (``slide.py``). This does the
same for the season model (``season.py`` now uses it for Backchannel): each season's start and end
values are rescaled by ``REFERENCE / board_top`` (the median start value of
the season's top ``TOP`` players with 5+ trades). The target, the log
change, is unchanged by a common rescale; only ``log_start`` becomes
relative. Predictions are scaled back.

``evaluate`` runs v2's folds (train on every earlier season, test on one)
for plain v2 and the relative version on the season tool's Backchannel
labels, and shows how far apart the two put the 2026 start board.

    cd backend
    python -m predictor_v5.season_relative evaluate
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predictor_v5.labels import CsvLabels
from predictor_v5.season import (
    BACKCHANNEL_LABELS, DATA, MIN_TRADES, SOURCES, TOP, UNCLIPPED, board_top, board_tops, rescale,
)
from predictor_v5.whatif_v2 import FULL_SEASON_GAMES, WhatIfModelV2, build_dataset_v2, prior_points_for

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
FOLDS = (2022, 2023, 2024, 2025)


def fit_relative(df: pd.DataFrame, tops: dict[int, float]) -> WhatIfModelV2:
    scaled, _ = rescale(df, tops)
    return WhatIfModelV2(label_source="backchannel-relative", scale_max=UNCLIPPED).fit(scaled)


def predict_relative(model: WhatIfModelV2, df: pd.DataFrame, tops: dict[int, float]) -> dict[str, np.ndarray]:
    scaled, factor = rescale(df, tops)
    band = model.predict_band(scaled)
    return {"value": model.predict(scaled) / factor, "low": band[min(band)] / factor, "high": band[max(band)] / factor}


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def _score(g: pd.DataFrame, col: str) -> dict:
    base = _mae(g["end_value"], g["start_value"])
    m = _mae(g["end_value"], g[col])
    inside = float(((g["end_value"] >= g[f"{col}_low"]) & (g["end_value"] <= g[f"{col}_high"])).mean())
    return {"n": int(len(g)), "mae": round(m, 1), "no_change_mae": round(base, 1),
            "skill": round(1 - m / base, 4), "band_inside": round(inside, 3)}


def evaluate() -> dict:
    source = CsvLabels(BACKCHANNEL_LABELS, name="backchannel", min_trades=MIN_TRADES)
    df = build_dataset_v2(source)
    tops = board_tops()
    rows = []
    for y in FOLDS:
        tr, te = df[df["season"] < y], df[df["season"] == y].copy()
        v2 = WhatIfModelV2(label_source=source.name, scale_max=UNCLIPPED).fit(tr)
        te["v2"] = v2.predict(te)
        band = v2.predict_band(te)
        te["v2_low"], te["v2_high"] = band[min(band)], band[max(band)]
        rel = predict_relative(fit_relative(tr, tops), te, tops)
        te["relative"], te["relative_low"], te["relative_high"] = rel["value"], rel["low"], rel["high"]
        rows.append(te)
    res = pd.concat(rows)
    report = {
        "labels": str(BACKCHANNEL_LABELS.name), "min_trades": MIN_TRADES, "top": TOP,
        "board_top_by_season": {str(s): round(v) for s, v in sorted(tops.items())},
        "folds": {str(y): {m: _score(res[res["season"] == y], m) for m in ("v2", "relative")} for y in FOLDS},
        "all_folds": {m: _score(res, m) for m in ("v2", "relative")},
        "selection_2022_24": {m: _score(res[res["season"] < 2025], m) for m in ("v2", "relative")},
    }
    # 2026: both models as the season tool trains them, at a full 17 games and
    # each player's 2025 points, on the players the tool would show.
    train = df[df["season"].isin(SOURCES["backchannel"]["train_seasons"])]
    players = pd.read_csv(DATA / "start_values_2026.csv", dtype={"player_id": str})
    players = players[(players["bc_trades"] >= MIN_TRADES) & players["bc_value"].notna()].copy()
    top_2026 = board_top(players["bc_value"], players["bc_trades"])
    prior = prior_points_for(2026)
    stats = df[df["season"] == 2025].set_index("player_id")["age"]
    frame = pd.DataFrame({
        "season": 2026, "start_value": players["bc_value"].to_numpy(float),
        "age": (players["player_id"].map(stats) + 1).to_numpy(float), "position": players["position"].to_numpy(),
        "points": players["player_id"].map(prior).fillna(0.0).to_numpy(float), "games": float(FULL_SEASON_GAMES),
        "prior_points": players["player_id"].map(prior).fillna(0.0).to_numpy(float),
    }).dropna(subset=["age"])
    frame = frame[frame["position"].isin(["QB", "RB", "WR", "TE"])]
    v2 = WhatIfModelV2(label_source=source.name, scale_max=UNCLIPPED).fit(train)
    rel = predict_relative(fit_relative(train, tops), frame, {**tops, 2026: top_2026})
    v2_change = np.log(v2.predict(frame) / frame["start_value"].to_numpy())
    rel_change = np.log(rel["value"] / frame["start_value"].to_numpy())
    report["start_2026"] = {
        "board_top": round(top_2026), "players": int(len(frame)),
        "note": "full 17 games at each player's 2025 points",
        "median_predicted_change_v2": round(float(np.median(v2_change)), 4),
        "median_predicted_change_relative": round(float(np.median(rel_change)), 4),
        "median_abs_gap": round(float(np.median(np.abs(v2_change - rel_change))), 4),
    }
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m predictor_v5.season_relative")
    ap.add_argument("command", choices=["evaluate"])
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "season_relative_eval.json")
    a = ap.parse_args(argv)
    rep = evaluate()
    a.out.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: rep[k] for k in ("board_top_by_season", "all_folds", "selection_2022_24", "start_2026")}, indent=1))
    for y, f in rep["folds"].items():
        print(y, {m: (s["skill"], s["band_inside"]) for m, s in f.items()})
    print("wrote", a.out)


if __name__ == "__main__":
    from predictor_v5.season_relative import main as _main

    _main()
