"""Season timing as a what-if input: which encoding, and what a user could enter.

The 2026-11-23 weekly-sequence study (``weekly_model.py``) found that quarter
sums of weekly points beat the season total on trade values, scored on
2022-25 folds together, and that a profile guessed from the total alone gives
the gain back. This study redoes the choice under the selection protocol
(choose on the 2022-24 folds, freeze, check 2025) and asks how much of the
gain survives when the timing comes from a coarse answer a season-tool user
could give, instead of the real weekly line.

Encodings, each on top of v2's seven features and v2's learner/params:

- ``v2``: no timing.
- ``halves``: points in weeks 1-9 and 10-18 (both monotone increasing).
- ``late_share``: share of the season's points scored in weeks 10-18
  (unconstrained), i.e. halves expressed as one slider next to the total.
- ``quarters``: weeks 1-4, 5-8, 9-13, 14-18 (monotone increasing).
- ``late_form``: ``weekly_model``'s last-4-played-weeks minus season ppg.

Every model is trained on actual timing. At test time a timing encoding is
fed one of:

- ``actual``: the real weekly line (the ceiling).
- ``preset``: the season classed into three presets by its weeks 10-18 share
  (fast start < 0.45 <= even <= 0.55 < late surge), and each preset replaced
  by its training-set average profile scaled to the season total. This is
  what a three-button "when do the points come?" input could carry, assuming
  the user picks the right preset.
- ``slider``: the weeks 10-18 share rounded to the nearest 10%, spread over
  the position's average weekly shape: a 0-100% "second-half share" slider.
- ``neutral``: every season given the position's average profile (the
  "even" default a user who skips the question gets).

    cd backend
    python -m predictor_v5.timing_eval                     # both sources, writes artifacts/timing_eval.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from predictor_v5.evaluate import _mae
from predictor_v5.labels import get_label_source
from predictor_v5.model import HGB_PARAMS
from predictor_v5.weekly_model import QUARTERS, WEEK_COLUMNS, build_dataset_weekly, shape_features
from predictor_v5.whatif_v2 import WhatIfModelV2, points_per_game

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DATA = Path(__file__).resolve().parent / "data"
BASE = ["log_start", "age", "points", "games", "ppg", "prior_points", "position_code"]
BASE_MONO = [0, 0, 1, 0, 1, 0, 0]
HALVES = ((0, 9), (9, 18))
ENCODINGS = {
    "halves": (["h1", "h2"], [1, 1]),
    "late_share": (["late_share"], [0]),
    "quarters": (["q1", "q2", "q3", "q4"], [1, 1, 1, 1]),
    "late_form": (["late_form"], [0]),
}
PRESET_CUTS = (0.45, 0.55)
PRESETS = ("fast_start", "even", "late_surge")
SELECT_SEASONS = (2022, 2023, 2024)
CHECK_SEASON = 2025
SOURCES = {
    "ktc": {"labels": "ktc", "min_trades": 0, "zip": None, "min_season": 0},
    "backchannel_mfl_sf": {
        "labels": f"csv:{DATA / 'backchannel_labels_2019_2025_mfl_full.csv'}",
        "min_trades": 5,
        "zip": "data/training-data-2019.zip",
        "min_season": 2020,
    },
}


def profile_columns(weekly: np.ndarray) -> dict[str, np.ndarray]:
    """Half and quarter sums, the weeks 10-18 share and its preset class."""
    out = {f"h{i + 1}": weekly[:, a:b].sum(axis=1) for i, (a, b) in enumerate(HALVES)}
    out.update({f"q{i + 1}": weekly[:, a:b].sum(axis=1) for i, (a, b) in enumerate(QUARTERS)})
    total = weekly.sum(axis=1)
    out["late_share"] = np.where(total > 0, out["h2"] / np.where(total > 0, total, 1.0), 0.5)
    out["preset"] = np.select(
        [out["late_share"] < PRESET_CUTS[0], out["late_share"] > PRESET_CUTS[1]], [PRESETS[0], PRESETS[2]], PRESETS[1]
    )
    return out


def add_timing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    weekly = df[WEEK_COLUMNS].to_numpy(float)
    for k, v in profile_columns(weekly).items():
        df[k] = v
    df["late_form"] = shape_features(weekly, df["games"].to_numpy(float))["late_form"]
    return df


def features(df: pd.DataFrame, extra: list[str]) -> np.ndarray:
    points = df["points"].astype(float).to_numpy()
    games = df["games"].astype(float).to_numpy()
    cols = [
        np.log(df["start_value"].astype(float).to_numpy()),
        df["age"].astype(float).to_numpy(),
        points,
        games,
        points_per_game(points, games),
        df["prior_points"].astype(float).to_numpy(),
        df["position"].map(["QB", "RB", "WR", "TE"].index).astype(float).to_numpy(),
    ]
    cols += [df[c].astype(float).to_numpy() for c in extra]
    return np.column_stack(cols)


def fit(train: pd.DataFrame, encoding: str) -> HistGradientBoostingRegressor:
    extra, mono = ENCODINGS[encoding]
    est = HistGradientBoostingRegressor(monotonic_cst=BASE_MONO + mono, **HGB_PARAMS)
    return est.fit(features(train, extra), np.log(train["end_value"] / train["start_value"]))


def substitute(test: pd.DataFrame, train: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Replace the test rows' timing with a profile a user could have given (see module doc)."""
    if mode == "actual":
        return test
    weekly_train = train[WEEK_COLUMNS].to_numpy(float)
    total_train = weekly_train.sum(axis=1, keepdims=True)
    ok = total_train[:, 0] > 0
    shares = pd.DataFrame(weekly_train[ok] / total_train[ok], columns=WEEK_COLUMNS)
    shares["position"] = train["position"].to_numpy()[ok]
    shares["preset"] = train["preset"].to_numpy()[ok]
    keys = ["position", "preset"] if mode == "preset" else ["position"]
    profile = shares.groupby(keys)[WEEK_COLUMNS].mean()
    pos_profile = shares.groupby("position")[WEEK_COLUMNS].mean()
    out = test.copy()
    rows = []
    for _, r in out.iterrows():
        key = (r["position"], r["preset"]) if mode == "preset" else r["position"]
        prof = (profile.loc[key] if key in profile.index else pos_profile.loc[r["position"]]).to_numpy(float)
        if mode == "slider":
            # The user's weeks 10-18 share, to the nearest 10%, spread over the position's weekly shape.
            share = round(float(r["late_share"]) * 10) / 10
            a, b = HALVES[1]
            prof = prof.copy()
            prof[:a] *= (1 - share) / max(prof[:a].sum(), 1e-9)
            prof[a:b] *= share / max(prof[a:b].sum(), 1e-9)
        rows.append(prof * float(r[WEEK_COLUMNS].sum()))
    weekly = np.vstack(rows) if rows else np.zeros((0, len(WEEK_COLUMNS)))
    for k, v in profile_columns(weekly).items():
        if k != "preset":
            out[k] = v
    # late_form needs played weeks; a smooth profile has none to pick, so it
    # becomes the profile's last-4-weeks mean minus season ppg (0 for neutral-ish).
    out["late_form"] = shape_features(weekly, out["games"].to_numpy(float))["late_form"]
    return out


def skill(rows: pd.DataFrame, col: str) -> float:
    end, start = rows["end_value"].to_numpy(float), rows["start_value"].to_numpy(float)
    return round(1 - _mae(end, rows[col]) / _mae(end, start), 4)


def run_source(name: str, cfg: dict) -> dict:
    source = get_label_source(cfg["labels"], min_trades=cfg["min_trades"])
    df = build_dataset_weekly(source, cfg["zip"]) if cfg["zip"] else build_dataset_weekly(source)
    if cfg["min_season"]:
        df = df[df["season"] >= cfg["min_season"]]
    df = add_timing(df).reset_index(drop=True)
    preds = []
    for season in [*SELECT_SEASONS, CHECK_SEASON]:
        train, test = df[df["season"] < season], df[df["season"] == season].copy()
        v2 = WhatIfModelV2(label_source=source.name, scale_max=source.scale_max).fit(train)
        test["pred_v2"] = v2.predict(test)
        start = test["start_value"].to_numpy(float)
        for enc, (extra, _) in ENCODINGS.items():
            est = fit(train, enc)
            for mode in ("actual", "slider", "preset", "neutral"):
                fed = substitute(test, train, mode)
                test[f"pred_{enc}_{mode}"] = np.clip(start * np.exp(est.predict(features(fed, extra))), 0, source.scale_max)
        preds.append(test)
    out = pd.concat(preds, ignore_index=True)
    pred_cols = [c for c in out.columns if c.startswith("pred_")]
    sel = out[out["season"].isin(SELECT_SEASONS)]
    chk = out[out["season"] == CHECK_SEASON]
    table = {
        c[5:]: {
            "select_2022_24": skill(sel, c),
            "check_2025": skill(chk, c),
            "by_season": {int(s): skill(g, c) for s, g in out.groupby("season")},
        }
        for c in pred_cols
    }
    # Selection on actual timing only (the encoding), then frozen for 2025.
    candidates = ["v2"] + [f"{e}_actual" for e in ENCODINGS]
    chosen = max(candidates, key=lambda k: table[k]["select_2022_24"])
    by_pos = {
        p: {k: skill(g, f"pred_{k}") for k in ["v2", chosen, chosen.replace("_actual", "_preset")]}
        for p, g in chk.groupby("position")
    }
    preset_counts = out.groupby(["season", "preset"]).size().unstack(fill_value=0).to_dict(orient="index")
    return {
        "source": name,
        "label_source": source.name,
        "rows": {int(s): int(n) for s, n in out.groupby("season").size().items()},
        "chosen_on_2022_24": chosen,
        "skill": table,
        "check_2025_by_position": by_pos,
        "preset_counts": {int(k): v for k, v in preset_counts.items()},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="predictor_v5.timing_eval")
    parser.add_argument("--sources", default=",".join(SOURCES))
    args = parser.parse_args(argv)
    result = {
        "protocol": "train on seasons < Y; choose encoding on pooled 2022-24 folds with actual timing; frozen check on 2025",
        "presets": {"cuts_on_weeks_10_18_share": list(PRESET_CUTS), "names": list(PRESETS)},
        "sources": [run_source(s, SOURCES[s]) for s in args.sources.split(",")],
    }
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "timing_eval.json").write_text(json.dumps(result, indent=2) + "\n")
    for src in result["sources"]:
        print(f"\n== {src['source']} rows {src['rows']} chosen {src['chosen_on_2022_24']}")
        for k, v in src["skill"].items():
            print(f"{k:24s} select {v['select_2022_24']:.4f}  2025 {v['check_2025']:.4f}  {v['by_season']}")
        print("2025 by position", src["check_2025_by_position"])
        print("presets", src["preset_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
