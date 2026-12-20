"""Can trade-derived values help predict KTC? Two ideas, scored on KTC v2's folds.

A) Synthetic KTC history. Map the trade market (MFL/Backchannel v1, superflex
   board) onto the KTC scale on seasons where both exist, then turn older
   trade values into KTC-scale labels (2019; 2018 has no stats) and train the
   KTC v2 model on the longer history. Optionally also add synthetic rows for
   2020+ players KTC never labelled. Test rows are always real KTC.
B) Trade value as an input. Add the trade market's view of the player at
   week 1 (relative to the top of that week's board, the gap to KTC, the
   off-season move, and how many trades back it) to the KTC v2 model.

Both use v2's learner, parameters and monotone points curve unchanged and the
usual chronological folds (train on seasons < Y, test Y). Variants are chosen
on the pooled 2022-24 folds and checked on 2025. The mapping in A is refitted
in every fold on seasons before the test season only.

Trade values are relative to the board's top so the trade scale's season
slide drops out: ``rel = log(value / mean of the week's top 5 players)``
(players with 5+ trades in the window; picks excluded).

    cd backend
    python -m predictor_v5.ktc_trade_eval
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

from predictor_v5.data import POSITIONS
from predictor_v5.evaluate import summarize_exact
from predictor_v5.labels import get_label_source
from predictor_v5.model import HGB_PARAMS, POINTS_GRID_STEP
from predictor_v5.whatif_v2 import MONOTONIC_V2, build_dataset_v2, load_season_stats_v2, make_features_v2, points_per_game

HERE = Path(__file__).resolve().parent
WEEKLY = HERE / "data" / "weekly_values_v1_sf.csv.gz"
ZIP_2019 = HERE.parent / "data" / "training-data-2019.zip"
OUT = HERE / "artifacts" / "ktc_trade_eval.json"

START_WEEK, END_WEEK = 1, 17  # week 1 = early Sept; week 17 = late Dec, KTC's end date
MIN_TRADES = 5
TOP_N = 5
KTC_MAX = 9999.0
SELECT, CHECK = (2022, 2023, 2024), 2025


# ---------------------------------------------------------------- trade board

def board_features() -> pd.DataFrame:
    """Per (player, season): relative trade value at week 1 and week 17, trades, off-season move."""
    w = pd.read_csv(WEEKLY, dtype={"player_id": str})
    w = w[~w["player_id"].str.startswith("pick|")]
    w = w[w["week"].isin([START_WEEK, END_WEEK])]
    ok = w[w["trades_window"] >= MIN_TRADES]
    top = (
        ok.sort_values("value", ascending=False)
        .groupby(["season", "week"])["value"]
        .apply(lambda v: v.head(TOP_N).mean())
        .rename("top")
    )
    w = w.join(top, on=["season", "week"])
    w["rel"] = np.log(w["value"] / w["top"])
    w.loc[w["trades_window"] < MIN_TRADES, "rel"] = np.nan
    s = w[w["week"] == START_WEEK].set_index(["season", "player_id"])
    e = w[w["week"] == END_WEEK].set_index(["season", "player_id"])
    out = pd.DataFrame({"t_rel_start": s["rel"], "t_trades": s["trades_window"]}).join(
        pd.DataFrame({"t_rel_end": e["rel"]}), how="outer"
    )
    out = out.reset_index()
    prev = out[["season", "player_id", "t_rel_end"]].assign(season=out["season"] + 1)
    out = out.merge(prev.rename(columns={"t_rel_end": "t_rel_prev_end"}), on=["season", "player_id"], how="left")
    out["t_offseason_move"] = out["t_rel_start"] - out["t_rel_prev_end"]
    return out.drop(columns=["t_rel_prev_end"])


# ---------------------------------------------------------------- model

def _features(df: pd.DataFrame, extra: list[str]) -> np.ndarray:
    base = make_features_v2(df)
    if not extra:
        return base
    return np.column_stack([base, df[extra].astype(float).to_numpy()])


def _fit(df: pd.DataFrame, extra: list[str], weight=None) -> HistGradientBoostingRegressor:
    est = HistGradientBoostingRegressor(monotonic_cst=MONOTONIC_V2 + [0] * len(extra), **HGB_PARAMS)
    y = np.log(df["end_value"].to_numpy(float) / df["start_value"].to_numpy(float))
    return est.fit(_features(df, extra), y, sample_weight=weight)


def _predict(est, df: pd.DataFrame, extra: list[str]) -> np.ndarray:
    """v2's monotone curve: running max of the prediction along a points grid (ppg moves with it), row by row."""
    X = _features(df, extra)
    pts, ppg, games = 2, 4, 3  # FEATURES_V2 positions
    idx = np.floor(np.maximum(X[:, pts], 0.0) / POINTS_GRID_STEP).astype(int)
    grid = np.arange(idx.max() + 1) * POINTS_GRID_STEP
    out = np.empty(len(X))
    for i, row in enumerate(X):
        Xg = np.repeat(row[None, :], idx[i] + 1, axis=0)
        Xg[:, pts] = grid[: idx[i] + 1]
        Xg[:, ppg] = points_per_game(Xg[:, pts], np.full(len(Xg), row[games]))
        out[i] = np.max(est.predict(Xg))
    pred = df["start_value"].to_numpy(float) * np.exp(out)
    return np.clip(pred, 0.0, KTC_MAX)


def _score(rows: pd.DataFrame) -> dict:
    s = summarize_exact(rows)
    return {"n": s["n"], "mae": round(s["model_mae"], 1), "no_change_mae": round(s["no_change_mae"], 1), "skill": round(s["skill"], 4)}


def run_variant(ktc: pd.DataFrame, make_train, extra: list[str], seasons) -> pd.DataFrame:
    preds = []
    for y in seasons:
        train, weight = make_train(y)
        test = ktc[ktc["season"] == y].copy()
        est = _fit(train, extra, weight)
        test["pred_value"] = _predict(est, test, extra)
        preds.append(test)
    return pd.concat(preds, ignore_index=True)


def report(preds: pd.DataFrame) -> dict:
    sel = preds[preds["season"].isin(SELECT)]
    return {
        "select_2022_24": _score(sel),
        "check_2025": _score(preds[preds["season"] == CHECK]),
        "by_season": {int(s): _score(g) for s, g in preds.groupby("season")},
    }


# ---------------------------------------------------------------- A: synthetic KTC

def fit_mapping(ktc_board: pd.DataFrame, seasons) -> IsotonicRegression:
    """log KTC ~ isotonic(relative trade value), from week-1 and week-17 pairs of the given seasons."""
    d = ktc_board[ktc_board["season"].isin(seasons)]
    x = np.concatenate([d["t_rel_start"], d["t_rel_end"]])
    yv = np.concatenate([np.log(d["start_value"]), np.log(d["end_value"])])
    keep = np.isfinite(x)
    return IsotonicRegression(out_of_bounds="clip").fit(x[keep], yv[keep])


def synthetic_rows(stats: pd.DataFrame, board: pd.DataFrame, mapping, seasons, exclude: pd.DataFrame | None) -> pd.DataFrame:
    """KTC-scale rows from trade values for the given seasons (5+ trades at both ends)."""
    d = stats[stats["season"].isin(seasons)].merge(board, on=["season", "player_id"])
    d = d[np.isfinite(d["t_rel_start"]) & np.isfinite(d["t_rel_end"])]
    if exclude is not None:
        d = d.merge(exclude[["season", "player_id"]].assign(_k=1), on=["season", "player_id"], how="left")
        d = d[d["_k"].isna()].drop(columns="_k")
    d = d.copy()
    d["start_value"] = np.clip(np.exp(mapping.predict(d["t_rel_start"])), 1.0, KTC_MAX)
    d["end_value"] = np.clip(np.exp(mapping.predict(d["t_rel_end"])), 1.0, KTC_MAX)
    return d[d["position"].isin(POSITIONS)]


def main() -> int:
    ktc = build_dataset_v2(get_label_source("ktc"))
    board = board_features()
    ktc = ktc.merge(board, on=["season", "player_id"], how="left")
    ktc["t_gap"] = np.log(ktc["start_value"] / KTC_MAX) - ktc["t_rel_start"]
    ktc["t_log_trades"] = np.log1p(ktc["t_trades"].fillna(0))
    seasons = [2021, 2022, 2023, 2024, 2025]
    stats19 = load_season_stats_v2(ZIP_2019)  # 2019-25 stats, 2019 included
    results, mapping_info = {}, {}

    def real(y):
        return ktc[ktc["season"] < y], None

    # baseline: KTC v2 as is
    results["v2"] = report(run_variant(ktc, real, [], seasons))

    # ---- B: trade value as input
    b_sets = {
        "B1 trade rel start": ["t_rel_start"],
        "B2 gap to KTC": ["t_gap"],
        "B3 gap + offseason move": ["t_gap", "t_offseason_move"],
        "B4 gap + trades": ["t_gap", "t_log_trades"],
        "B5 rel + gap + move + trades": ["t_rel_start", "t_gap", "t_offseason_move", "t_log_trades"],
    }
    for name, extra in b_sets.items():
        results[name] = report(run_variant(ktc, real, extra, seasons))
        print(name, results[name]["select_2022_24"]["skill"], results[name]["check_2025"]["skill"], flush=True)

    # ---- A: synthetic KTC from trade values
    for y in seasons:
        m = fit_mapping(ktc, [s for s in range(2020, y)])
        d = ktc[ktc["season"] == y]
        keep = np.isfinite(d["t_rel_start"])
        err = np.abs(np.exp(m.predict(d.loc[keep, "t_rel_start"])) - d.loc[keep, "start_value"])
        mapping_info[y] = {"fit_seasons": f"2020-{y - 1}", "test_start_mae": round(float(err.mean()), 1), "test_start_median_ae": round(float(err.median()), 1)}

    def synth(y, older: bool, fill: bool, w: float):
        m = fit_mapping(ktc, [s for s in range(2020, y)])
        parts = [ktc[ktc["season"] < y].assign(_w=1.0)]
        if older:
            parts.append(synthetic_rows(stats19, board, m, [2019], None).assign(_w=w))
        if fill:
            parts.append(synthetic_rows(stats19, board, m, range(2020, y), ktc).assign(_w=w))
        train = pd.concat(parts, ignore_index=True)
        return train, train["_w"].to_numpy()

    a_sets = {
        "A1 + synthetic 2019": (True, False, 1.0),
        "A2 + synthetic 2019 (half weight)": (True, False, 0.5),
        "A3 + synthetic fill-in 2020+": (False, True, 1.0),
        "A4 + synthetic 2019 and fill-in": (True, True, 1.0),
        "A5 + synthetic 2019 and fill-in (half weight)": (True, True, 0.5),
    }
    counts = {}
    for name, (older, fill, w) in a_sets.items():
        results[name] = report(run_variant(ktc, lambda y: synth(y, older, fill, w), [], seasons))
        tr, _ = synth(2025, older, fill, w)
        counts[name] = {"train_rows_for_2025_fold": int(len(tr)), "synthetic": int(len(tr) - (ktc["season"] < 2025).sum())}
        print(name, results[name]["select_2022_24"]["skill"], results[name]["check_2025"]["skill"], flush=True)

    best = max(results, key=lambda k: results[k]["select_2022_24"]["skill"])
    out = {
        "protocol": "KTC v2 learner and params; train seasons < Y, test Y on real KTC; select on pooled 2022-24, check 2025",
        "trade_board": f"weekly_values_v1_sf, weeks {START_WEEK}/{END_WEEK}, {MIN_TRADES}+ trades, rel to top-{TOP_N} mean",
        "mapping_check": mapping_info,
        "synthetic_counts": counts,
        "results": results,
        "selected": best,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: (v["select_2022_24"]["skill"], v["check_2025"]["skill"]) for k, v in results.items()}, indent=1))
    print("selected:", best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
