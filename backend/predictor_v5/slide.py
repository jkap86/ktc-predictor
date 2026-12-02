"""Board slide for the short-window models: the season's own recent drift.

Backchannel's whole board slid 1.5-2% a week through 2026 and the window
models, which learned an average slide from past seasons, expected about
60% of it. Two ways to use what the season itself shows, both known at the
window's start:

- **slide input** (``board_drift`` feature): the board's median weekly log
  change over the last ``LOOKBACK`` weeks before the window (players with a
  value at both weeks and, for Backchannel, 5+ trades at both), as an extra
  model input. Week 1 has no history and gets 0.
- **recent miss**: after the model predicts, add the median log residual of
  the same model on this season's windows of the same length that finished
  in the last ``MISS_WEEKS`` weeks before this one (end week ``<= w``). Weeks
  with no finished window get no correction.

``evaluate`` scores the base model, each fix and both, on the study's
2022-25 folds and on 2026 (models trained on every earlier season, as the
tool's are; Backchannel windows need 50+ trades at the start, as in the
tool), with the oracle (the true median slide of each start week) for scale.

    cd backend
    python -m predictor_v5.slide evaluate
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor_v5.short_window import (
    ARTIFACTS,
    DEFAULT_VALUES,
    FEATURES,
    SELECTION,
    CHECK,
    build_windows,
    fit,
    read_bc_values,
    read_zip,
)

LOOKBACK = 3
MISS_WEEKS = 4
SLIDE_FEATURES = FEATURES["full"] + ["board_drift"]
# The Backchannel scale shrinks every season (stars near 5,000 in 2025, 2,300
# in 2026), so a raw log start value puts 2026 outside the training range.
# Relative start: log of the start value over the board's top-24 median that week.
TOP = 24
REL_FEATURES = ["log_rel_start" if f == "log_start" else f for f in FEATURES["full"]]
REL_SLIDE_FEATURES = REL_FEATURES + ["board_drift"]
SOURCES = {
    "backchannel": {"train_from": 2020, "min_trades": 5, "last_value_week": None, "tool_min_start": 50},
    "ktc": {"train_from": 2021, "min_trades": 0, "last_value_week": 18, "tool_min_start": 0},
}


def board_drift(values: pd.DataFrame, min_trades: int, lookback: int = LOOKBACK) -> pd.DataFrame:
    """(season, week) -> the board's median weekly log change over the weeks before ``week``."""
    v = values[values["value"] > 0]
    if min_trades:
        v = v[v["trades_window"] >= min_trades]
    v = v[["player_id", "season", "week", "value"]]
    out = []
    for (season,), g in v.groupby(["season"]):
        wide = g.pivot_table(index="player_id", columns="week", values="value")
        for w in wide.columns:
            back = max(1, w - lookback)
            if back == w or back not in wide.columns:
                out.append((season, w, 0.0))
                continue
            ch = np.log(wide[w] / wide[back]).dropna()
            out.append((season, w, float(ch.median() / (w - back)) if len(ch) else 0.0))
    return pd.DataFrame(out, columns=["season", "week", "board_drift"])


def board_top(values: pd.DataFrame, min_trades: int, top: int = TOP) -> pd.DataFrame:
    """(season, week) -> median value of the board's top ``top`` players."""
    v = values[values["value"] > 0]
    if min_trades:
        v = v[v["trades_window"] >= min_trades]
    return (v.groupby(["season", "week"])["value"]
            .apply(lambda x: float(np.median(np.sort(x.to_numpy())[-top:])))
            .rename("board_top").reset_index())


def add_drift(df: pd.DataFrame, drift: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(drift, on=["season", "week"], how="left").merge(top, on=["season", "week"], how="left")
    out["board_drift"] = out["board_drift"].fillna(0.0)
    out["log_rel_start"] = np.log(out["start_value"] / out["board_top"])
    return out


def recent_miss(df: pd.DataFrame, pred_log: np.ndarray, k: int) -> np.ndarray:
    """Per row, the median residual of same-season windows that ended in the
    ``MISS_WEEKS`` weeks up to its start week (0 when there are none)."""
    d = df[["season", "week"]].copy()
    d["resid"] = df["log_change"].to_numpy() - pred_log
    d["end"] = d["week"] + k
    out = np.zeros(len(d))
    for (season,), g in d.groupby(["season"]):
        for w in g["week"].unique():
            done = g[(g["end"] <= w) & (g["end"] > w - MISS_WEEKS)]
            if len(done):
                out[(d["season"] == season).to_numpy() & (d["week"] == w).to_numpy()] = done["resid"].median()
    return out


def score(df: pd.DataFrame, pred_log: np.ndarray) -> dict:
    start, end = df["start_value"].to_numpy(float), df["end_value"].to_numpy(float)
    base = np.mean(np.abs(end - start))
    m = np.mean(np.abs(end - start * np.exp(pred_log)))
    return {"n": int(len(df)), "mae": round(float(m), 1), "skill": round(float(1 - m / base), 4)}


def variants(train: pd.DataFrame, test: pd.DataFrame, k: int) -> dict:
    base = fit(train, FEATURES["full"]).predict(test[FEATURES["full"]].to_numpy(float))
    slide = fit(train, SLIDE_FEATURES).predict(test[SLIDE_FEATURES].to_numpy(float))
    rel = fit(train, REL_FEATURES).predict(test[REL_FEATURES].to_numpy(float))
    rel_slide = fit(train, REL_SLIDE_FEATURES).predict(test[REL_SLIDE_FEATURES].to_numpy(float))
    oracle_shift = test.assign(r=test["log_change"].to_numpy() - base).groupby(["season", "week"])["r"].transform("median")
    return {
        "base": base,
        "slide_input": slide,
        "recent_miss": base + recent_miss(test, base, k),
        "slide_input+recent_miss": slide + recent_miss(test, slide, k),
        "relative_start": rel,
        "relative_start+slide_input": rel_slide,
        "relative_start+recent_miss": rel + recent_miss(test, rel, k),
        "oracle_slide": base + oracle_shift.to_numpy(),
    }


def live_frames(season: int = 2026) -> tuple[pd.DataFrame, dict]:
    """2026 points and values in build_windows' shape, from the tool's inputs."""
    from predictor_v5.window_tool import AGE_ON, WindowTool, age_on
    from predictor_v5.whatif_v2 import prior_points_for

    tool = WindowTool(season=season)
    df = tool.inputs.copy()
    prior = prior_points_for(season)
    info = df.drop_duplicates("player_id").set_index("player_id")
    pts = df[["player_id", "week", "points", "played"]].copy()
    pts = pts[pts["week"] <= 18]
    pts["points"] = pts["points"].fillna(0.0)
    pts["played"] = pts["played"].fillna(0.0)
    pts["season"] = season
    pts["name"] = pts["player_id"].map(info["name"])
    pts["position"] = pts["player_id"].map(info["position"])
    pts["age"] = [age_on(b, AGE_ON[season]) for b in pts["player_id"].map(info["birth_date"])]
    pts["prior_points"] = pts["player_id"].map(prior).fillna(0.0)
    pts = pts.dropna(subset=["age"])
    vals = {
        "ktc": df.rename(columns={"ktc_value": "value"}).assign(season=season, trades_window=np.nan)
        [["player_id", "season", "week", "value", "trades_window"]].dropna(subset=["value"]),
        "backchannel": df.rename(columns={"bc_value": "value", "bc_trades": "trades_window"}).assign(season=season)
        [["player_id", "season", "week", "value", "trades_window"]].dropna(subset=["value"]),
    }
    return pts, vals


def evaluate(ks=(3, 6)) -> dict:
    pts, ktc = read_zip()
    hist = {"ktc": ktc, "backchannel": read_bc_values(DEFAULT_VALUES)}
    live_pts, live_vals = live_frames()
    report = {"lookback_weeks": LOOKBACK, "miss_weeks": MISS_WEEKS, "sources": {}}
    for name, cfg in SOURCES.items():
        drift = board_drift(hist[name], cfg["min_trades"])
        live_drift = board_drift(live_vals[name], cfg["min_trades"])
        top = board_top(hist[name], cfg["min_trades"])
        live_top = board_top(live_vals[name], cfg["min_trades"])
        report["sources"][name] = src = {
            "board_drift_by_season": {str(s): round(float(g["board_drift"].median()), 4) for s, g in drift.groupby("season")},
            "board_drift_2026": {str(int(w)): round(float(d), 4) for w, d in zip(live_drift["week"], live_drift["board_drift"])},
        }
        for k in ks:
            df = add_drift(build_windows(pts, hist[name], k, cfg["min_trades"], cfg["last_value_week"]), drift, top)
            df = df[df["season"] >= cfg["train_from"]]
            folds = {}
            for y in list(SELECTION) + [CHECK]:
                tr, te = df[df["season"] < y], df[df["season"] == y]
                folds[y] = (te, variants(tr, te, k))
            block = {}
            for label, years in (("selection", SELECTION), ("check", (CHECK,))):
                te = pd.concat([folds[y][0] for y in years])
                block[label] = {v: score(te, np.concatenate([folds[y][1][v] for y in years])) for v in folds[years[0]][1]}
            live = add_drift(build_windows(live_pts, live_vals[name], k, cfg["min_trades"], None), live_drift, live_top)
            live = live[live["start_trades"].fillna(0) >= cfg["tool_min_start"]] if cfg["tool_min_start"] else live
            lv = variants(df, live, k)
            block["2026"] = {v: score(live, p) for v, p in lv.items()}
            block["2026_by_start_week"] = {
                str(int(w)): {v: score(live[m], lv[v][m.to_numpy()])["skill"] for v in lv}
                for w in sorted(live["week"].unique()) for m in [live["week"] == w]
            }
            src[str(k)] = block
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m predictor_v5.slide")
    ap.add_argument("command", choices=["evaluate"])
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "short_window_slide_eval.json")
    a = ap.parse_args(argv)
    rep = evaluate()
    a.out.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")
    for name, src in rep["sources"].items():
        print(name, "drift by season", src["board_drift_by_season"])
        print(name, "2026 drift", src["board_drift_2026"])
        for k in ("3", "6"):
            for label in ("selection", "check", "2026"):
                print(f"  {k} {label}:", {v: s["skill"] for v, s in src[k][label].items()}, "n", src[k][label]["base"]["n"])
    print("wrote", a.out)


if __name__ == "__main__":
    from predictor_v5.slide import main as _main

    _main()
