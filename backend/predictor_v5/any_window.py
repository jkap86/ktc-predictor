"""Any window length: one model that takes the number of games as an input.

The short-window tool (``window_tool.py``) has one model per source for 3
games and one for 6. This study asks whether a single model per source,
trained on every window length from 1 to ``MAX_GAMES`` games with the length
``k`` as an extra input, can replace them and answer any length in between.

For each source it builds every window of every length (``short_window``'s
``build_windows``; Backchannel with 5+ trades at both ends and the start
value relative to that week's top-24 board, as the tool does), then scores,
for each length:

- ``dedicated``: a model trained on that length only (what the tool does
  for 3 and 6),
- ``pooled``: one model trained on all lengths with ``k`` as a feature,

on the study's folds (train on earlier seasons; 2022-24 selection, 2025
check) and on 2026 so far (trained on every earlier season, as the tool's
models are; Backchannel windows need 50+ trades at the start, as in the
tool). It also reports the pooled model's 80% band coverage, with a band
offset per length from held-out residuals (trained without the last season,
scored on it).

    cd backend
    python -m predictor_v5.any_window evaluate
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predictor_v5.short_window import (
    ARTIFACTS,
    CHECK,
    DEFAULT_VALUES,
    FEATURES,
    SELECTION,
    build_windows,
    fit,
    read_bc_values,
    read_zip,
)
from predictor_v5.slide import REL_FEATURES, board_top, live_frames

MAX_GAMES = 17
BAND = (0.1, 0.9)
SOURCES = {
    "ktc": {"train_from": 2021, "min_trades": 0, "last_value_week": 18, "relative": False, "tool_min_start": 0},
    "backchannel": {"train_from": 2020, "min_trades": 5, "last_value_week": None, "relative": True, "tool_min_start": 50},
}


def features(cfg: dict, pooled: bool) -> list[str]:
    base = list(REL_FEATURES if cfg["relative"] else FEATURES["full"])
    return base + ["k"] if pooled else base


def all_windows(pts: pd.DataFrame, values: pd.DataFrame, cfg: dict, last_value_week, ks) -> pd.DataFrame:
    frames = []
    for k in ks:
        try:
            frames.append(build_windows(pts, values, k, cfg["min_trades"], last_value_week))
        except KeyError:  # no window of this length yet (2026 so far)
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if cfg["relative"]:
        df = df.merge(board_top(values, cfg["min_trades"]), on=["season", "week"], how="left")
        df["log_rel_start"] = np.log(df["start_value"] / df["board_top"])
    df["k"] = df["k"].astype(float)
    return df


def band_offsets(train: pd.DataFrame, feats: list[str]) -> dict[int, tuple[float, float]]:
    """Per window length, the 10th/90th percentile of held-out log residuals."""
    last = int(train["season"].max())
    if not (train["season"] < last).any():
        return {}  # one training season: nothing to hold out
    inner = fit(train[train["season"] < last], feats)
    held = train[train["season"] == last]
    resid = held["log_change"].to_numpy() - inner.predict(held[feats].to_numpy(float))
    out = {}
    for k, r in pd.Series(resid, index=held.index).groupby(held["k"]):
        out[int(k)] = (float(np.quantile(r, BAND[0])), float(np.quantile(r, BAND[1])))
    return out


def run(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Dedicated and pooled log-change predictions plus the pooled band, for one fold."""
    test = test.copy()
    pf = features(cfg, pooled=True)
    pooled = fit(train, pf)
    test["log_pooled"] = pooled.predict(test[pf].to_numpy(float))
    offs = band_offsets(train, pf)
    lo = test["k"].map(lambda k: offs.get(int(k), (np.nan, np.nan))[0]).to_numpy(float)
    hi = test["k"].map(lambda k: offs.get(int(k), (np.nan, np.nan))[1]).to_numpy(float)
    inside = (test["log_change"] >= test["log_pooled"] + lo) & (test["log_change"] <= test["log_pooled"] + hi)
    test["inside_pooled"] = inside.astype(float).where(np.isfinite(lo))
    df_ = features(cfg, pooled=False)
    test["log_dedicated"] = np.nan
    for k, g in test.groupby("k"):
        tr = train[train["k"] == k]
        if len(tr) < 200:
            continue
        test.loc[g.index, "log_dedicated"] = fit(tr, df_).predict(g[df_].to_numpy(float))
    return test


def skill(g: pd.DataFrame, col: str) -> float | None:
    g = g.dropna(subset=[col])
    if not len(g):
        return None
    start, end = g["start_value"].to_numpy(float), g["end_value"].to_numpy(float)
    base = np.mean(np.abs(end - start))
    return round(float(1 - np.mean(np.abs(end - start * np.exp(g[col].to_numpy(float)))) / base), 4)


def _mean(x: pd.Series) -> float | None:
    x = x.dropna()
    return round(float(x.mean()), 3) if len(x) else None


def block(res: pd.DataFrame) -> dict:
    out = {}
    for k, g in res.groupby("k"):
        out[str(int(k))] = {"n": int(len(g)), "dedicated": skill(g, "log_dedicated"), "pooled": skill(g, "log_pooled"),
                            "pooled_band_inside": _mean(g["inside_pooled"])}
    out["all"] = {"n": int(len(res)), "dedicated": skill(res, "log_dedicated"), "pooled": skill(res, "log_pooled"),
                  "pooled_band_inside": _mean(res["inside_pooled"])}
    return out


def evaluate(max_games: int = MAX_GAMES) -> dict:
    pts, ktc = read_zip()
    hist = {"ktc": ktc, "backchannel": read_bc_values(DEFAULT_VALUES)}
    live_pts, live_vals = live_frames()
    ks = range(1, max_games + 1)
    report = {"max_games": max_games, "selection": list(SELECTION), "check": CHECK, "sources": {}}
    for name, cfg in SOURCES.items():
        df = all_windows(pts, hist[name], cfg, cfg["last_value_week"], ks)
        df = df[df["season"] >= cfg["train_from"]]
        folds = [run(df[df["season"] < y], df[df["season"] == y], cfg) for y in list(SELECTION) + [CHECK]]
        res = pd.concat(folds)
        live = all_windows(live_pts, live_vals[name], cfg, None, ks)
        if cfg["tool_min_start"]:
            live = live[live["start_trades"].fillna(0) >= cfg["tool_min_start"]]
        live_res = run(df, live, cfg) if len(live) else live
        report["sources"][name] = {
            "rows_by_season": {str(s): int(n) for s, n in df.groupby("season").size().items()},
            "selection": block(res[res["season"].isin(SELECTION)]),
            "check": block(res[res["season"] == CHECK]),
            "2026": block(live_res) if len(live_res) else None,
            "2026_last_start_week": int(live["week"].max()) if len(live) else None,
        }
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m predictor_v5.any_window")
    ap.add_argument("command", choices=["evaluate"])
    ap.add_argument("--max-games", type=int, default=MAX_GAMES)
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "any_window_eval.json")
    a = ap.parse_args(argv)
    rep = evaluate(a.max_games)
    a.out.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n")
    for name, src in rep["sources"].items():
        print(f"== {name}")
        for label in ("selection", "check", "2026"):
            b = src[label]
            if not b:
                continue
            print(f"  {label}: " + "  ".join(f"{k}:{v['dedicated']}/{v['pooled']}({v['pooled_band_inside']})" for k, v in b.items()))
    print("wrote", a.out)


if __name__ == "__main__":
    from predictor_v5.any_window import main as _main

    _main()
