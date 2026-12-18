"""Does college production, college-team competition or school pedigree help v2?

Adds college features (``data/college_features.csv``, built by
``scripts/build_college_features.py``) to the v2 what-if model and scores
them on v2's chronological folds (train on seasons < Y, test on Y), on all
players and on young players (first or second NFL season, ``years_exp <= 2``).

Feature groups:

- ``prod``: production share in the final and best college season (dominator
  rating for WR/TE, scrimmage share for RB, yards share for QB).
- ``breakout``: age at the first college season with a 20% share.
- ``mates``: same-position teammates on the final college team who were
  drafted, and their summed pick value (competition for touches).
- ``prestige``: skill-position draftees and top-100 picks from the school in
  the five drafts before, and a power-conference flag.
- ``track``: the school's NFL track record, built per row from seasons before
  that row's season only: shrunk mean market move (log end/start, less that
  season's median young-player move) of earlier young alumni, and shrunk mean
  NFL points per game of earlier alumni at the same position group.
- ``draft``: overall pick (a reference: draft capital already did nothing
  overall on 2026-10-28).

Each group can be given to every matched player (``all``) or only to young
rows (``young``; NaN otherwise, which the trees route on their own). The
setting is chosen on the pooled 2022-24 folds, young players' skill, then
frozen and scored on 2025.

    cd backend
    python -m predictor_v5.college_eval --labels ktc
    python -m predictor_v5.college_eval --labels csv:predictor_v5/data/backchannel_labels_2019_2025_mfl_full.csv \\
        --min-trades 5 --min-season 2020
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from predictor_v5.evaluate import _mae, season_folds
from predictor_v5.labels import get_label_source
from predictor_v5.whatif_v2 import (
    ARTIFACTS,
    MONOTONIC_V2,
    WhatIfModelV2,
    build_dataset_v2,
    make_features_v2,
    points_per_game,
    read_season_stats_v2,
)
from predictor_v5.model import HGB_PARAMS

COLLEGE_CSV = Path(__file__).resolve().parent / "data" / "college_features.csv"
GROUP = {"QB": "QB", "RB": "RB", "WR": "REC", "TE": "REC"}
GROUPS = {
    "prod": ["col_share_final", "col_share_best"],
    "breakout": ["col_breakout_age"],
    "mates": ["col_mates_drafted", "col_mates_capital"],
    "prestige": ["col_school_skill_5y", "col_school_top100_5y", "col_power"],
    "track": ["track_move", "track_ppg"],
    "draft": ["draft_ovr"],
}
YOUNG_MAX_EXP = 2
SHRINK = 5.0  # pseudo-count pulling a school's track record to the average
SELECT_SEASONS = (2022, 2023, 2024)
CHECK_SEASON = 2025


def load_college(path: Path = COLLEGE_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"player_id": str})


def add_track_record(df: pd.DataFrame, college: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Per row: the school's record from seasons strictly before the row's season.

    ``track_move`` uses the labelled rows of this same label source (young
    alumni only), each minus its season's median young move, so a market-wide
    slide is not read as a school effect. ``track_ppg`` uses the stats archive:
    NFL points per game (6+ games) of earlier alumni in the same position group.
    """
    school = college.set_index("player_id")["col_school"]
    df = df.copy()
    df["school"] = df["player_id"].map(school)
    df["group"] = df["position"].map(GROUP)

    young = df[df["years_exp"] <= YOUNG_MAX_EXP].copy()
    young["move"] = np.log(young["end_value"] / young["start_value"])
    young["move"] -= young.groupby("season")["move"].transform("median")

    st = stats.copy()
    st["school"] = st["player_id"].map(school)
    st["group"] = st["position"].map(GROUP)
    st = st[(st["games"] >= 6) & st["school"].notna()]
    st["ppg"] = points_per_game(st["points"], st["games"])
    group_ppg = st.groupby("group")["ppg"].mean()

    move, ppg = [], []
    for r in df.itertuples():
        if not isinstance(r.school, str):
            move.append(np.nan)
            ppg.append(np.nan)
            continue
        prior = young[(young["season"] < r.season) & (young["school"] == r.school) & (young["player_id"] != r.player_id)]
        move.append(prior["move"].sum() / (len(prior) + SHRINK))
        alumni = st[(st["season"] < r.season) & (st["school"] == r.school) & (st["group"] == r.group) & (st["player_id"] != r.player_id)]
        base = group_ppg.get(r.group, np.nan)
        ppg.append((alumni["ppg"].sum() + SHRINK * base) / (len(alumni) + SHRINK))
    df["track_move"] = move
    df["track_ppg"] = ppg
    return df


class CollegeModel(WhatIfModelV2):
    """v2 with extra columns appended after v2's seven (no monotone constraint on them)."""

    extra: list[str] = []

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        base = make_features_v2(df)
        if not self.extra:
            return base
        return np.column_stack([base, df[self.extra].to_numpy(float)])

    def _fit_estimator(self, df):  # type: ignore[override]
        est = HistGradientBoostingRegressor(monotonic_cst=MONOTONIC_V2 + [0] * len(self.extra), **HGB_PARAMS)
        return est.fit(self._X(df), np.log(df["end_value"] / df["start_value"]))

    def fit(self, df):
        self.estimator = self._fit_estimator(df)
        self.train_seasons = sorted(int(s) for s in df["season"].unique())
        return self

    def predict(self, df):
        log_ratio = self._monotone_log_ratio(self._X(df))
        return np.clip(df["start_value"].to_numpy(float) * np.exp(log_ratio), 0.0, self.scale_max)


def run_folds(df: pd.DataFrame, extra: list[str], label_source: str, scale_max: float) -> pd.DataFrame:
    preds = []
    for y in season_folds(df, 1):
        train, test = df[df["season"] < y], df[df["season"] == y].copy()
        model = CollegeModel(label_source=label_source, scale_max=scale_max)
        model.extra = list(extra)
        model.fit(train)
        test["pred_value"] = model.predict(test)
        preds.append(test)
    return pd.concat(preds, ignore_index=True)


def skill(g: pd.DataFrame) -> float:
    base = _mae(g["end_value"], g["start_value"])
    return float(1 - _mae(g["end_value"], g["pred_value"]) / base) if base else float("nan")


def score(out: pd.DataFrame) -> dict:
    young = out["years_exp"] <= YOUNG_MAX_EXP
    sel = out["season"].isin(SELECT_SEASONS)
    chk = out["season"] == CHECK_SEASON
    res = {
        "select_young": skill(out[sel & young]),
        "select_all": skill(out[sel]),
        "check_young": skill(out[chk & young]),
        "check_all": skill(out[chk]),
        "n_select_young": int((sel & young).sum()),
        "n_check_young": int((chk & young).sum()),
    }
    res["by_season_young"] = {int(s): round(skill(g), 3) for s, g in out[young].groupby("season")}
    return res


def variants() -> dict[str, tuple[list[str], str]]:
    v = {"v2": ([], "all")}
    for name, cols in GROUPS.items():
        for gate in ("all", "young"):
            v[f"{name}/{gate}"] = (cols, gate)
    college = GROUPS["prod"] + GROUPS["breakout"] + GROUPS["mates"] + GROUPS["prestige"]
    for gate in ("all", "young"):
        v[f"college_all/{gate}"] = (college, gate)
        v[f"college+track/{gate}"] = (college + GROUPS["track"], gate)
        v[f"mates+prestige+track/{gate}"] = (GROUPS["mates"] + GROUPS["prestige"] + GROUPS["track"], gate)
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="predictor_v5.college_eval")
    ap.add_argument("--labels", default="ktc")
    ap.add_argument("--min-trades", type=int, default=0)
    ap.add_argument("--min-season", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    source = get_label_source(args.labels, min_trades=args.min_trades, end_column="end_value")
    df = build_dataset_v2(source)
    if args.min_season:
        df = df[df["season"] >= args.min_season]
    college = load_college()
    df = df.merge(college.drop(columns=["cfb_pid", "draft_year", "col_school"]), on="player_id", how="left")
    df = add_track_record(df, college, read_season_stats_v2())
    young = df["years_exp"] <= YOUNG_MAX_EXP
    coverage = {
        "rows": int(len(df)),
        "young_rows": int(young.sum()),
        "young_matched": round(float(df.loc[young, "col_share_final"].notna().mean()), 3),
        "all_matched": round(float(df["col_share_final"].notna().mean()), 3),
    }
    results = {}
    for name, (cols, gate) in variants().items():
        d = df.copy()
        if gate == "young":
            d.loc[~young, cols] = np.nan
        results[name] = score(run_folds(d, cols, source.name, source.scale_max))
        r = results[name]
        print(f"{name:28s} sel young {r['select_young']:.3f} all {r['select_all']:.3f} | 2025 young {r['check_young']:.3f} all {r['check_all']:.3f}", flush=True)
    best = max(results, key=lambda k: results[k]["select_young"])  # v2 itself is a candidate
    summary = {"labels": source.name, "coverage": coverage, "chosen_on_2022_24": best, "results": results}
    print(json.dumps({"coverage": coverage, "chosen": best, "chosen_result": results[best], "v2": results["v2"]}, indent=1))
    out = Path(args.out) if args.out else ARTIFACTS / f"college_eval_{'ktc' if source.name == 'ktc' else 'mfl_sf'}.json"
    out.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
